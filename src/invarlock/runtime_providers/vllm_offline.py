"""Text-only offline session provider. All backend imports stay in the image."""

import importlib
import math
import os
import sys
import time
import uuid
from array import array
from collections import deque
from collections.abc import Callable
from hashlib import sha256
from operator import is_
from pathlib import Path
from typing import Any

from invarlock.core.checkpoint_identity import checkpoint_tree_sha256
from invarlock.core.runtime_provider.offline_profile import (
    explicit_gemm_warmup,
    explicit_step_tokens,
    workflow_capabilities,
)
from invarlock.evidence_pack_json import parse_json_bytes
from invarlock.filesystem.hashing import file_hash
from invarlock.workflows import wide_replies
from invarlock.workflows.contracts import (
    MIB,
    Doc,
    continuous,
    count_window,
    digest,
    encode,
    fields,
    read,
    require,
    wide_ticks,
)
from invarlock.workflows.wide_replies import QuietTick, pack_tick

from .vllm_steps import (
    UINT32_ARRAYS,
    Prompt,
    Stepper,
    check_api,
    token_evidence_enabled,
)

CAPABILITIES = workflow_capabilities()


def identify(root: Path) -> Doc:
    require(root.is_dir() and not root.is_symlink(), "materialize the model directory")
    for item in root.iterdir():
        require(
            item.is_file()
            and not item.is_symlink()
            and item.suffix
            in (".safetensors", ".json", ".txt", ".model", ".jinja", ".tiktoken"),
            "unexpected model resource",
        )
    contents = {
        p.name: file_hash(p) for p in root.iterdir() if p.suffix != ".safetensors"
    }
    require(
        {"tokenizer.json", "tokenizer_config.json", "config.json"} <= contents.keys(),
        "missing tokenizer or config",
    )
    return {
        "artifact": checkpoint_tree_sha256(root),
        "tokenizer": digest(
            {
                k: v
                for k, v in contents.items()
                if not k.endswith(".safetensors") and k != "config.json"
            }
        ),
    }


def authenticate(root: Path, model: Doc) -> Doc:
    from invarlock.runtime_providers._hf_safetensors_identity import (
        safetensors_storage_keys,
    )

    identities = identify(root)
    settings = model["settings"]
    require(
        identities["artifact"] == model["artifact"]
        and identities["tokenizer"] == settings["tokenizer"],
        "checkpoint or tokenizer mismatch",
    )
    config = read(root / "config.json")
    text = config.get("text_config", config)
    require(
        not config.get("auto_map") and not text.get("auto_map"),
        "remote model code is unsupported",
    )
    quant = config.get("quantization_config", text.get("quantization_config"))
    fp8 = settings["precision"] == "fp8"
    require(
        (isinstance(quant, dict) and quant.get("quant_method") == "fp8")
        if fp8
        else quant is None,
        "quantization mismatch",
    )
    require(
        text.get("dtype", text.get("torch_dtype")) == "bfloat16",
        "unsupported compute dtype",
    )
    safetensors_storage_keys(root)
    storage = importlib.import_module("safetensors")
    dtypes = {}
    shapes = {}
    for path in sorted(root.glob("*.safetensors")):
        with storage.safe_open(str(path), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_slice(name)
                dtypes[name] = tensor.get_dtype()
                shapes[name] = tensor.get_shape()
    low = [k for k, v in dtypes.items() if v.startswith("F8")]
    require(
        bool(low) == fp8 and "BF16" in dtypes.values(), "checkpoint precision mismatch"
    )
    block = None
    if fp8 and "weight_block_size" in quant:
        block = quant["weight_block_size"]
        require(
            isinstance(block, list)
            and len(block) == 2
            and all(type(n) is int and n > 0 for n in block),
            "invalid FP8 block dimensions",
        )
    scale_dtype = settings.get("fp8_scale_dtype", "fp32")
    require(scale_dtype in ("bf16", "fp32"), "unsupported FP8 scale storage")
    if scale_dtype == "bf16":
        require(
            fp8
            and block is not None
            and quant.get("fmt") == "e4m3"
            and quant.get("activation_scheme") == "dynamic",
            "BF16 inverse scales require dynamic block FP8",
        )
        inverse = {name + "_scale_inv" for name in low}
        require(
            {k for k in dtypes if k.endswith((".weight_scale", ".weight_scale_inv"))}
            == inverse
            and any(v == "BF16" and k not in inverse for k, v in dtypes.items()),
            "invalid BF16 inverse scale inventory",
        )
    for name in low:
        scales = [
            name + suffix
            for suffix in ("_scale", "_scale_inv")
            if name + suffix in dtypes
        ]
        require(
            name.endswith(".weight") and len(scales) == 1,
            "missing or ambiguous FP8 scale",
        )
        scale = scales[0]
        shape = shapes[name]
        require(
            dtypes[scale] == ("BF16" if scale_dtype == "bf16" else "F32")
            and len(shape) >= 2
            and all(d > 0 for d in shape),
            "invalid FP8 scale type or weight shape",
        )
        if block is not None:
            expected = [
                *shape[:-2],
                *((n + b - 1) // b for n, b in zip(shape[-2:], block, strict=True)),
            ]
            require(
                shapes[scale] == expected, "FP8 scale shape differs from block geometry"
            )
        else:
            require(
                shapes[scale] in ([], [1]), "unsupported per-tensor FP8 scale shape"
            )
    require(
        all(
            v in ("BF16", "F32", "I32", "I64", "F8_E4M3", "F8_E4M3FN")
            for v in dtypes.values()
        ),
        "unsupported tensor precision",
    )
    if scale_dtype == "bf16":
        # Read only the bounded scale grids after checking the full index and
        # block geometry. Never cast or rewrite the checkpoint.
        for path in sorted(root.glob("*.safetensors")):
            with storage.safe_open(str(path), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key.endswith(".weight_scale_inv"):
                        require(
                            math.prod(shapes[key]) <= 8 * MIB,
                            "oversized inverse scale grid",
                        )
                        grid = handle.get_tensor(key)
                        # aminmax propagates NaNs. The ordered bounds also reject
                        # infinities and either sign of zero without full-size masks.
                        low_scale, high_scale = grid.aminmax()
                        require(
                            0 < low_scale.item() <= high_scale.item() < math.inf,
                            "invalid BF16 inverse scale value",
                        )
    return {**identities, "quantization": digest(quant), "tensor_types": digest(dtypes)}


def _configure_batch_invariance(model: Doc) -> bool:
    """Select the process-wide mode before any backend import can cache it."""
    settings = model["settings"]
    requested = "batch_invariant" in settings
    if requested:
        require(
            settings["batch_invariant"] is True
            and continuous(model)
            and settings["cache"] is False
            and settings["strict"] is False,
            "invalid batch invariant profile",
        )
    require(
        os.environ.get("VLLM_BATCH_INVARIANT") in (None, "1" if requested else "0"),
        "unexpected batch invariant environment",
    )
    if requested:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    return requested


def _check_backend_settings(requested: bool, lazy_gemm: bool) -> None:
    # Older backends without the flag remain usable for historical profiles.
    envs = importlib.import_module("vllm.envs")
    require(
        getattr(envs, "VLLM_BATCH_INVARIANT", False) is requested,
        "unexpected effective batch invariant setting",
    )
    if lazy_gemm:
        require(
            getattr(envs, "VLLM_DEEP_GEMM_WARMUP", None) == "skip",
            "unexpected FP8 warmup policy",
        )


# One count window at the widest supported concurrency. Misses retokenize.
_RENDER_LIMIT = 1024
_RENDER_BYTES = 8 * MIB
_RENDER_TTL = 120.0


def _render_key(messages: list[Doc], text: str) -> bytes:
    # Canonical history ends in LF. JSON escapes all interior newlines.
    # Hash the exact freshly applied template without retaining either text.
    key = sha256(encode(messages))
    key.update(text.encode("utf-8"))
    return key.digest()


class _PendingRenders:
    """Single-use encodings for the count-to-admission interval of one worker."""

    def __init__(self, width: int) -> None:
        # The host may further reduce the width to fit the response frame.
        self.limit = min(_RENDER_LIMIT, max(128, count_window(width)))
        self.entries: deque[tuple[float, bytes, array[int]]] = deque()
        self.size = 0

    def _remove(self, index: int) -> array[int]:
        _, key, tokens = self.entries[index]
        require(type(tokens) is array, "invalid packed prompt tokens")
        del self.entries[index]
        self.size -= len(key) + tokens.itemsize * len(tokens)
        return tokens

    def expire(self) -> None:
        now = time.monotonic()
        while self.entries and self.entries[0][0] <= now:
            self._remove(0)

    def remember(self, key: bytes, prompt: Prompt) -> None:
        if not UINT32_ARRAYS or len(key) > _RENDER_BYTES:
            return
        require(type(prompt) is Prompt, "expected validated prompt tokens")
        tokens = array("I", prompt.ids)
        size = len(key) + tokens.itemsize * len(tokens)
        if size > _RENDER_BYTES:
            return
        while len(self.entries) >= self.limit or self.size + size > _RENDER_BYTES:
            self._remove(0)
        self.entries.append((time.monotonic() + _RENDER_TTL, key, tokens))
        self.size += size

    def take(self, key: bytes) -> Prompt | None:
        for index, (_, candidate, _) in enumerate(self.entries):
            if key == candidate:
                return Prompt(self._remove(index))
        return None


# Keep ordinary 64-chat preflight frames batched, but avoid expanding a
# whole frame of long inputs to Python integers at once. This is a packing
# target in rendered characters, never a prompt length or token limit.
_PREFLIGHT_CHARS = 256 * 1024


def _count_prompt(ids: list[int]) -> Prompt:
    # Some tokenizers instrument rows with a list subclass. Accept ordinary
    # list storage only, with no substituted length or iteration semantics.
    if isinstance(ids, list) and type(ids) is not list:
        require(
            type(ids).__len__ is list.__len__ and type(ids).__iter__ is list.__iter__,
            "invalid tokenizer row",
        )
        ids = list.copy(ids)
    return Prompt.freeze(ids)


def _prompt_record(prompt: Prompt) -> Doc:
    return {"input_tokens": len(prompt), "rendered": prompt.rendered}


class OfflineEngine:
    _check_input_tokens = False
    _pending_renders: _PendingRenders | None = None
    _quiet_ids: tuple[int, tuple[str, ...]] | None = None

    def __init__(self, model: Doc, *, tokenize_only: bool, root: Path = Path("/model")):
        require(
            Path("/.dockerenv").exists()
            and set(os.listdir("/sys/class/net")) == {"lo"}
            and os.environ.get("HF_HUB_OFFLINE") == "1",
            "offline Docker worker required",
        )
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["VLLM_PLUGINS"] = ""
        step_tokens = explicit_step_tokens(model)
        defer_warmup = explicit_gemm_warmup(model)
        token_evidence = token_evidence_enabled(model)
        batch_invariant = _configure_batch_invariance(model)
        facts = authenticate(root, model)
        config = model["settings"]
        # Strict FP8 historically requests lazy compilation. Continuous profiles
        # can opt in separately, before vLLM imports and caches its settings.
        lazy_gemm = defer_warmup or (config["strict"] and config["precision"] == "fp8")
        if lazy_gemm:
            os.environ["VLLM_DEEP_GEMM_WARMUP"] = "skip"
        if tokenize_only and continuous(model):
            # Keep parallel preflight bounded even on large inference hosts.
            os.environ.setdefault("RAYON_NUM_THREADS", "4")
        require(
            Path("/candidate.sha256").read_text().strip() == config["wheel"],
            "wheel mismatch",
        )
        self.model = model
        self.tokenizer = importlib.import_module(
            "transformers"
        ).AutoTokenizer.from_pretrained(
            str(root), local_files_only=True, trust_remote_code=False
        )
        require(
            isinstance(self.tokenizer.chat_template, str)
            and digest(self.tokenizer.chat_template) == config["chat_template"],
            "unexpected chat template",
        )
        vllm = importlib.import_module("vllm")
        require(vllm.__version__ == config["backend"], "backend version mismatch")
        _check_backend_settings(batch_invariant, lazy_gemm)
        self.receipt = {
            **facts,
            "model": digest(model),
            "backend": vllm.__version__,
            "wheel": config["wheel"],
            "image": config["image"],
            "precision": config["precision"],
        }
        if step_tokens is not None:
            self.receipt["engine_step_tokens"] = step_tokens
        if config.get("chunked_prefill") is True:
            # Preflight binds the request. Generation also checks the loaded engine.
            self.receipt["chunked_prefill"] = True
        if defer_warmup:
            self.receipt["deep_gemm_warmup"] = "skip"
        if batch_invariant:
            # The receipt binds a setting. Repeatability needs measured controls.
            self.receipt["batch_invariant"] = True
        if token_evidence:
            self.receipt["token_evidence"] = config["token_evidence"]
        self.stepper: Stepper | None = None
        self._shutdown: Callable[[], None] | None = None
        sampling_options: Doc = {}
        if continuous(model):
            check_api(importlib.import_module("vllm.v1.engine.llm_engine").LLMEngine)
            sampling_options["output_kind"] = importlib.import_module(
                "vllm.sampling_params"
            ).RequestOutputKind.FINAL_ONLY
            self.receipt.update(
                scheduler="continuous-v1",
                cache_scope="session" if config["cache"] else "disabled",
            )
        if config["cache"]:
            # Batch requests use a fresh salt per prompt, continuous turns
            # reuse one per session. Both require a salt-aware prompt API.
            tokens = importlib.import_module("vllm.inputs").TokensPrompt
            require(
                "cache_salt" in getattr(tokens, "__annotations__", {}),
                "session cache salts unsupported",
            )
        if tokenize_only:
            return
        torch = importlib.import_module("torch")
        device = torch.cuda.get_device_name(0)
        require(
            torch.cuda.device_count() == 1 and device == config["device"],
            "unexpected GPU",
        )
        # A constructor failure may have created a process group without
        # returning a core. Once created, the in-process core owns teardown.
        self._shutdown = importlib.import_module(
            "vllm.distributed.parallel_state"
        ).cleanup_dist_env_and_memory
        try:
            self._start(root, vllm, torch, device, sampling_options)
            _check_backend_settings(batch_invariant, lazy_gemm)
            require(
                getattr(self.engine.llm_engine.vllm_config, "speculative_config", ...)
                is None,
                "missing or unexpected speculative decoding configuration",
            )
        except BaseException:
            self.close()
            raise

    def _start(
        self, root: Path, vllm: Any, torch: Any, device: str, sampling_options: Doc
    ) -> None:
        model = self.model
        config = model["settings"]
        fp8 = config["precision"] == "fp8"
        step_tokens = self.receipt.get("engine_step_tokens", model["batch_tokens"])
        chunked = self.receipt.get("chunked_prefill") is True
        self.engine = vllm.LLM(
            model=str(root),
            tokenizer=str(root),
            trust_remote_code=False,
            load_format="safetensors",
            dtype="bfloat16",
            quantization="fp8" if fp8 else None,
            max_model_len=model["context"],
            seed=model["seed"],
            max_num_seqs=model["batch_size"],
            max_num_batched_tokens=step_tokens,
            enable_prefix_caching=config["cache"],
            gpu_memory_utilization=config["memory_fraction"],
            generation_config="vllm",
            enforce_eager=config["strict"],
            **({"enable_chunked_prefill": True} if chunked else {}),
        )
        self._shutdown = self.engine.llm_engine.engine_core.shutdown
        runtime = self.engine.llm_engine.vllm_config
        resolved = runtime.model_config
        if chunked:
            require(
                getattr(resolved, "is_chunked_prefill_supported", None) is True
                and getattr(runtime.scheduler_config, "enable_chunked_prefill", None)
                is True,
                "unsupported or disabled chunked prefill",
            )
        require(
            resolved.dtype == torch.bfloat16
            and resolved.quantization == ("fp8" if fp8 else None)
            and resolved.max_model_len == model["context"]
            and runtime.cache_config.enable_prefix_caching == config["cache"]
            and runtime.cache_config.gpu_memory_utilization == config["memory_fraction"]
            and runtime.scheduler_config.max_num_seqs == model["batch_size"]
            and type(runtime.scheduler_config.max_num_batched_tokens) is int
            and runtime.scheduler_config.max_num_batched_tokens == step_tokens
            and runtime.parallel_config.world_size == 1,
            "unexpected effective runtime",
        )
        self.sampling = vllm.SamplingParams(
            temperature=0,
            top_p=1,
            seed=model["seed"],
            max_tokens=model["output"],
            stop_token_ids=config["stop_ids"],
            **sampling_options,
        )
        if continuous(model):
            self.stepper = Stepper(self.engine.llm_engine, model, self.sampling)
            self._pending_renders = _PendingRenders(model["batch_size"])
        self.receipt.update(
            device=device,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            memory=torch.cuda.get_device_properties(0).total_memory,
        )

    def close(self) -> None:
        """Drain live requests and release the single-owner vLLM core once."""
        if isinstance(self.stepper, Stepper):
            self.stepper.require_idle()
        self._pending_renders = None
        stepper, self.stepper = self.stepper, None
        shutdown, self._shutdown = self._shutdown, None
        try:
            if stepper is not None:
                stepper.close()
        finally:
            if shutdown is not None:
                shutdown()

    def _chat_text(self, messages: list[Doc]) -> str:
        text: str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return text

    def _encode_text(self, text: str) -> list[int]:
        ids: list[int] = self.tokenizer.encode(
            text, add_special_tokens=False, truncation=False
        )
        return ids

    def render(self, messages: list[Doc]) -> list[int]:
        return self._encode_text(self._chat_text(messages))

    def _count_message(self, messages: list[Doc]) -> Doc:
        if self._pending_renders is None:
            return _prompt_record(_count_prompt(self.render(messages)))
        text = self._chat_text(messages)
        # Validate and commit the same snapshot before array("I") can
        # silently coerce a bool or int subclass into an ordinary token ID.
        prompt = _count_prompt(self._encode_text(text))
        if len(prompt) <= self.model["context"] - self.model["output"]:
            self._pending_renders.remember(_render_key(messages, text), prompt)
        return _prompt_record(prompt)

    def _admission_prompt(self, messages: list[Doc]) -> Prompt:
        # Count frames have no case ID. Match the entire typed history and
        # freshly applied template, including any dynamic template output.
        if self._pending_renders is None:
            return Prompt.freeze(self.render(messages))
        text = self._chat_text(messages)
        prompt = self._pending_renders.take(_render_key(messages, text))
        return prompt if prompt is not None else Prompt.freeze(self._encode_text(text))

    def _preflight_counts(self, group: list[list[Doc]]) -> list[Doc]:
        records: list[Doc] = []
        texts: list[str] = []
        size = 0
        for messages in group:
            text = self._chat_text(messages)
            if texts and size + len(text) > _PREFLIGHT_CHARS:
                records.extend(self._count_texts(texts))
                texts = []
                size = 0
            texts.append(text)
            size += len(text)
        records.extend(self._count_texts(texts))
        return records

    def _count_texts(self, texts: list[str]) -> list[Doc]:
        rows: list[list[int]] = self.tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        require(
            type(rows) is list
            and len(rows) == len(texts)
            and all(isinstance(row, list) for row in rows),
            "invalid tokenizer batch",
        )
        try:
            return [_prompt_record(_count_prompt(row)) for row in rows]
        except ValueError as exc:
            raise ValueError("invalid tokenizer batch") from exc

    def _pack_step(self, result: Doc) -> Doc:
        # Stepper.tick always runs first. Reuse only the validation of an
        # unchanged quiet frame, never a completion or cancellation.
        previous, self._quiet_ids = self._quiet_ids, None
        if (
            previous is not None
            and previous[0] == wide_replies.PAGE_LIMIT
            and type(result) is dict
            and len(result) == 3
            and type(active := result.get("active")) is list
            and type(result.get("done")) is list
            and not result["done"]
            and type(result.get("cancelled")) is list
            and not result["cancelled"]
            and len(active) == len(previous[1])
            and all(map(is_, active, previous[1]))
        ):
            self._quiet_ids = previous
            return {"active": active.copy(), "cancelled": [], "done": []}
        frame = pack_tick(result)
        if (
            not frame["done"]
            and not frame["cancelled"]
            and all(type(k) is str and len(k) == 71 for k in frame["active"])
        ):
            self._quiet_ids = (wide_replies.PAGE_LIMIT, tuple(frame["active"]))
        return frame

    def run(self, request: Doc) -> list[Doc] | Doc:
        if self._pending_renders is not None:
            self._pending_renders.expire()
        if request.get("op") == "tick":
            fields(request, "op add cancel")
            if self.stepper is None:
                raise ValueError("continuous execution unavailable")
            adds = []
            for job in request["add"]:
                if self._check_input_tokens:
                    fields(job, "id scope messages admitted")
                else:
                    fields(job, "id scope messages rendered")
                tokens = self._admission_prompt(job["messages"])
                if self._check_input_tokens:
                    require(
                        job["admitted"] == digest([tokens.rendered, len(tokens)]),
                        "prompt count or digest differs from admission",
                    )
                else:
                    require(
                        tokens.rendered == job["rendered"],
                        "rendered prompt changed after admission",
                    )
                adds.append({"id": job["id"], "scope": job["scope"], "tokens": tokens})
            result = self.stepper.tick(adds, request["cancel"])
            return self._pack_step(result) if wide_ticks(self.model) else result
        fields(request, "op messages")
        require(
            request["op"] == "count" or not continuous(self.model),
            "batch operation on continuous worker",
        )
        group = request["messages"]
        if (
            request["op"] == "count"
            and continuous(self.model)
            and self.stepper is None
            and len(group) > 1
            and getattr(self.tokenizer, "is_fast", False) is True
        ):
            return self._preflight_counts(group)
        if request["op"] == "count":
            return [self._count_message(m) for m in group]
        return self.generate_tokens([self.render(m) for m in group], request["op"])

    def generate_tokens(self, prompts: list[list[int]], op: str) -> list[Doc]:
        if op == "count":
            return [_prompt_record(_count_prompt(p)) for p in prompts]
        require(
            op == "generate"
            and type(prompts) is list
            and 0 < len(prompts) <= self.model["batch_size"]
            and all(type(p) in (list, tuple) for p in prompts)
            and sum(len(p) + self.model["output"] for p in prompts)
            <= self.model["batch_tokens"]
            and all(
                len(p) + self.model["output"] <= self.model["context"] for p in prompts
            ),
            "worker admission exceeded",
        )

        frozen = [Prompt.freeze(p) for p in prompts]
        records = [_prompt_record(p) for p in frozen]

        def generate() -> list[Any]:
            outputs: list[Any] = self.engine.generate(
                [
                    {
                        "prompt_token_ids": list(p.ids),
                        **(
                            {"cache_salt": uuid.uuid4().hex}
                            if self.model["settings"]["cache"]
                            else {}
                        ),
                    }
                    for p in frozen
                ],
                self.sampling,
                use_tqdm=False,
            )
            return outputs

        start = time.monotonic_ns()
        outputs = generate()
        elapsed = (time.monotonic_ns() - start) // 1_000_000
        for record, p, out in zip(records, frozen, outputs, strict=True):
            require(
                p.matches(out.prompt_token_ids)
                and out.finished
                and len(out.outputs) == 1,
                "incomplete or mismatched generation",
            )
            choice = out.outputs[0]
            require(
                "<think>" not in choice.text and "</think>" not in choice.text,
                "reasoning text cannot be retained",
            )
            record.update(
                text=choice.text,
                output_tokens=len(choice.token_ids),
                elapsed_ms=elapsed,
                finish=choice.finish_reason,
            )
        return records


def main() -> None:
    # Reserve stdout for bounded protocol frames, including during backend startup.
    with os.fdopen(os.dup(1), "wb") as stream:
        os.dup2(2, 1)

        previous: QuietTick | None = None

        def send(payload: Any, *, wide: bool = False) -> None:
            nonlocal previous
            # run already packed and checked this tick. Compare the entire
            # payload in order before reusing its canonical encoding.
            if wide and previous is not None and payload == previous.result():
                frame = previous.wire
            else:
                frame = encode(payload)
                previous = QuietTick.remember(payload, frame) if wide else None
            require(len(frame) <= 16 * MIB, "oversized response")
            stream.write(frame)
            stream.flush()

        def receive() -> Any:
            line = sys.stdin.buffer.readline(16 * MIB + 1)
            require(len(line) <= 16 * MIB, "oversized worker request")
            return parse_json_bytes(line, label="worker request") if line else None

        job = receive()
        require(isinstance(job, dict), "missing worker startup")
        check_lengths = "prompt_lengths" in job
        fields(
            job,
            "model preflight prompt_lengths" if check_lengths else "model preflight",
        )
        require(type(job["preflight"]) is bool, "invalid worker preflight")
        if check_lengths:
            require(
                job["prompt_lengths"] == "admission-v1"
                and not job["preflight"]
                and continuous(job["model"]),
                "unexpected prompt length protocol",
            )
        engine = OfflineEngine(job["model"], tokenize_only=job["preflight"])
        try:
            # Confirm the pipe codec even during tokenizer-only preflight.
            wide = wide_ticks(job["model"])
            startup = (
                {"tick_transport": "base64-v1", "receipt": engine.receipt}
                if wide
                else engine.receipt
            )
            if check_lengths:
                engine._check_input_tokens = True
                send({"startup": startup, "prompt_lengths": "admission-v1"})
            else:
                send(startup)
            while request := receive():
                send(engine.run(request), wide=wide and request.get("op") == "tick")
        finally:
            engine.close()


if __name__ == "__main__":
    main()

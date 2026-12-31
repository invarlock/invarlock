"""Session providers. Local workers have no network, keys or grading data."""

import os
import re
import selectors
import subprocess
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Protocol, Self

from invarlock.core.runtime_provider.offline_profile import (
    explicit_gemm_warmup,
    explicit_step_tokens,
    workflow_capabilities,
)
from invarlock.evidence_pack_json import parse_json_bytes

from .contracts import (
    PAGE_LIMIT,
    SIDES,
    Doc,
    continuous,
    digest,
    encode,
    fields,
    read,
    require,
    wide_ticks,
)
from .sessions import Session
from .wide_replies import QuietTick, unpack_tick


def providers() -> list[Doc]:
    return [
        workflow_capabilities(),
        {"provider": "synthetic", "tasks": ["scripted"], "network": False},
        {
            "provider": "hosted_chat",
            "tasks": ["chat-completions-v1", "openrouter-tools-v1"],
            "services": ["openai", "openrouter"],
            "network": True,
        },
    ]


def receipt_check(model: Doc, receipt: Doc, *, preflight: bool = False) -> None:
    require(isinstance(receipt, dict), "invalid workflow worker receipt")
    if model["provider"] == "hosted_chat":
        from . import hosted

        require(receipt == hosted.receipt(model), "hosted service receipt mismatch")
        return
    config = model["settings"]
    if config is None:
        require(
            encode(receipt) == encode({"model": digest(model), "synthetic": True}),
            "invalid simulated provider receipt",
        )
        return
    common = "artifact tokenizer quantization tensor_types model backend wheel image precision"
    if explicit_gemm_warmup(model):
        common += " deep_gemm_warmup"
        require(
            receipt.get("deep_gemm_warmup") == "skip",
            "unconfirmed FP8 warmup setting",
        )
    if (step_tokens := explicit_step_tokens(model)) is not None:
        common += " engine_step_tokens"
        require(
            type(receipt.get("engine_step_tokens")) is int
            and receipt["engine_step_tokens"] == step_tokens,
            "unconfirmed engine step token limit",
        )
    if config.get("chunked_prefill") is True:
        common += " chunked_prefill"
        require(
            receipt.get("chunked_prefill") is True,
            "unconfirmed chunked prefill setting",
        )
    if "token_evidence" in config:
        common += " token_evidence"
        require(
            continuous(model)
            and config["token_evidence"]
            == receipt.get("token_evidence")
            == "sha256-v1",
            "unapproved token evidence receipt",
        )
    if "batch_invariant" in config:
        common += " batch_invariant"
        require(
            config["batch_invariant"] is True
            and receipt.get("batch_invariant") is True,
            "missing batch invariance confirmation",
        )
    if continuous(model):
        common += " scheduler cache_scope"
        require(
            receipt.get("scheduler") == "continuous-v1"
            and receipt.get("cache_scope")
            == ("session" if config["cache"] else "disabled"),
            "unapproved scheduler receipt",
        )
    fields(receipt, common if preflight else common + " device torch cuda memory")
    require(
        receipt["model"] == digest(model)
        and receipt["artifact"] == model["artifact"]
        and all(
            receipt[k] == config[k]
            for k in ("tokenizer", "wheel", "image", "backend", "precision")
        ),
        "provider receipt mismatch",
    )
    require(
        all(
            isinstance(receipt[k], str)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", receipt[k])
            for k in ("quantization", "tensor_types")
        ),
        "missing observed runtime facts",
    )
    if preflight:
        return
    require(
        receipt["device"] == config["device"]
        and type(receipt["memory"]) is int
        and receipt["memory"] > 0
        and all(isinstance(receipt[k], str) and receipt[k] for k in ("torch", "cuda")),
        "missing observed runtime facts",
    )


class Provider(Protocol):
    receipt: Doc

    def call(self, sessions: list[Session], op: str) -> list[Doc]: ...


class OpeningCounts:
    """Bind visible opening histories to tokenizations within one deployment."""

    @classmethod
    def for_side(cls, plan: Doc, side: str) -> Self | None:
        if side in SIDES and plan[side]["provider"] == "vllm_offline":
            return cls(side)
        return None

    def __init__(self, side: str):
        self.side = side
        self._seen: dict[str, tuple[int, str]] = {}

    def check(self, slot: str, history: str, observation: Doc) -> None:
        value = (observation["input_tokens"], observation["rendered"])
        prior = self._seen.setdefault(history, value)
        if prior != value:
            field = "count" if prior[0] != value[0] else "digest"
            raise ValueError(
                f"unstable opening tokenization on {self.side} at {slot}, "
                f"token {field} differs"
            )

    def observe(self, session: Session, count: Doc) -> None:
        if not session.events:
            self.check(session.identifier, digest(session.messages), count)


class Scripted:
    def __init__(self, model: Doc, path: Path, *, preflight: bool = False):
        self.preflight = preflight
        self.script = read(path)
        require(
            digest(self.script) == model["artifact"],
            "simulated artifact differs from plan",
        )
        # Count-only preflight must also catch malformed later turns.
        for turns in self.script.values():
            require(isinstance(turns, list), "expected a list of simulated replies")
            for item in turns:
                if item is None or isinstance(item, str):
                    continue
                fields(item, "finish text")
                limit = model["output"]
                require(
                    item["finish"] == "length"
                    and isinstance(item["text"], str)
                    and limit > 0
                    and len(item["text"].split(None, limit)) == limit,
                    "simulated length reply must fill the declared output",
                )
        self.receipt = {"model": digest(model), "synthetic": True}

    def call(self, sessions: list[Session], op: str) -> list[Doc]:
        replies = []
        for s in sessions:
            row = s.scripted_input(preflight=self.preflight)
            if op == "generate":
                item = self.script[s.identifier][len(s.events)]
                if isinstance(item, dict):
                    text, finish = item["text"], "length"
                else:
                    text = item or ""
                    finish = "stop" if item is not None else "infrastructure"
                row.update(
                    text=text,
                    output_tokens=len(text.split()),
                    elapsed_ms=1,
                    finish=finish,
                )
            replies.append(row)
        return replies


class DockerWorker:
    _quiet: QuietTick | None = None
    _check_input_tokens = False
    openings: OpeningCounts | None = None

    def __init__(self, model: Doc, root: Path, preflight: bool, timeout: int):
        config = model["settings"]
        require(
            root.is_dir() and not root.is_symlink() and "," not in str(root.resolve()),
            "invalid model mount",
        )
        self.timeout = timeout
        self._wide_ticks = wide_ticks(model)
        self.name = "generation-" + uuid.uuid4().hex
        command = [
            "docker",
            "run",
            "-i",
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65532:65532",
            "--pids-limit=1024",
            "--shm-size=4g",
            "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=8g,mode=1777",
            "--workdir=/tmp",
            "--env=HOME=/tmp",
            "--env=HF_HUB_OFFLINE=1",
            "--env=TRANSFORMERS_OFFLINE=1",
            "--env=VLLM_NO_USAGE_STATS=1",
            "--env=VLLM_ENABLE_V1_MULTIPROCESSING=0",
            "--env=VLLM_PLUGINS=",
            *(
                ["--env=VLLM_BATCH_INVARIANT=1"]
                if config.get("batch_invariant") is True
                else []
            ),
            "--name",
            self.name,
            "--mount",
            f"type=bind,src={root.resolve()},dst=/model,readonly",
            *(
                ["--env=NVIDIA_VISIBLE_DEVICES=void"]
                if preflight
                else [
                    "--gpus=device=0",
                    # Triton and the CUDA compiler load shared objects from
                    # private caches. Keep the general scratch mount noexec.
                    "--tmpfs=/run/invarlock-jit:rw,exec,nosuid,nodev,size=4g,mode=0700,uid=65532,gid=65532",
                    "--env=TRITON_CACHE_DIR=/run/invarlock-jit/triton",
                    "--env=TORCHINDUCTOR_CACHE_DIR=/run/invarlock-jit/inductor",
                    "--env=TORCH_EXTENSIONS_DIR=/run/invarlock-jit/torch",
                    "--env=VLLM_CACHE_ROOT=/run/invarlock-jit/vllm",
                    "--env=FLASHINFER_WORKSPACE_BASE=/run/invarlock-jit/flashinfer",
                ]
            ),
            "--entrypoint=python3",
            config["image"],
            "-I",
            "-m",
            "invarlock.runtime_providers.vllm_offline",
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        try:
            startup = self.exchange({"model": model, "preflight": preflight})
            if self._wide_ticks:
                # An older image can return a valid receipt but only plain ticks.
                require(
                    isinstance(startup, dict)
                    and set(startup) == {"tick_transport", "receipt"}
                    and startup["tick_transport"] == "base64-v1"
                    and isinstance(startup["receipt"], dict),
                    "wide worker requires base64-v1 tick transport",
                )
                startup = startup["receipt"]
            self.receipt: Doc = startup
            receipt_check(model, self.receipt, preflight=preflight)
        except BaseException:
            self.close(force=True)
            raise

    def exchange(self, request: Doc) -> Any:
        # Prior workers ignore the optional startup field. Only an explicit
        # acknowledgement enables the additional admission check.
        offer = request.get("preflight") is False and continuous(request.get("model"))
        if offer:
            request = {**request, "prompt_lengths": "admission-v1"}
        payload = memoryview(encode(request))
        require(len(payload) <= PAGE_LIMIT, "worker input exceeds frame limit")
        previous, self._quiet = self._quiet, None
        p = self.process
        assert p.stdin and p.stdout
        reply = bytearray()
        deadline_ns = time.monotonic_ns() + self.timeout * 1_000_000_000
        with selectors.DefaultSelector() as selector:
            selector.register(p.stdin, selectors.EVENT_WRITE)
            selector.register(p.stdout, selectors.EVENT_READ)
            while True:
                remaining_ns = deadline_ns - time.monotonic_ns()
                events = selector.select(remaining_ns / 1_000_000_000)
                if not events or time.monotonic_ns() >= deadline_ns:
                    raise TimeoutError("offline worker deadline")
                # Readiness predates every write in this poll, even if the
                # selector lists stdin first. No reply can be due yet.
                writing = bool(payload)
                for key, _ in events:
                    if key.fileobj is p.stdin:
                        payload = payload[os.write(key.fd, payload[:4096]) :]
                        if not payload:
                            selector.unregister(p.stdin)
                    else:
                        require(not writing, "worker replied before request completed")
                        chunk = os.read(key.fd, 65536)
                        require(
                            chunk and len(reply) + len(chunk) <= PAGE_LIMIT,
                            "worker stopped or exceeded output limit",
                        )
                        reply.extend(chunk)
                        if reply.endswith(b"\n"):
                            wide = request.get("op") == "tick" and self._wide_ticks
                            # Every byte must match the preceding validated frame.
                            # The scheduler still checks all IDs against live turns.
                            if wide and previous is not None and reply == previous.wire:
                                self._quiet = previous
                                return previous.result()
                            wire = bytes(reply)
                            del reply
                            frame = parse_json_bytes(wire, label="offline worker frame")
                            if (
                                offer
                                and isinstance(frame, dict)
                                and "prompt_lengths" in frame
                            ):
                                fields(frame, "startup prompt_lengths")
                                require(
                                    frame["prompt_lengths"] == "admission-v1",
                                    "unexpected prompt length protocol",
                                )
                                self._check_input_tokens = True
                                return frame["startup"]
                            if wide:
                                frame = unpack_tick(frame)
                                self._quiet = QuietTick.remember(frame, wire)
                            return frame

    def call(self, sessions: list[Session], op: str) -> list[Doc]:
        result: list[Doc] = self.exchange(
            {"messages": [s.messages for s in sessions], "op": op}
        )
        return result

    def close(self, *, force: bool) -> None:
        self._quiet = None
        p = self.process
        try:
            if p.stdin:
                p.stdin.close()
            code = p.wait(timeout=0 if force else 15)
            require(force or code == 0, "offline worker failed to drain")
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if isinstance(exc, KeyboardInterrupt) and p.poll() is not None:
                raise
            try:
                with suppress(OSError, subprocess.TimeoutExpired):
                    subprocess.run(
                        ["docker", "rm", "-f", self.name],
                        capture_output=True,
                        timeout=20,
                        check=False,
                    )
            finally:
                p.kill()
                p.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            if not force:
                raise TimeoutError("offline worker drain deadline") from None
        finally:
            if p.stdout:
                p.stdout.close()


@contextmanager
def worker(
    model: Doc,
    resources: Path,
    role: str,
    limits: Doc,
    *,
    preflight: bool = False,
    openings: OpeningCounts | None = None,
    service_calls: int = 0,
    service_ids: set[tuple[str, str]] | None = None,
) -> Iterator[Provider]:
    if model["provider"] == "hosted_chat":
        from .hosted import Hosted

        require(
            role in SIDES and (preflight or service_calls > 0),
            "hosted service requires an explicit single-side permit",
        )
        yield Hosted(model, 0 if preflight else service_calls, service_ids)
        return
    if model["provider"] == "synthetic":
        yield Scripted(model, resources / f"{role}.json", preflight=preflight)
        return
    process = DockerWorker(model, resources / role, preflight, limits["seconds"])
    process.openings = openings
    try:
        yield process
    except BaseException:
        process.close(force=True)
        raise
    else:
        process.close(force=False)


def count_inputs(engine: Provider, sessions: list[Session]) -> list[Doc]:
    counts = engine.call(sessions, "count")
    require(
        isinstance(counts, list) and len(counts) == len(sessions),
        "incomplete token count",
    )
    for c in counts:
        fields(c, "rendered input_tokens")
        require(
            type(c["input_tokens"]) is int
            and c["input_tokens"] > 0
            and isinstance(c["rendered"], str)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", c["rendered"]),
            "invalid token count or rendered identity",
        )
    if isinstance(engine, DockerWorker) and engine.openings is not None:
        for session, count in zip(sessions, counts, strict=True):
            engine.openings.observe(session, count)
    return counts


def run_batch(engine: Provider, sessions: list[Session]) -> None:
    if sessions and sessions[0].model["provider"] == "hosted_chat":
        from .hosted import Hosted

        if not isinstance(engine, Hosted):
            raise ValueError("hosted deployment requires the service provider")
        engine.run(sessions)
        return
    pending = sessions.copy()
    while pending:
        counts = count_inputs(engine, pending)
        batch = []
        budget = 0
        expected = []
        for s, count in zip(pending, counts, strict=True):
            reserve = count["input_tokens"] + s.model["output"]
            if reserve > s.model["context"]:
                s.apply(
                    {
                        **count,
                        "text": "",
                        "output_tokens": 0,
                        "elapsed_ms": 0,
                        "finish": "context",
                    }
                )
            elif reserve + budget <= s.model["batch_tokens"]:
                batch.append(s)
                expected.append(count)
                budget += reserve
        if batch:
            replies = engine.call(batch, "generate")
            for s, c, reply in zip(batch, expected, replies, strict=True):
                require(
                    all(reply[k] == c[k] for k in ("input_tokens", "rendered")),
                    "rendered prompt changed after admission",
                )
                s.apply(reply)
        require(batch or any(s.stop for s in pending), "no session fits the scheduler")
        pending = [s for s in pending if not s.stop]

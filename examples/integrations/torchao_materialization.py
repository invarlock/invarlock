"""Check the portable dense checkpoint against the live TorchAO model."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from invarlock.evidence_pack_contract import canonical_json_bytes


@dataclass(frozen=True)
class DenseState:
    """An independent CPU copy of the state and the weights affected by quantization."""

    quantized_names: list[str]
    tensors: dict[str, Any]

    def check_model(self, model: Any, *, torch: Any, label: str) -> None:
        observed = model.state_dict()
        mismatches = [
            name
            for name in self.quantized_names
            if name not in observed
            or observed[name].shape != self.tensors[name].shape
            or observed[name].dtype != self.tensors[name].dtype
            or not torch.equal(observed[name], self.tensors[name])
        ]
        if mismatches:
            raise RuntimeError(
                f"the {label} does not preserve TorchAO materialization: "
                + ", ".join(mismatches[:5])
            )

    def digest(self, torch: Any) -> str:
        """Commit to sorted, length-prefixed tensor descriptors and raw bytes."""
        digest = hashlib.sha256()
        for name in self.quantized_names:
            tensor = self.tensors[name].contiguous()
            descriptor = canonical_json_bytes(
                {
                    "dtype": str(tensor.dtype),
                    "name": name,
                    "shape": list(tensor.shape),
                }
            )
            payload = tensor.view(torch.uint8).numpy().tobytes(order="C")
            digest.update(len(descriptor).to_bytes(8, "big"))
            digest.update(descriptor)
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
        return "sha256:" + digest.hexdigest()


def quantize_and_materialize(
    quantized_model: Any, torch: Any, *, quantize: Any, config: Any
) -> DenseState:
    """Quantize eligible weights in place and capture their portable representation."""

    def quantization_target(module: Any, fully_qualified_name: str) -> bool:
        # Qwen ties lm_head.weight to the token embedding. Quantizing only the
        # output projection would break that alias, and a dense HF checkpoint
        # cannot represent the two different values. Keep the tied output
        # unmodified so every transformed tensor can be materialized exactly.
        return isinstance(module, torch.nn.Linear) and fully_qualified_name != "lm_head"

    quantize(quantized_model, config, filter_fn=quantization_target)
    quantized_names = sorted(
        name
        for name, value in quantized_model.state_dict().items()
        if type(value).__module__.startswith("torchao.")
    )
    if not quantized_names:
        raise RuntimeError("TorchAO did not create any quantized tensors")
    if "lm_head.weight" in quantized_names:
        raise RuntimeError("TorchAO quantized the tied output projection")

    materialized_state = {
        name: (
            value.dequantize().detach().cpu().clone()
            if hasattr(value, "dequantize")
            else value.detach().cpu().clone()
        )
        for name, value in quantized_model.state_dict().items()
    }
    if any(
        value.is_floating_point() and not bool(torch.isfinite(value).all())
        for value in materialized_state.values()
    ):
        raise RuntimeError("TorchAO materialization produced a non-finite tensor")
    return DenseState(quantized_names, materialized_state)


def probe_logits(
    quantized_model: Any,
    subject_model: Any,
    tokenizer: Any,
    records: tuple[dict[str, str], ...],
    torch: Any,
) -> tuple[float, float, int]:
    """Measure next-token differences without imposing a comparison policy."""
    probe = tokenizer(
        [record["prompt"] for record in records],
        add_special_tokens=True,
        padding=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        live_logits = quantized_model(**probe, use_cache=False).logits
        materialized_logits = subject_model(**probe, use_cache=False).logits
    if not bool(torch.isfinite(live_logits).all()) or not bool(
        torch.isfinite(materialized_logits).all()
    ):
        raise RuntimeError("TorchAO materialization probe produced non-finite logits")
    record_indices = torch.arange(len(records))
    final_positions = probe["attention_mask"].sum(dim=1) - 1
    live_next_token_logits = live_logits[record_indices, final_positions].float()
    materialized_next_token_logits = materialized_logits[
        record_indices, final_positions
    ].float()
    logit_delta = (live_next_token_logits - materialized_next_token_logits).abs()
    if not bool(torch.isfinite(logit_delta).all()):
        raise RuntimeError(
            "TorchAO materialization probe produced a non-finite difference"
        )
    max_abs_logit_delta = float(logit_delta.max())
    mean_abs_logit_delta = float(logit_delta.mean())
    top1_agreement_count = int(
        (
            live_next_token_logits.argmax(dim=-1)
            == materialized_next_token_logits.argmax(dim=-1)
        )
        .sum()
        .item()
    )
    return max_abs_logit_delta, mean_abs_logit_delta, top1_agreement_count

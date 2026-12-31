"""A smaller prefill step is an explicit continuous worker capability."""

from pathlib import Path

import pytest

from invarlock.core.runtime_provider.offline_profile import (
    PlanValidator,
    explicit_step_tokens,
    validate_model,
)
from invarlock.workflows.contracts import expectations, read, validate
from tests.workflows.test_continuous import setup_plan


@pytest.fixture
def chunked(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    model = plan["subject"]
    model.update(batch_size=1, context=128, output=32, batch_tokens=256)
    model["settings"].update(cache=False, chunked_prefill=True, engine_step_tokens=64)
    return plan, read(trust)["signer"]


def test_chunking_requires_explicit_compatible_settings(chunked):
    plan, signer = chunked
    model = plan["subject"]
    settings = model["settings"]
    root = Path(__file__).resolve().parents[2]
    validators = [
        PlanValidator(read(root / directory / "workflow_plan.schema.json"))
        for directory in ("contracts", "src/invarlock/_data/contracts")
    ]

    def reject():
        with pytest.raises(ValueError):
            explicit_step_tokens(model)
        with pytest.raises(ValueError):
            validate_model(model)
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, signer))
        assert not any(v.is_valid(plan) for v in validators)

    for key, invalid in {
        "engine_step_tokens": (None, True, 1.0, "1", 0),
        "strict": (True, 0),
        "cache": (True, 0),
        "scheduler": ("continuous", None),
        "chunked_prefill": (False, 1, "true", None),
    }.items():
        old = settings.pop(key)
        if key != "chunked_prefill":
            reject()
        for value in invalid:
            settings[key] = value
            reject()
        settings[key] = old
    assert all(v.is_valid(plan) for v in validators)


def test_chunking_does_not_change_reservation_or_legacy_step_limits(chunked):
    plan, signer = chunked
    model = plan["subject"]
    settings = model["settings"]
    for step in (1, 127):
        settings["engine_step_tokens"] = step
        assert explicit_step_tokens(model) == step
        validate(plan, expectations(plan, signer))
    model["batch_size"] = 96
    settings.update(precision="fp8", deep_gemm_warmup="skip", batch_invariant=True)
    for step in (95, 128, 256):
        settings["engine_step_tokens"] = step
        with pytest.raises(ValueError, match="step token limit"):
            explicit_step_tokens(model)
    settings["engine_step_tokens"] = 96
    approved = expectations(plan, signer)
    validate(plan, approved)
    for override in ({"output": 128}, {"batch_tokens": 127}, {"provider": "synthetic"}):
        with pytest.raises(ValueError):
            validate_model({**model, **override})
    del settings["chunked_prefill"]
    with pytest.raises(ValueError, match="step token limit"):
        validate_model(model)
    settings["engine_step_tokens"] = 128
    validate(plan, expectations(plan, signer))
    with pytest.raises(ValueError, match="inventory mismatch"):
        validate(plan, approved)

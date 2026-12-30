"""Wide admission is specific to non-strict continuous workflow workers."""

from pathlib import Path

import pytest

from invarlock.core.runtime_provider.offline_profile import (
    PlanValidator,
    decode,
    permitted_batch,
    validate_model,
)
from invarlock.workflows.contracts import encode, expectations, read, validate
from tests.workflows.test_continuous import setup_plan


@pytest.fixture(params=["contracts", "src/invarlock/_data/contracts"])
def schemas(request):
    return Path(__file__).resolve().parents[2] / request.param


def test_invalid_width_still_reports_the_legacy_field(tmp_path, schemas):
    path, _, _ = setup_plan(tmp_path)
    plan = read(path)
    validator = PlanValidator(read(schemas / "workflow_plan.schema.json"))
    for value in (None, False, "32", [], {}, 128.0):
        plan["baseline"]["batch_size"] = value
        error = next(validator.iter_errors(plan))
        assert (error.json_path, error.validator) == ("$.baseline.batch_size", "type")


def test_wide_model_requires_continuous_workflow(tmp_path, schemas):
    path, _, _ = setup_plan(tmp_path)
    plan = read(path)
    validator = PlanValidator(read(schemas / "workflow_plan.schema.json"))
    model = plan["subject"]
    settings = model["settings"]

    def reject():
        assert not validator.is_valid(plan)
        with pytest.raises(ValueError):
            validate_model(model)

    model["batch_size"] = 65
    del settings["scheduler"]
    reject()
    settings["scheduler"] = "continuous-v1"
    settings["strict"] = True
    reject()
    settings["strict"] = False
    model["provider"] = "synthetic"
    reject()
    model["provider"] = "vllm_offline"
    model["settings"] = None
    reject()
    model["settings"] = settings
    for width in (513, True, 65.0, "128", None):
        model["batch_size"] = width
        reject()
    for width in (64, 65, 128, 256, 512):
        model["batch_size"] = width
        assert validator.is_valid(plan)
        validate_model(model)


def test_wide_profile_pins_and_step_limit(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    signer = read(trust)["signer"]
    original = expectations(plan, signer)
    model = plan["subject"]
    model.update(batch_size=512, batch_tokens=262144)
    model["settings"].update(
        precision="fp8",
        deep_gemm_warmup="skip",
        engine_step_tokens=65536,
        cache=False,
        batch_invariant=True,
        token_evidence="sha256-v1",
    )
    validate(plan, expectations(plan, signer))
    with pytest.raises(ValueError, match="inventory mismatch"):
        validate(plan, original)
    model.update(context=256, output=32)
    model["settings"]["engine_step_tokens"] = 511
    with pytest.raises(ValueError, match="step token limit"):
        validate_model(model)
    model["settings"]["engine_step_tokens"] = 512
    validate(plan, expectations(plan, signer))


def test_wide_implicit_step_must_allow_one_token_per_slot(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    signer = read(trust)["signer"]
    model = plan["subject"]
    assert "engine_step_tokens" not in model["settings"]
    model.update(context=32, output=8, batch_size=64, batch_tokens=32)
    validate(plan, expectations(plan, signer))
    for width in (65, 512):
        model.update(batch_size=width, batch_tokens=width - 1)
        with pytest.raises(ValueError, match="step token limit"):
            validate_model(model)
        with pytest.raises(ValueError, match="step token limit"):
            validate(plan, expectations(plan, signer))
        model["batch_tokens"] = width
        validate(plan, expectations(plan, signer))


def test_legacy_and_native_limits_unchanged(tmp_path, schemas):
    path, _, _ = setup_plan(tmp_path)
    plan = read(path)
    validator = PlanValidator(read(schemas / "workflow_plan.schema.json"))
    fixed = plan["subject"]
    del fixed["settings"]["scheduler"]
    fixed["batch_size"] = plan["baseline"]["batch_size"] = 64
    assert validator.is_valid(plan)
    validate_model(fixed)
    plan["baseline"]["batch_size"] = 65
    assert not validator.is_valid(plan)
    assert permitted_batch("vllm_offline", 64)
    assert not permitted_batch("vllm_offline", 65)
    assert not permitted_batch("hf_transformers", 2)

    def native():
        return decode(
            {
                "profile": encode(fixed).decode(),
                "context_length": fixed["context"],
                "batch_size": fixed["batch_size"],
                "max_output_tokens": fixed["output"],
                "seed": fixed["seed"],
                "timeout_seconds": 60,
            }
        )

    assert native() == fixed
    fixed["batch_size"] = 65
    with pytest.raises(ValueError):
        native()
    fixed["settings"]["scheduler"] = "continuous-v1"
    with pytest.raises(ValueError):
        native()


def test_qualification_width_bounds(schemas):
    schema = read(schemas / "workflow_qualification.schema.json")
    validator = PlanValidator({"$defs": schema["$defs"], "$ref": "#/$defs/limits"})
    limits = {
        "cap": 64,
        "minimum_peak": 64,
        "worker_sessions": [512],
        "minimum_cohort_changes": 1,
    }
    for field in ("cap", "minimum_peak"):
        for value in (0, 513, True, 65.0, "128", None):
            assert not validator.is_valid({**limits, field: value})
    for width in (64, 65, 128, 256, 512):
        limits.update(cap=width, minimum_peak=width)
        assert validator.is_valid(limits)

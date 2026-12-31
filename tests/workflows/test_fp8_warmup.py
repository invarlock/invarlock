"""The explicit FP8 warmup policy is distinct from historical strict execution."""

from pathlib import Path

import pytest

from invarlock.core.runtime_provider.offline_profile import (
    PlanValidator,
    validate_model,
)
from invarlock.workflows import expectations, preflight
from invarlock.workflows.contracts import digest, encode, read, validate
from invarlock.workflows.providers import DockerWorker, receipt_check
from tests.workflows.test_continuous import install, setup_plan


def _fp8(plan):
    model = plan["subject"]
    # Strict execution would otherwise fail for a different reason.
    model["batch_size"] = 1
    model["settings"].update(precision="fp8", strict=False, cache=False)
    return model


@pytest.mark.parametrize("directory", ["contracts", "src/invarlock/_data/contracts"])
def test_warmup_schema_closed(tmp_path, directory):
    schema = (
        Path(__file__).resolve().parents[2] / directory / "workflow_plan.schema.json"
    )
    validator = PlanValidator(read(schema))
    path, _, _ = setup_plan(tmp_path)
    plan = read(path)
    settings = _fp8(plan)["settings"]
    assert validator.is_valid(plan)
    for value in (None, True, False, 1, "", "SKIP", "skip ", "auto", "relax"):
        settings["deep_gemm_warmup"] = value
        assert not validator.is_valid(plan)
    settings["deep_gemm_warmup"] = "skip"
    for key, value in (("precision", "bf16"), ("strict", True)):
        old = settings[key]
        settings[key] = value
        assert not validator.is_valid(plan)
        settings[key] = old
    del settings["scheduler"]
    assert not validator.is_valid(plan)
    settings["scheduler"] = "continuous-v1"
    assert validator.is_valid(plan)


def test_warmup_validates_profile_and_invalidates_prior_approval(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    model = _fp8(plan)
    signer = read(trust)["signer"]
    settings = model["settings"]
    original = expectations(plan, signer)
    validate(plan, original)

    def reject():
        with pytest.raises(ValueError):
            validate_model(model)
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, signer))

    for value in (None, True, False, 1, "", "SKIP", "skip ", "auto", "relax"):
        settings["deep_gemm_warmup"] = value
        reject()
    settings["deep_gemm_warmup"] = "skip"
    settings["precision"] = "bf16"
    reject()
    settings.update(precision="fp8", strict=True)
    reject()
    settings["strict"] = False
    del settings["scheduler"]
    reject()
    settings["scheduler"] = "continuous"
    reject()
    settings["scheduler"] = "continuous-v1"
    model["provider"] = "synthetic"
    reject()
    model["provider"] = "vllm_offline"
    validate_model(model)
    validate(plan, expectations(plan, signer))
    with pytest.raises(ValueError, match="inventory mismatch"):
        validate(plan, original)
    model["batch_size"] = 32
    settings.update(
        batch_invariant=True, engine_step_tokens=32768, token_evidence="sha256-v1"
    )
    validate_model(model)
    validate(plan, expectations(plan, signer))


@pytest.mark.parametrize("tokenize_only", [True, False])
def test_warmup_receipts_are_exact_and_opt_in(tmp_path, monkeypatch, tokenize_only):
    path, _, _ = setup_plan(tmp_path)
    plan = read(path)
    model = _fp8(plan)
    install(monkeypatch)

    def check(receipt):
        receipt_check(model, receipt, preflight=tokenize_only)

    for precision, strict in (("bf16", False), ("fp8", True), ("fp8", False)):
        model["settings"].update(precision=precision, strict=strict)
        validate_model(model)
        receipt = DockerWorker(model, tmp_path, tokenize_only, 1).receipt
        check(receipt)
        with pytest.raises(ValueError):
            check(dict(receipt, deep_gemm_warmup="skip"))

    model["settings"]["deep_gemm_warmup"] = "skip"
    receipt["model"] = digest(model)
    with pytest.raises(ValueError):
        check(receipt)
    for value in (None, True, False, 1, "SKIP", "auto", "relax"):
        with pytest.raises(ValueError):
            check(dict(receipt, deep_gemm_warmup=value))
    check(dict(receipt, deep_gemm_warmup="skip"))


def test_warmup_schedule_reports_only_explicit_choice(tmp_path, monkeypatch):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    model = _fp8(plan)
    install(monkeypatch)
    init = DockerWorker.__init__

    def start(self, model, root, preflight, timeout):
        init(self, model, root, preflight, timeout)
        if "deep_gemm_warmup" in model["settings"]:
            self.receipt["deep_gemm_warmup"] = model["settings"]["deep_gemm_warmup"]
        receipt_check(model, self.receipt, preflight=preflight)

    monkeypatch.setattr(DockerWorker, "__init__", start)

    def status():
        path.write_bytes(encode(plan))
        trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
        deployments = preflight(path, trust)["deployments"]
        assert "deep_gemm_warmup" not in deployments["baseline"]
        return deployments["subject"]

    model["settings"]["strict"] = True
    assert "deep_gemm_warmup" not in status()
    model["settings"].update(strict=False, deep_gemm_warmup="skip")
    assert status()["deep_gemm_warmup"] == "skip"

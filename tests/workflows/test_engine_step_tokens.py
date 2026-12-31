"""Independent vLLM step and admission limits, including historical receipts."""

from pathlib import Path

import pytest

from invarlock.core.runtime_provider.offline_profile import (
    PlanValidator,
    validate_model,
)
from invarlock.workflows import expectations, preflight
from invarlock.workflows.contracts import digest, encode, read, validate
from invarlock.workflows.providers import DockerWorker, receipt_check
from tests.workflows.test_continuous import backend, install, request, setup_plan


@pytest.mark.parametrize("directory", ["contracts", "src/invarlock/_data/contracts"])
def test_step_schema_closed(tmp_path, directory):
    schema = (
        Path(__file__).resolve().parents[2] / directory / "workflow_plan.schema.json"
    )
    validator = PlanValidator(read(schema))
    path, _, _ = setup_plan(tmp_path)
    plan = read(path)
    settings = plan["subject"]["settings"]
    assert validator.is_valid(plan)
    for value in (None, True, 32.0, "32", 0, 16777217):
        settings["engine_step_tokens"] = value
        assert not validator.is_valid(plan)
    settings["engine_step_tokens"] = plan["subject"]["context"]
    del settings["scheduler"]
    assert not validator.is_valid(plan)
    settings["scheduler"] = "continuous-v1"
    assert validator.is_valid(plan)


def test_step_requires_continuous_vllm_and_both_bounds(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    signer = read(trust)["signer"]
    model = plan["subject"]
    model.update(context=32, output=8, batch_size=4, batch_tokens=128)
    original = expectations(plan, signer)
    validate(plan, original)

    def reject():
        with pytest.raises(ValueError):
            validate_model(model)
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, signer))

    settings = model["settings"]
    for value in (True, None, "64", 64.0, 31, 129):
        settings["engine_step_tokens"] = value
        reject()
    settings["engine_step_tokens"] = 32
    model["batch_size"] = 64
    reject()
    settings["engine_step_tokens"] = 64
    del settings["scheduler"]
    reject()
    settings["scheduler"] = "continuous-v1"
    model["provider"] = "synthetic"
    reject()
    model["provider"] = "vllm_offline"
    for width, step in ((4, 32), (64, 64), (64, 128)):
        model["batch_size"] = width
        settings["engine_step_tokens"] = step
        validate_model(model)
        validate(plan, expectations(plan, signer))
        with pytest.raises(ValueError, match="inventory mismatch"):
            validate(plan, original)


@pytest.mark.parametrize("preflight", [True, False])
def test_step_receipt_requires_explicit_confirmation(tmp_path, monkeypatch, preflight):
    path, _, _ = setup_plan(tmp_path)
    model = read(path)["subject"]
    model.update(context=32, output=8, batch_tokens=128)
    install(monkeypatch)
    receipt = DockerWorker(model, tmp_path, preflight, 1).receipt
    receipt_check(model, receipt, preflight=preflight)
    with pytest.raises(ValueError):
        receipt_check(model, dict(receipt, engine_step_tokens=64), preflight=preflight)

    # A worker echoing the model digest alone may have ignored the step limit.
    model["settings"]["engine_step_tokens"] = 64
    receipt["model"] = digest(model)
    with pytest.raises(ValueError):
        receipt_check(model, receipt, preflight=preflight)
    for value in (None, True, 64.0, "64", 128):
        with pytest.raises(ValueError):
            receipt_check(
                model, dict(receipt, engine_step_tokens=value), preflight=preflight
            )
    receipt_check(model, dict(receipt, engine_step_tokens=64), preflight=preflight)


def test_preflight_separates_live_reservation_from_step(tmp_path, monkeypatch):
    path, trust, _ = setup_plan(tmp_path)
    install(monkeypatch)
    legacy = preflight(path, trust)["deployments"]["subject"]
    assert "engine_step_tokens" not in legacy
    plan = read(path)
    model = plan["subject"]
    model.update(context=32768, batch_size=32, batch_tokens=131072)
    model["settings"]["engine_step_tokens"] = 65536
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    init = DockerWorker.__init__

    def start(self, model, root, preflight, timeout):
        init(self, model, root, preflight, timeout)
        self.receipt["engine_step_tokens"] = model["settings"]["engine_step_tokens"]

    monkeypatch.setattr(DockerWorker, "__init__", start)
    status = preflight(path, trust)["deployments"]
    assert status["subject"]["active_token_limit"] == 131072
    assert status["subject"]["engine_step_tokens"] == 65536
    assert "engine_step_tokens" not in status["baseline"]


def test_step_limit_does_not_replace_the_live_reservation(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    model = plan["subject"]
    model.update(context=32, output=8, batch_size=4, batch_tokens=96)
    model["settings"]["engine_step_tokens"] = 32
    validate(plan, expectations(plan, read(trust)["signer"]))
    engine, runner = backend(model)
    jobs = [request(i, i, 24) for i in range(4)]
    with pytest.raises(ValueError, match="active token budget"):
        runner.tick(jobs, [])
    assert not engine.adds
    # Three requests reserve 96 tokens while the engine can process 32 per step.
    runner.tick(jobs[:3], [])
    assert len(engine.adds) == 3
    runner.close()

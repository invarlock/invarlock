"""The batch-invariance request and its receipt are explicit, opt-in facts."""

import subprocess
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from invarlock.core.runtime_provider.offline_profile import validate_model
from invarlock.workflows import collect, expectations, publish, verify
from invarlock.workflows.contracts import digest, encode, read, signed, validate
from invarlock.workflows.providers import DockerWorker, receipt_check
from tests.workflows.test_continuous import install, setup_plan


def requested(tmp_path):
    path, trust, key = setup_plan(tmp_path, "analysis")
    plan = read(path)
    plan["subject"]["settings"].update(cache=False, batch_invariant=True)
    return path, trust, key, plan


def test_closed_invariant_profile(tmp_path):
    _, trust, _, plan = requested(tmp_path)
    signer = read(trust)["signer"]
    model = plan["subject"]
    settings = model["settings"]
    model["batch_size"] = 1
    for change in (
        {"batch_invariant": False},
        {"batch_invariant": 1},
        {"batch_invariant": "true"},
        {"batch_invariant": None},
        {"cache": True},
        {"strict": True},
        {"scheduler": "other"},
        {},
    ):
        model["settings"] = {**settings, **change}
        if not change:
            del model["settings"]["scheduler"]
        with pytest.raises(ValueError):
            validate_model(model)
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, signer))
    model["settings"] = settings
    validate_model(model)
    validate(plan, expectations(plan, signer))
    with pytest.raises(ValueError, match="inventory mismatch"):
        validate(plan, read(trust))


@pytest.mark.parametrize("preflight", [True, False])
def test_invariant_receipt_and_launch_environment(tmp_path, monkeypatch, preflight):
    _, _, _, plan = requested(tmp_path)
    model = plan["subject"]
    cfg = model["settings"]
    receipt = {
        k: cfg[k]
        for k in ("tokenizer", "backend", "image", "wheel", "precision", "scheduler")
    }
    receipt.update(
        model=digest(model),
        artifact=model["artifact"],
        quantization=digest(None),
        tensor_types=digest([]),
        cache_scope="disabled",
    )
    if not preflight:
        receipt.update(device=cfg["device"], torch="fixture", cuda="fixture", memory=1)
    with pytest.raises(ValueError):
        receipt_check(model, receipt, preflight=preflight)
    for invalid in (1, False, "true", None):
        with pytest.raises(ValueError):
            receipt_check(
                model, dict(receipt, batch_invariant=invalid), preflight=preflight
            )
    commands = []

    def spawn(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdin=None, stdout=None, wait=lambda timeout: 0)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(DockerWorker, "exchange", lambda self, request: receipt.copy())
    flag = "--env=VLLM_BATCH_INVARIANT=1"
    receipt["batch_invariant"] = True
    DockerWorker(model, tmp_path, preflight, 10).close(force=False)
    assert commands[-1].count(flag) == 1
    del cfg["batch_invariant"]
    receipt["model"] = digest(model)
    with pytest.raises(ValueError):
        receipt_check(model, receipt, preflight=preflight)
    del receipt["batch_invariant"]
    DockerWorker(model, tmp_path, preflight, 10).close(force=False)
    assert all("VLLM_BATCH_INVARIANT" not in arg for arg in commands[-1])


def test_invariant_signed_collection_and_replay(tmp_path, monkeypatch):
    path, trust, key, plan = requested(tmp_path)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    journal = tmp_path / "journal"
    evidence = tmp_path / "evidence"
    collect(path, trust, key, journal, "baseline")
    install(monkeypatch)
    init = DockerWorker.__init__

    def start(self, model, root, preflight, timeout):
        init(self, model, root, preflight, timeout)
        self.receipt["batch_invariant"] = True

    monkeypatch.setattr(DockerWorker, "__init__", start)
    assert collect(path, trust, key, journal, "subject")["complete"]
    published = publish(path, trust, key, journal, evidence)
    replayed = verify(evidence, trust)
    assert replayed == published
    assert replayed["providers"]["subject"]["batch_invariant"] is True
    assert "batch_invariant" not in replayed["providers"]["baseline"]

    # A trusted signature does not authorize a weaker execution condition.
    page = evidence / "subject-000000.json"
    body = read(page)["body"]
    del body["receipt"]["batch_invariant"]
    signer = load_pem_private_key(key.read_bytes(), password=None)
    page.write_bytes(encode(signed(body, signer)))
    with pytest.raises(ValueError, match="missing batch invariance confirmation"):
        verify(evidence, trust)

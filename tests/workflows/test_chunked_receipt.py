"""Preflight and generation bind the same optional prefill setting."""

import pytest

from invarlock.workflows import expectations, preflight
from invarlock.workflows.contracts import digest, encode, read
from invarlock.workflows.providers import DockerWorker, receipt_check
from tests.workflows.test_continuous import install, setup_plan


@pytest.mark.parametrize("tokenize_only", [True, False])
def test_chunked_receipt_requires_literal_confirmation(
    tmp_path, monkeypatch, tokenize_only
):
    path, _, _ = setup_plan(tmp_path)
    model = read(path)["subject"]
    model.update(context=128, output=16, batch_tokens=256)
    settings = model["settings"]
    settings.update(cache=False, engine_step_tokens=128)
    install(monkeypatch)
    receipt = DockerWorker(model, tmp_path, tokenize_only, 1).receipt
    receipt["engine_step_tokens"] = 128

    def check(row):
        receipt_check(model, row, preflight=tokenize_only)

    check(receipt)
    with pytest.raises(ValueError):
        check(dict(receipt, chunked_prefill=True))

    settings.update(chunked_prefill=True, engine_step_tokens=32)
    receipt.update(model=digest(model), engine_step_tokens=32)
    with pytest.raises(ValueError, match="chunked prefill"):
        check(receipt)
    for value in (None, False, 1, 1.0, "true"):
        with pytest.raises(ValueError, match="chunked prefill"):
            check(dict(receipt, chunked_prefill=value))
    receipt["chunked_prefill"] = True
    check(receipt)
    with pytest.raises(ValueError, match="step token"):
        check(dict(receipt, engine_step_tokens=128))


def test_preflight_retains_full_opening_with_smaller_steps(tmp_path, monkeypatch):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    model = plan["subject"]
    model.update(context=4096, output=512, batch_tokens=8192)
    model["settings"].update(cache=False, chunked_prefill=True, engine_step_tokens=256)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    opening = [1] * 3072
    install(monkeypatch, render=lambda messages: opening)
    init = DockerWorker.__init__

    def start(self, model, root, preflight, timeout):
        init(self, model, root, preflight, timeout)
        self.receipt.update(chunked_prefill=True, engine_step_tokens=256)
        receipt_check(model, self.receipt, preflight=preflight)

    monkeypatch.setattr(DockerWorker, "__init__", start)
    status = preflight(path, trust)["deployments"]
    assert "chunked_prefill" not in status["baseline"]
    subject = status["subject"]
    assert subject["chunked_prefill"] is True
    assert subject["engine_step_tokens"] == 256
    assert subject["active_token_limit"] == 8192
    assert subject["largest"] == 3072
    assert subject["output_reserve"] == 512
    assert subject["context_headroom"] == 512

    opening.extend([1] * 513)
    with pytest.raises(ValueError, match="opening exceeds context"):
        preflight(path, trust)

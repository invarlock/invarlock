"""Offline host and recipient replay with a simulated, sliced prefill."""

import json
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from invarlock.workflows import collect, expectations, verify
from invarlock.workflows.contracts import digest, encode, read, signed
from invarlock.workflows.providers import DockerWorker, receipt_check
from invarlock.workflows.sessions import opening
from tests.workflows.test_continuous import install, invoke, setup_plan

STEP = 8192


def _request(root):
    path, trust, key = setup_plan(root, "analysis", count=2)
    plan = read(path)
    plan["checkpoint_encoding"] = "replies-v1"
    plan["subject"]["settings"].update(
        cache=False,
        engine_step_tokens=STEP,
        chunked_prefill=True,
        token_evidence="sha256-v1",
        stop_ids=[257],
    )
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    return path, trust, key


def _render(messages):
    # One token for the fixture's filler. All other bytes, including the
    # arithmetic inputs at the end of the long prompt, remain distinguishable.
    return list(encode(messages).replace(b"context ", b"\0"))


def _simulate(monkeypatch):
    def tick(engine, request):
        def steps():
            # Complete the most recent admission first. No prompt or response
            # cache. The answer depends on the final slice of this request.
            key = next(reversed(engine.active))
            prompt = engine.active[key]["prompt_token_ids"]
            received = []
            for start in range(0, len(prompt), STEP):
                received.extend(prompt[start : start + STEP])
                if len(received) < len(prompt):
                    yield []
            messages = json.loads(bytes(received).replace(b"\0", b"context "))
            terms = messages[-1]["content"].split("Sum ")[1].split()
            answer = json.dumps({"value": int(terms[0]) + int(terms[2]), "unit": "kg"})
            choice = SimpleNamespace(
                text=answer, token_ids=[*answer.encode(), 257], finish_reason="stop"
            )
            del engine.active[key]
            yield [
                SimpleNamespace(
                    request_id=key,
                    prompt_token_ids=received,
                    finished=True,
                    outputs=[choice],
                )
            ]

        engine.emit = steps().__next__

    machines = install(monkeypatch, tick, render=_render)
    init = DockerWorker.__init__

    def start(self, model, root, preflight, timeout):
        init(self, model, root, preflight, timeout)
        self.receipt.update(
            chunked_prefill=True, engine_step_tokens=STEP, token_evidence="sha256-v1"
        )
        receipt_check(model, self.receipt, preflight=preflight)

    monkeypatch.setattr(DockerWorker, "__init__", start)
    return machines


def test_chunked_signed_pages_bind_settings_and_cases(tmp_path, monkeypatch):
    path, trust, key = _request(tmp_path)
    _simulate(monkeypatch)
    cli = ["evaluate", path, "--workflow-trust", trust, "--signing-key", key]
    assert invoke(*cli)["policy_result"] == "pass"
    evidence = tmp_path / "evidence"
    page = evidence / "subject-000000.json"
    original = page.read_bytes()
    signer = load_pem_private_key(key.read_bytes(), password=None)

    def reject(body, reason):
        page.write_bytes(encode(signed(body, signer)))
        with pytest.raises(ValueError, match=reason):
            verify(evidence, trust)

    body = json.loads(original)["body"]
    body["rows"] = read(evidence / "subject-000001.json")["body"]["rows"]
    reject(body, "substituted or misordered case")
    body = json.loads(original)["body"]
    body["receipt"]["engine_step_tokens"] = STEP // 2
    reject(body, "unconfirmed engine step token limit")
    body = json.loads(original)["body"]
    del body["receipt"]["chunked_prefill"]
    reject(body, "unconfirmed chunked prefill")
    assert (
        invoke("verify", evidence, "--trust-profile", trust, code=4)["verified"]
        is False
    )


def test_chunked_resume_preserves_full_inputs_and_pairing(tmp_path, monkeypatch):
    path, trust, key = _request(tmp_path)
    machines = _simulate(monkeypatch)
    cli = ["evaluate", path, "--workflow-trust", trust]
    deployment = invoke(*cli, "--preflight")["deployments"]["subject"]
    assert deployment["chunked_prefill"] is True
    assert deployment["engine_step_tokens"] == STEP
    plan, approved = read(path), read(trust)
    model = plan["subject"]
    first = plan["workflows"][0]["scenarios"][0]["variants"][0]
    tokens = _render(opening(plan["template"], first))
    assert deployment["largest"] == len(tokens)
    assert deployment["active_token_limit"] == model["batch_tokens"]
    assert 2 * STEP < deployment["largest"] <= model["context"] - model["output"]
    journal = tmp_path / "journal"
    cli += ["--signing-key", key, "--workflow-stage"]
    assert invoke(*cli, "baseline")["complete"]
    partial = invoke(*cli, "subject", "--max-batches", "2")
    assert not partial["complete"] and partial["records"] == 2
    page = journal / "subject-000000.json"
    snapshot = page.read_bytes()
    row = read(page)["body"]["rows"][0]
    reply = row["replies"][0]
    assert reply["input_tokens"] == deployment["largest"]
    assert machines[0].adds[0][1]["prompt_token_ids"] == tokens
    assert reply["rendered"] == digest(tokens)
    assert reply["tokens"]["sha256"] == digest([*reply["text"].encode(), 257])
    assert machines[0].steps == 4  # Three long slices and one short prompt.

    # Neither stale approval nor independently approving a new step permits
    # a changed deployment to resume the old journal.
    model["settings"]["engine_step_tokens"] = STEP // 2
    path.write_bytes(encode(plan))
    with pytest.raises(ValueError, match="inventory mismatch"):
        collect(path, trust, key, journal, "subject")
    trust.write_bytes(encode(expectations(plan, approved["signer"])))
    with pytest.raises(ValueError, match="different journal plan"):
        collect(path, trust, key, journal, "subject")
    assert len(machines) == 1
    model["settings"]["engine_step_tokens"] = STEP
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(approved))
    resumed = invoke(*cli, "subject")
    assert resumed["complete"] and resumed["records"] == 4
    assert resumed["attempts"]["subject"] == {"batches": 4, "unresolved": 0}
    assert [len(m.adds) for m in machines] == [2, 2]
    assert page.read_bytes() == snapshot
    profile = invoke(*cli, "publish")
    evidence = tmp_path / "evidence"
    assert invoke("verify", evidence, "--trust-profile", trust) == profile
    assert verify(evidence, trust) == profile
    assert profile["policy_result"] == "pass"
    assert profile["providers"]["subject"]["chunked_prefill"] is True
    assert "chunked_prefill" not in profile["providers"]["baseline"]
    workflow = profile["workflows"][0]
    assert workflow["variant_results"]["matched"] == 4
    for variant in workflow["variants"]:
        assert (
            variant["baseline"]["answer_sha256"] == variant["subject"]["answer_sha256"]
        )

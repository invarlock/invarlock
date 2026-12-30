"""Worker-supplied token identities and admission metadata in signed sessions."""

from copy import deepcopy

import pytest
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from invarlock.core.runtime_provider.offline_profile import validate_model
from invarlock.workflows import collect, expectations, publish, verify
from invarlock.workflows.contracts import digest, encode, read, signed, validate
from invarlock.workflows.providers import DockerWorker, receipt_check
from invarlock.workflows.schedule import jobs, session
from invarlock.workflows.storage import project, reserve
from tests.workflows.test_continuous import install, setup_plan


def test_token_evidence_contract(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    signer = read(trust)["signer"]
    model = plan["subject"]
    original = model["settings"].copy()
    for setting in (True, 1, "sha256", None, "SHA256-v1"):
        model["settings"] = dict(original, token_evidence=setting)
        with pytest.raises(ValueError):
            validate_model(model)
        with pytest.raises(ValueError):
            validate(plan, expectations(plan, signer))
    settings = dict(original, token_evidence="sha256-v1")
    model["settings"] = settings.copy()
    del model["settings"]["scheduler"]
    with pytest.raises(ValueError):
        validate_model(model)
    with pytest.raises(ValueError):
        validate(plan, expectations(plan, signer))
    model["settings"] = settings
    validate(plan, expectations(plan, signer))


@pytest.mark.parametrize("preflight", [True, False])
def test_token_evidence_receipt(tmp_path, monkeypatch, preflight):
    path, _, _ = setup_plan(tmp_path)
    model = read(path)["subject"]
    install(monkeypatch)
    worker = DockerWorker(model, tmp_path, preflight, 1)
    receipt = worker.receipt
    receipt_check(model, receipt, preflight=preflight)
    receipt["token_evidence"] = "sha256-v1"
    with pytest.raises(ValueError):
        receipt_check(model, receipt, preflight=preflight)
    model["settings"]["token_evidence"] = "sha256-v1"
    receipt["model"] = digest(model)
    receipt_check(model, receipt, preflight=preflight)
    for bad in (None, True, "sha256"):
        with pytest.raises(ValueError):
            receipt_check(model, dict(receipt, token_evidence=bad), preflight=preflight)
    del receipt["token_evidence"]
    with pytest.raises(ValueError):
        receipt_check(model, receipt, preflight=preflight)


def turn(s, ordinal=0):
    rendered = digest(s.messages)
    return {
        "request_id": s.request_id(rendered),
        "input_tokens": 5,
        "output_tokens": 2,
        "elapsed_ms": 1,
        "finish": "stop",
        "rendered": rendered,
        "text": "done",
        "tokens": {
            "worker": digest("worker"),
            "ordinal": ordinal,
            "width": 1,
            "cohort": digest([s.scope]),
            "sha256": digest([42, 1]),
            "stop_id": 1,
        },
    }


def test_token_evidence_turn_validation(tmp_path):
    path, _, _ = setup_plan(tmp_path)
    plan = read(path)
    job = jobs(plan, "subject", {})[0]
    s = session(plan, "subject", job)
    valid = turn(s)
    with pytest.raises(ValueError):
        s.apply(valid)
    plan["subject"]["settings"].update(token_evidence="sha256-v1", stop_ids=[1])
    for mutation in (
        {"ordinal": False},
        {"ordinal": -1},
        {"ordinal": 2**65},
        {"width": 0},
        {"width": 3},
        {"width": True},
        {"stop_id": True},
        {"stop_id": 3},
        {"sha256": "a" * 64},
        {"worker": None},
        {"cohort": digest(["someone else"])},
        {"unknown": 1},
    ):
        with pytest.raises(ValueError):
            session(plan, "subject", job).apply(
                dict(valid, tokens={**valid["tokens"], **mutation})
            )
    for bad in (
        {k: v for k, v in valid.items() if k != "tokens"},
        dict(valid, tokens=None),
        dict(valid, output_tokens=0),
        dict(valid, finish="length", tokens={**valid["tokens"], "stop_id": None}),
        dict(valid, finish="length"),
        dict(valid, finish="cancelled", text="", output_tokens=0),
    ):
        with pytest.raises(ValueError):
            session(plan, "subject", job).apply(bad)
    s = session(plan, "subject", job)
    s.apply(dict(valid, text='{"call":"get","key":"x"}'))
    assert not s.stop
    for bad in (turn(s), turn(s, 3)):
        if bad["tokens"]["ordinal"]:
            bad["tokens"]["worker"] = digest("changed")
        with pytest.raises(ValueError):
            deepcopy(s).apply(bad)
    s.apply(turn(s, 3))
    assert s.stop == "answer"
    length = deepcopy(valid)
    length["tokens"]["stop_id"] = None
    session(plan, "subject", job).apply(
        dict(length, finish="length", output_tokens=plan["subject"]["output"])
    )
    session(plan, "subject", job).apply(length)
    del length["tokens"]
    session(plan, "subject", job).apply(
        dict(length, finish="cancelled", text="", output_tokens=0)
    )


@pytest.mark.parametrize("compact", [False, True])
def test_token_reserve_excludes_non_model_observations(tmp_path, compact):
    path, _, _ = setup_plan(tmp_path, "actions", 1)
    plan = read(path)
    if compact:
        plan["checkpoint_encoding"] = "replies-v1"
    tool = jobs(plan, "subject", {})[0]
    old = reserve(plan, "subject", [tool])
    old_baseline = reserve(plan, "baseline", [tool])
    plan["subject"]["settings"]["token_evidence"] = "sha256-v1"
    # Leave room for all planned turns, including maximum-width digest and integer fields.
    record = turn(session(plan, "subject", tool))["tokens"]
    record.update(ordinal=2**63 - 1, width=64, stop_id=2**31 - 1)
    added = reserve(plan, "subject", [tool]) - old
    assert added >= len(encode({"tokens": record})) * plan["limits"]["turns"]
    assert reserve(plan, "baseline", [tool]) == old_baseline
    plan["judge"] = plan["subject"]
    human = {"reviewer": digest("reader")}
    missing = {"reviewer": None, "prompt": {"answer": None}}
    trial = {"reviewer": None, "prompt": {"answer": "done"}}
    assert reserve(plan, "judge", [trial]) > reserve(plan, "judge", [missing])
    assert reserve(plan, "judge", [human]) == reserve(plan, "judge", [missing])


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("role", ["subject", "judge"])
def test_signed_tokens_and_reservations(tmp_path, monkeypatch, compact, role):
    path, trust, key = setup_plan(
        tmp_path, "writing" if role == "judge" else "analysis", 1, role
    )
    plan = read(path)
    if compact:
        plan["checkpoint_encoding"] = "replies-v1"
    item = {"reviewer": None} if role == "judge" else jobs(plan, role, {})[0]
    old = project(plan)
    before = reserve(plan, role, [item])
    plan[role]["settings"]["token_evidence"] = "sha256-v1"
    diff = reserve(plan, role, [item]) - before
    rows = 8 if role == "judge" else 2
    assert diff > 0
    assert (
        project(plan)["projected_journal_bytes"]
        == old["projected_journal_bytes"] + rows * diff
    )
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    journal, evidence = tmp_path / "journal", tmp_path / "evidence"
    install(monkeypatch)
    init = DockerWorker.__init__

    def start(self, model, root, preflight, timeout):
        init(self, model, root, preflight, timeout)
        self.receipt["token_evidence"] = "sha256-v1"

    monkeypatch.setattr(DockerWorker, "__init__", start)
    for stage in (
        ("baseline", "subject", "judge") if role == "judge" else ("baseline", "subject")
    ):
        assert collect(path, trust, key, journal, stage)["complete"]
    assert publish(path, trust, key, journal, evidence) == verify(evidence, trust)
    page = evidence / f"{role}-000000.json"
    body = read(page)["body"]
    row = body["rows"][0]
    reply = row["replies"][0] if compact else row["events"][0]["reply"]
    assert reply["tokens"]["sha256"] == digest([1])
    del reply["tokens"]
    signer = load_pem_private_key(key.read_bytes(), password=None)
    page.write_bytes(encode(signed(body, signer)))
    with pytest.raises(ValueError, match="unsupported workflow fields"):
        verify(evidence, trust)


def test_publication_checks_cohort_across_individually_signed_pages(
    tmp_path, monkeypatch
):
    path, trust, key = setup_plan(tmp_path, "analysis", 1)
    plan = read(path)
    model = plan["subject"]
    model["settings"]["token_evidence"] = "sha256-v1"
    model["batch_tokens"] = model["context"]
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    journal = tmp_path / "journal"
    install(monkeypatch)
    init = DockerWorker.__init__

    def start(self, model, root, preflight, timeout):
        init(self, model, root, preflight, timeout)
        self.receipt["token_evidence"] = "sha256-v1"

    monkeypatch.setattr(DockerWorker, "__init__", start)
    for role in ("baseline", "subject"):
        assert collect(path, trust, key, journal, role)["complete"]
    assert publish(path, trust, key, journal, tmp_path / "valid")["verified"]
    signer = load_pem_private_key(key.read_bytes(), password=None)
    for i in range(2):
        page = journal / f"subject-{i:06}.json"
        body = read(page)["body"]
        reply = body["rows"][0]["events"][0]["reply"]
        assert reply["tokens"]["width"] == 2
        reply["input_tokens"] = model["context"] // 2 - model["output"] + i
        page.write_bytes(encode(signed(body, signer)))
    with pytest.raises(ValueError, match="cohort exceeds token budget"):
        publish(path, trust, key, journal, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()

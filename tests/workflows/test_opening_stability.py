"""A stable probe cannot excuse drift between identical planned messages."""

from itertools import cycle

import pytest

from invarlock.evidence_pack_publication import _load_private_key
from invarlock.workflows import collect, expectations, publish, schedule, verify
from invarlock.workflows.contracts import digest, encode, read, signed_bytes
from invarlock.workflows.providers import DockerWorker
from tests.workflows.test_continuous import (
    install,
    invoke,
    setup_plan,
    use_simulated_engine,
)


@pytest.mark.parametrize("field", ["input_tokens", "rendered"])
def test_duplicate_native_openings_across_count_groups(tmp_path, monkeypatch, field):
    path, trust, _ = setup_plan(tmp_path, count=1)
    machines = install(monkeypatch, render=lambda m: list(digest(m).encode()))
    monkeypatch.setattr(schedule, "count_groups", lambda items: ([s] for s in items))
    cli = [
        "evaluate",
        path,
        "--workflow-trust",
        trust,
        "--preflight",
        "--probe-tool-turn",
    ]
    assert invoke(*cli)["pairs"] == 2
    call = DockerWorker.call
    observed = []

    def changed(self, sessions, op):
        rows = call(self, sessions, op)
        (session,) = sessions
        if session.identifier != "tool-probe":
            observed.append(encode(session.messages))
            if len(observed) == 2:
                rows[0][field] = 1 if field == "input_tokens" else digest("drift")
        return rows

    monkeypatch.setattr(DockerWorker, "call", changed)
    result = invoke(*cli, code=2)
    assert len(observed) == 2 and observed[0] == observed[1]
    assert "unstable" in result["error"] and "subject" in result["error"]
    assert not machines and not (tmp_path / "journal").exists()


def _native(root, monkeypatch, continuous, render, *, width=2, compact=False):
    path, trust, key = setup_plan(root, count=1)
    plan = read(path)
    model = plan["subject"]
    model["batch_size"] = width
    machines = install(monkeypatch, render=render)
    if compact:
        plan["checkpoint_encoding"] = "replies-v1"
    if not continuous:
        del model["settings"]["scheduler"]
        init = DockerWorker.__init__
        call = DockerWorker.call

        def fixed(self, model, *args):
            # Reuse the simulated tokenizer with an ordinary batch receipt.
            settings = dict(model["settings"], scheduler="continuous-v1")
            init(self, dict(model, settings=settings), *args)
            self.receipt["model"] = digest(model)
            del self.receipt["scheduler"], self.receipt["cache_scope"]

        def batch(self, sessions, op):
            rows = call(self, sessions, "count")
            if op == "generate":
                self.steps.adds.extend(s.identifier for s in sessions)
                for row in rows:
                    row.update(
                        text="done", output_tokens=1, elapsed_ms=1, finish="stop"
                    )
            return rows

        monkeypatch.setattr(DockerWorker, "__init__", fixed)
        monkeypatch.setattr(DockerWorker, "call", batch)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    return (path, trust, key, root / "journal"), machines


@pytest.mark.parametrize("continuous", [False, True])
def test_collection_checks_identical_openings_before_generation(
    tmp_path, monkeypatch, continuous
):
    # Counts match each corresponding dispatch, but identical prompts disagree.
    ids = cycle([1, 2])
    args, machines = _native(tmp_path, monkeypatch, continuous, lambda m: [next(ids)])
    path, trust, key, journal = args
    failure = invoke(
        "evaluate",
        path,
        "--workflow-trust",
        trust,
        "--signing-key",
        key,
        "--workflow-stage",
        "subject",
        code=2,
    )
    assert "unstable opening" in failure["error"] and "subject" in failure["error"]
    assert len(machines) == 1 and not machines[0].adds
    assert not list(journal.glob("*.json"))


@pytest.mark.parametrize("continuous", [False, True])
def test_resume_checks_compact_openings(tmp_path, monkeypatch, continuous):
    token = 1
    args, machines = _native(
        tmp_path, monkeypatch, continuous, lambda m: [token], width=1, compact=True
    )
    path, trust, key, journal = args
    if continuous:
        # The only restored completion follows a hole in plan order.
        control = tmp_path / "control.json"
        control.write_bytes(
            encode(
                {
                    "plan": read(trust)["plan"],
                    "role": "subject",
                    "cancel": ["actions/t0-case0/v0"],
                    "drain": False,
                }
            )
        )
        assert collect(*args, "subject", control=control)["records"] == 1
        assert (journal / "subject-000001.json").exists()
    else:
        assert collect(*args, "subject", max_batches=1)["records"] == 1
    prior = {p: p.read_bytes() for p in journal.iterdir()}
    token = 2
    # The combined command may have cached an answer-only projection while
    # checking the peer. It must still restore the full opening on this side.
    failure = invoke(
        "evaluate", path, "--workflow-trust", trust, "--signing-key", key, code=2
    )
    assert "unstable opening" in failure["error"]
    assert len(machines) == 2 and not machines[-1].adds
    assert len(list(journal.glob("subject-*.json"))) == 1
    token = 1
    result = collect(*args, "subject")
    assert result["complete"] and result["records"] == 2
    assert result["attempts"]["subject"]["unresolved"] == int(not continuous)
    assert all(p.read_bytes() == data for p, data in prior.items())


@pytest.mark.parametrize("continuous", [False, True])
def test_conflicting_authenticated_counts_reject_resume_only(
    tmp_path, monkeypatch, continuous
):
    args, machines = _native(tmp_path, monkeypatch, continuous, lambda m: [1], width=1)
    assert collect(*args, "baseline")["complete"]
    assert collect(*args, "subject")["complete"]
    _, trust, key, journal = args
    page = journal / "subject-000001.json"
    body = read(page)["body"]
    body["rows"][0]["events"][0]["reply"]["input_tokens"] += 1
    page.write_bytes(signed_bytes(body, _load_private_key(key)))
    # A historical signed package keeps its original replay semantics.
    out = tmp_path / "out"
    assert publish(*args, out) == verify(out, trust)
    with pytest.raises(ValueError, match="unstable opening"):
        collect(*args, "subject")
    with pytest.raises(ValueError, match="inconsistent deployment journal"):
        collect(*args, "baseline")
    assert len(machines) == 1


def test_openings_scoped_to_one_deployment_and_collection(tmp_path, monkeypatch):
    token = 3
    args, machines = _native(tmp_path, monkeypatch, True, lambda m: [token])
    path, trust, _, _ = args
    plan = read(path)
    use_simulated_engine(plan["baseline"])
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    assert (
        invoke("evaluate", path, "--workflow-trust", trust, "--preflight")["pairs"] == 2
    )
    for token, role in enumerate(("baseline", "subject"), 1):
        assert collect(*args, role)["complete"]
        assert all(p["prompt_token_ids"] == [token] for _, p, _ in machines[-1].adds)
    assert len(machines) == 2
    out = tmp_path / "evidence"
    assert publish(*args, out) == verify(out, trust)


@pytest.mark.parametrize("stage", ["checks", "judge", "mask", "assess"])
def test_dependent_work_rechecks_restored_openings(tmp_path, monkeypatch, stage):
    from invarlock.workflows import assessment_requests, attest

    path, trust, key = setup_plan(tmp_path, "writing", count=1)
    _, signing, assessor = setup_plan(tmp_path / "assessor", count=1)
    plan = read(path)
    plan["checkpoint_encoding"] = "replies-v1"
    use_simulated_engine(plan["judge"])
    if stage == "mask":
        plan["judge"] = None
        plan["workflows"][0]["rating"]["reviewers"] = [digest("one"), digest("two")]
    variants = plan["workflows"][0]["scenarios"][0]["variants"]
    for variant in variants:
        variant["prompt"] = variants[0]["prompt"]
        variant["grade"] = {
            "kind": "assessment",
            "method": digest("method"),
            "material": digest(variant["id"]),
            "assessor": read(signing)["signer"],
        }
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    token = 1
    machines = install(monkeypatch, render=lambda m: [token])
    journal = tmp_path / "journal"
    # Restore one individually valid page from a second collection whose
    # simulated tokenizer disagrees, including its genuine signed start.
    second = tmp_path / "second"
    for root in (journal, second):
        for role in ("baseline", "subject"):
            assert collect(path, trust, key, root, role)["complete"]
        if stage == "checks":
            for item in assessment_requests(path, trust, root):
                if root == journal or item["side"] == "subject":
                    attest(item, assessor, "passed", {}, tmp_path)
        token += 1
    for item in second.glob("subject-000001.*"):
        (journal / item.name).write_bytes(item.read_bytes())
    before = {p: p.read_bytes() for p in journal.iterdir()}
    target = tmp_path / "requests"
    options = ["--output", target] if stage == "assess" else ["--signing-key", key]
    result = invoke(
        "evaluate",
        path,
        "--workflow-trust",
        trust,
        "--workflow-stage",
        stage,
        *options,
        code=2,
    )
    assert "unstable opening" in result["error"]
    assert len(machines) == 2 and not target.exists()
    assert not list(tmp_path.glob("tasks-*.json"))
    assert before == {p: p.read_bytes() for p in journal.iterdir()}

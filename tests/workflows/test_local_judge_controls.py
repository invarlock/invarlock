"""A judge slot can finish on the host without sending a request to the worker."""

import pytest

from examples.workflow_review.criteria import signer
from examples.workflow_review.generate import generate
from invarlock.workflows import collect, preflight, publish, ratings, verify
from invarlock.workflows.collection import Store
from invarlock.workflows.contracts import digest, encode, read
from tests.workflows.test_continuous import install, invoke, use_simulated_engine
from tests.workflows.test_session_boundaries import approve


@pytest.mark.parametrize("kind", ["missing", "ballot"])
@pytest.mark.parametrize(
    "event,kept,dispatches",
    [
        ("hold", (5, 7), (4, 0)),
        ("between", (4, 6), (4, 0)),
        ("drain", (4,), (2, 2)),
        ("removed", (4,), (2, 3)),
    ],
)
def test_local_judge_admission_controls(
    tmp_path, monkeypatch, kind, event, kept, dispatches
):
    # The first four trials fill the lookahead. The next four need no generation.
    path, trust, key = generate(
        tmp_path, selection=["writing", "synthesis"], variants=1, batch_size=2
    )
    plan = read(path)
    use_simulated_engine(plan["judge"])
    journal = tmp_path / "journal"
    local = "synthesis/t0-case0/v0"
    if kind == "missing":
        for side in ("baseline", "subject"):
            script = tmp_path / f"{side}.json"
            answers = read(script)
            answers[local] = [None]
            script.write_bytes(encode(answers))
            plan[side]["artifact"] = digest(answers)
    else:
        people = {signer(f): f for f in (tmp_path / "one", tmp_path / "two")}
        plan["workflows"][1]["rating"]["reviewers"] = list(people)
    approve(path, trust, plan)
    for role in ("baseline", "subject"):
        collect(path, trust, key, journal, role)
    if kind == "ballot":
        collect(path, trust, key, journal, "mask")
        for who, file in people.items():
            task = read(tmp_path / f"tasks-{who[7:]}.json")
            ratings.ballot(
                task,
                file,
                dict.fromkeys(task["items"], 1),
                tmp_path / f"ballot-{who[7:]}.json",
            )

    control = tmp_path / "control.json"
    doc = {"plan": read(trust)["plan"], "role": "judge", "drain": False, "cancel": []}
    control.write_bytes(encode(doc))

    def step(engine, frame):
        if not engine.steps and event == "hold":
            # The next scheduler poll sees this hold before looking for more work.
            slots = [f"{local}/{side}/0" for side in ("baseline", "subject")]
            control.write_bytes(encode({**doc, "cancel": slots}))

    write = Store._write

    def update(store, target, value):
        raw = write(store, target, value)
        if target.name == "judge-000004.json":
            if event == "between":
                slots = [f"{local}/{side}/1" for side in ("baseline", "subject")]
                control.write_bytes(encode({**doc, "cancel": slots}))
            elif event == "drain":
                control.write_bytes(encode({**doc, "drain": True}))
            elif event == "removed":
                control.unlink()
        return raw

    monkeypatch.setattr(Store, "_write", update)
    machines = install(monkeypatch, step)
    if event == "removed":
        with pytest.raises(FileNotFoundError):
            collect(path, trust, key, journal, "judge", control=control)
    else:
        result = invoke(
            "evaluate",
            path,
            "--workflow-trust",
            trust,
            "--signing-key",
            key,
            "--workflow-stage",
            "judge",
            "--workflow-control",
            control,
        )
        assert not result["complete"]
        assert result["records"] == len(kept) + dispatches[0]
        assert result["scheduler"]["cancelled"] == 0
    for i in range(4, 8):
        for suffix in ("1.start", "json"):
            assert (journal / f"judge-{i:06d}.{suffix}").exists() == (i in kept)
    frozen = {f: f.read_bytes() for f in journal.glob("judge-*.json")}
    control.write_bytes(encode(doc))
    result = collect(
        path,
        trust,
        key,
        journal,
        "judge",
        control=control if event != "between" else None,
    )
    assert result["complete"] and result["records"] == 8
    assert result["attempts"]["judge"]["unresolved"] == int(event == "removed")
    assert all(f.read_bytes() == raw for f, raw in frozen.items())
    assert tuple(len(m.adds) for m in machines) == dispatches
    evidence = tmp_path / "evidence"
    assert publish(path, trust, key, journal, evidence) == verify(evidence, trust)


@pytest.mark.parametrize("drain", [True, False])
def test_local_hold_precedes_first_count(tmp_path, monkeypatch, drain):
    from tests.workflows.test_continuous_count_groups import count_log

    path, trust, key = generate(
        tmp_path, selection=["writing"], variants=1, batch_size=2
    )
    plan = read(path)
    plan["continuation_priority"] = "reserve-v1"
    for role in ("baseline", "judge"):
        use_simulated_engine(plan[role])
    # Two missing-answer trials follow two baseline openings in the same refill.
    script = tmp_path / "subject.json"
    missing = dict.fromkeys(read(script), [None])
    script.write_bytes(encode(missing))
    plan["subject"]["artifact"] = digest(missing)
    approve(path, trust, plan)
    work = tmp_path / "journal"
    machines = install(monkeypatch)
    assert preflight(path, trust)["trials"] == 4
    for role in ("baseline", "subject"):
        collect(path, trust, key, work, role)
    sizes = count_log(monkeypatch)
    control = tmp_path / "control"
    doc = {"plan": read(trust)["plan"], "role": "judge", "drain": False, "cancel": []}
    control.write_bytes(encode(doc))
    write = Store._write

    def update(store, target, value):
        raw = write(store, target, value)
        if target.name == "judge-000002.json":
            held = (
                [] if drain else [f"writing/t0-case0/v0/baseline/{i}" for i in (0, 1)]
            )
            control.write_bytes(encode({**doc, "drain": drain, "cancel": held}))
        return raw

    monkeypatch.setattr(Store, "_write", update)
    result = collect(path, trust, key, work, "judge", control=control)
    assert not result["complete"] and result["records"] == (1 if drain else 2)
    assert not machines[-1].adds and not sizes
    control.write_bytes(encode(doc))
    assert collect(path, trust, key, work, "judge", control=control)["complete"]
    assert sizes == [2] and len(machines[-1].adds) == 2
    out = tmp_path / "review"
    assert publish(path, trust, key, work, out) == verify(out, trust)

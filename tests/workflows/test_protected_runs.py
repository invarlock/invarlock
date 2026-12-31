"""An isolated, separately operated harness can retain digests for large suites."""

import pytest

from invarlock.workflows.contracts import digest


def make_rule(task="repair", faulty=True):
    return {
        "task": task,
        "language": "python",
        "entry": "part.py",
        "editable": ["part.py"],
        "entry_lines": 1,
        "starting": {"part.py": digest("old")},
        "faulty": faulty,
        "environment": digest("runtime"),
        "driver": digest("driver"),
        "references": [digest("first"), digest("second")]
        if task == "defect" and faulty
        else [],
        "count": 24336,
        "inputs": digest(list(range(24336))),
        "expected": digest([1] * 24336),
    }


def test_full_coverage_and_protected_scope():
    from invarlock.workflows import protected

    s = make_rule()
    protected.validate(s)
    answer = '{"edits":{"part.py":"fixed"}}'
    before, after = protected.requests(s, answer)
    assert before["inputs"] == after["inputs"] == s["inputs"]
    runs = [
        {**before, "status": "observed", "outputs": digest([0] * 24336)},
        {**after, "status": "observed", "outputs": s["expected"]},
    ]
    assert protected.replay(s, answer, runs) == (1, "review_required")
    for key in ("inputs", "environment", "driver", "tree", "count"):
        with pytest.raises(ValueError):
            protected.replay(s, answer, [runs[0], {**runs[1], key: None}])
    for invalid in (runs[:1], runs[::-1], runs + runs):
        with pytest.raises(ValueError):
            protected.replay(s, answer, invalid)
    stopped = {**runs[1], "status": "interrupted", "outputs": None}
    assert protected.replay(s, answer, [runs[0], stopped]) == (None, "infrastructure")
    with pytest.raises(ValueError, match="starting behavior contradicts plan"):
        protected.replay(s, answer, [{**runs[0], "outputs": s["expected"]}, stopped])
    assert protected.replay(
        s, answer, [runs[0], {**runs[1], "status": "invalid", "outputs": None}]
    ) == (0, "invalid_submission")
    assert protected.replay(
        s, answer, [runs[0], {**runs[1], "outputs": digest("broken")}]
    ) == (0, "functional_failure")
    assert protected.replay(s, '{"edits":{"test.py":"fake"}}', runs[:1]) == (
        0,
        "invalid_submission",
    )


def test_proposed_probe_must_be_checked_separately():
    from invarlock.workflows import protected

    s = make_rule("defect")
    answer = '{"finding":"fault","cause":"wrong sum","line":1,"entry":"part.py","probe":3,"expected":4}'
    jobs = protected.requests(s, answer)
    assert len(jobs) == 4 and all(
        j["count"] == 1 and j["inputs"] == digest([3]) for j in jobs[1:]
    )
    runs = [
        {**j, "status": "observed", "outputs": digest(v)}
        for j, v in zip(jobs, [[0] * 24336, [4], [4], [3]], strict=True)
    ]
    assert protected.replay(s, answer, runs) == (1, "review_required")
    runs[-1]["outputs"] = digest([4])
    assert protected.replay(s, answer, runs) == (0, "missed_defect")
    runs[1]["outputs"] = digest([5])
    assert protected.replay(s, answer, runs) == (None, "unresolved_probe")
    with pytest.raises(ValueError):
        protected.replay(s, answer, [runs[0]] * 4)


@pytest.mark.parametrize("interrupted", [False, True])
def test_scoped_checker_cannot_skip_execution_or_adjudication(tmp_path, interrupted):
    from examples.workflow_review.generate import generate
    from invarlock import workflows
    from invarlock.workflows.assessments import evaluate
    from invarlock.workflows.contracts import encode, expectations, read

    path, trust, key = generate(
        tmp_path, selection=["repair"], compact=True, variants=1
    )
    _, pin, assessor = generate(tmp_path / "grader", selection=["intake"])
    plan = read(path)
    plan.pop("checks_artifact")
    plan["runner"] = None
    v = plan["workflows"][0]["scenarios"][0]["variants"][0]
    if interrupted:
        v["initial"] = {"color": "blue"}
        v["tools"] = {"read": ["color"], "write": []}
    suite = make_rule()
    v["grade"] = rule = {
        "kind": "assessment",
        "method": digest("checker"),
        "assessor": read(pin)["signer"],
        "material": digest("project"),
        "suite": suite,
    }
    answer = '{"edits":{"part.py":"fixed"}}'
    for side in ("baseline", "subject"):
        file = tmp_path / (side + ".json")
        turns = [answer]
        if interrupted and side == "subject":
            turns.insert(0, '{"call":"get","key":"size"}')
        script = dict.fromkeys(read(file), turns)
        file.write_bytes(encode(script))
        plan[side]["artifact"] = digest(script)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    journal = tmp_path / "journal"
    for side in ("baseline", "subject"):
        workflows.collect(path, trust, key, journal, side)
    requests = workflows.assessment_requests(path, trust, journal, include_inputs=True)
    with pytest.raises(ValueError, match="protected checks"):
        evaluate(rule, answer, {"body": {"outcome": "passed"}})
    for pair in requests:
        assert pair["record"]["answer"] == answer
        before, after = workflows.project_requests(suite, answer)
        output = (
            suite["expected"]
            if pair["request"]["side"] == "baseline"
            else digest([0] * 24336)
        )
        runs = [
            dict(before, status="observed", outputs=digest([0] * 24336)),
            dict(after, status="observed", outputs=output),
        ]
        if interrupted and pair["request"]["side"] == "subject":
            runs[1].update(status="interrupted", outputs=None)
        workflows.attest(pair["request"], assessor, "checked", {"runs": runs}, tmp_path)
    workflows.collect(path, trust, key, journal, "checks")
    out = tmp_path / "evidence"
    workflows.publish(path, trust, key, journal, out)
    review = workflows.verify(out, trust)
    row = review["workflows"][0]["variants"][0]
    assert (
        row["baseline"]["status"] == "review_required"
        and row["baseline"]["score"] is None
        and row["baseline"]["mechanical"] == 1
    )
    assert row["subject"]["status"] == (
        "invalid_call" if interrupted else "functional_failure"
    )
    assert row["subject"]["score"] == 0
    assert review["policy_result"] == "regression"
    report = workflows.render_report(out, trust, explain=True)
    pair = report.pop("explanation")["variants"][row["id"]]
    assert report == review
    assert pair["baseline"]["project_repair"]["after"]["matches"] is True
    subject = pair["subject"]["project_repair"]
    assert subject["suite_size"] == 24336
    assert subject["retention"] == "vector_digest"
    assert subject["after"]["matches"] is (None if interrupted else False)
    assert subject["after"]["failed_checks"] is None
    assert subject["transitions"] is None
    assert subject["paired_checks"] is None
    if interrupted:
        assert sorted(pair["subject"]["issues"]) == ["infrastructure", "invalid_call"]


def test_repair_notes_do_not_count_as_checked_runs():
    from invarlock.workflows.software_diagnostics import project_repair

    suite = make_rule()
    rule = {"kind": "assessment", "suite": suite}
    # A manual referral can contain notes in any shape.
    notes = {"runs": [{"status": "observed", "outputs": suite["expected"]}]}
    body = {"outcome": "manual", "details": notes}
    row = project_repair(
        rule, '{"edits":{},"explanation":"Keep."}', {"observation": {"body": body}}
    )
    assert row["retention"] == "unavailable"
    assert row["submission"] == "unassessed"
    assert row["before"]["matches"] is None and row["transitions"] is None

"""Separate the alleged defect from what the frozen function tests showed."""

import json

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import software
from invarlock.workflows.contracts import cases, digest, encode, read


def test_explain_function_examples_without_regrading(tmp_path, monkeypatch):
    path, trust, key = generate(tmp_path, selection=["identification"], scenarios=5)
    plan = read(path)
    plan["limits"].update(attempts=1, unresolved="stop")
    slots = [s for s, *_ in cases(plan)]

    def claim(x, reason="private comparison"):
        return json.dumps({"fault": x is not None, "example": x, "reason": reason})

    # Tests cover 0, 4 and -1. Only zero fails in the faulty sibling.
    answers = [
        claim(None),
        claim(0, "Every value equals 99."),
        claim(4),
        claim(4),
        claim(True),
        claim(17),
        None,
        claim(0, "missing probe"),
        claim(17),
        claim(0, "other probe failed"),
    ]
    script = {s: [a] for s, a in zip(slots, answers, strict=True)}
    (tmp_path / "subject.json").write_bytes(encode(script))
    plan["subject"]["artifact"] = digest(script)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))

    original = software.observe

    def interrupted(rule, answer, *args):
        data = original(rule, answer, *args)
        if answer == answers[7]:
            for item in data["before"]:
                item.update(status="interrupted", value=None)
        if answer == answers[9]:
            data["before"][1].update(status="interrupted", value=None)
        return data

    journal, pack = tmp_path / "journal", tmp_path / "pack"
    with monkeypatch.context() as patch:
        patch.setattr(software, "observe", interrupted)
        for role in ("baseline", "subject", "checks"):
            workflows.collect(path, trust, key, journal, role)
    signed = workflows.publish(path, trust, key, journal, pack)
    assert (
        signed == workflows.verify(pack, trust) == workflows.render_report(pack, trust)
    )
    html = tmp_path / "explained.html"
    report = workflows.render_report(pack, trust, explain=True, html=html)
    findings = report.pop("explanation")
    assert report == signed
    assert b"private comparison" not in encode(findings)
    assert b"Every value equals" not in encode(findings)
    details = [findings["variants"][slot]["subject"] for slot in slots]
    rows = [item["subject"] for item in report["workflows"][0]["variants"]]
    assert rows[1]["score"] == 1
    assert all(rows[i]["score"] is None for i in (6, 7, 9))
    assert [details[i]["issues"] for i in (2, 3, 5, 8)] == [
        ["false_alarm"],
        ["unsupported_example"],
        ["unsupported_example"],
        ["false_alarm"],
    ]
    values = [side["defect"] for side in details]
    assert [v["claim"] for v in values] == [
        "clear",
        "fault",
        "fault",
        "fault",
        "invalid_submission",
        "fault",
        "missing_answer",
        "fault",
        "fault",
        "fault",
    ]
    assert [v["example"] for v in values] == [
        None,
        "differs_from_expected",
        "matches_expected",
        "matches_expected",
        None,
        "untested",
        None,
        "unobserved",
        "untested",
        "differs_from_expected",
    ]
    for i, v in enumerate(values):
        assert v["declared_faulty"] == bool(i % 2)
        assert v["observed_inputs"] + v["missing_inputs"] == v["planned_inputs"] == 3
        assert v["reason_content_scored_by_checker"] is False
    assert (
        values[7]["observed_inputs"] == 0 and values[7]["observed_mismatches"] is None
    )
    assert values[9]["observed_inputs"] == 2 and values[9]["observed_mismatches"] == 1
    rendered = html.read_text()
    assert "example untested" in rendered
    assert "example unobserved" in rendered
    assert "reason content" in rendered

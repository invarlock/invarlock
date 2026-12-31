"""Successful work and generation equivalence are separate measurements."""

from examples.workflow_review import qualify
from examples.workflow_review.generate import generate
from invarlock.workflows import collect, publish
from invarlock.workflows.providers import Scripted


def test_identical_tool_limits_have_no_successes(tmp_path, monkeypatch):
    call = Scripted.call

    def read_again(self, sessions, op):
        if op != "generate" or sessions[0].model["model"] != "subject":
            return call(self, sessions, op)
        replies = call(self, sessions, "count")
        for reply in replies:
            reply.update(
                text='{"call":"get","key":"requested"}',
                output_tokens=1,
                elapsed_ms=1,
                finish="stop",
            )
        return replies

    monkeypatch.setattr(Scripted, "call", read_again)

    def run(width):
        root = tmp_path / str(width)
        plan, trust, key = generate(root, selection=["actions"], batch_size=width)
        for role in ("baseline", "subject"):
            collect(plan, trust, key, root / "journal", role)
        publish(plan, trust, key, root / "journal", root / "evidence")
        return root / "evidence", trust

    result = qualify.compare(*run(1), *run(2))
    assert result["comparable"] and not result["changed"]
    for stage in result["stages"]:
        subject = stage["subject"]
        assert subject["missing_finals"] == subject["graded"] == 2
        assert subject["final_answers"] == subject["incomplete"] == 0
        assert subject["successful"] == subject["infrastructure_failures"] == 0
    counts = result["outcomes"]["subject"]["actions"]
    expected = {
        "planned": 2,
        "final": 0,
        "nonblank": 0,
        "graded": 2,
        "successful": 0,
    }
    assert counts["first"] == counts["second"] == expected
    assert counts["shared_successful"] == 0
    assert result["outcomes"]["baseline"]["actions"]["shared_successful"] == 2


def test_stages_distinguish_length_failure_from_missing_grade(tmp_path, monkeypatch):
    call = Scripted.call

    def limited(self, sessions, op):
        replies = call(self, sessions, op)
        if op == "generate":
            for session, reply in zip(sessions, replies, strict=True):
                role = session.model["model"]
                slot = session.identifier
                if role == "subject" and slot == "analysis/t0-case0/v0":
                    limit = session.model["output"]
                    reply.update(
                        text="x " * limit, output_tokens=limit, finish="length"
                    )
                if role == "judge" and "/subject/" in slot:
                    reply.update(text="", output_tokens=0, finish="infrastructure")
        return replies

    monkeypatch.setattr(Scripted, "call", limited)
    plan, trust, key = generate(
        tmp_path, selection=["intake", "analysis", "writing"], missing=True
    )
    for role in ("baseline", "subject", "checks", "judge"):
        collect(plan, trust, key, tmp_path / "journal", role)
    publish(plan, trust, key, tmp_path / "journal", tmp_path / "evidence")
    stages = qualify.summarize(tmp_path / "evidence", trust)["stages"]
    baseline, subject = stages["baseline"], stages["subject"]
    assert baseline["final_answers"] == baseline["graded"] == 6
    assert baseline["successful"] == 6
    assert baseline["missing_finals"] == baseline["infrastructure_failures"] == 0
    # One intake interruption and one graded length stop leave no final answer.
    # Four failed judge trials leave two returned answers ungraded.
    assert subject["sessions"] == 6
    assert subject["final_answers"] == 4
    assert subject["missing_finals"] == 2
    assert subject["graded"] == subject["incomplete"] == 3
    assert subject["successful"] == 2
    assert subject["infrastructure_failures"] == 1


def test_shared_lower_endpoint_matches_case_ids():
    def panel(ids, successful=1):
        rows = [
            {"id": k, "subject": {"score": i}, "baseline": {"score": i}}
            for i, k in enumerate(ids)
        ]
        counts = {"planned": 2, "completed": 2, "graded": 2, "successful": successful}
        group = {
            "id": "errors",
            "direction": "lower",
            "variants": rows,
            "counts": {"subject": counts, "baseline": counts},
        }
        records = {"a": {"answer": "   "}, "b": {"answer": "yes"}}
        return {"workflows": [group]}, None, {"subject": records, "baseline": records}

    a = panel("ab")
    disjoint = qualify._outcomes(a, panel("ba"))["subject"]["errors"]
    assert disjoint["first"]["nonblank"] == 1 and disjoint["shared_successful"] == 0
    assert qualify._outcomes(a, a)["subject"]["errors"]["shared_successful"] == 1
    # The displayed endpoint may hide a rounded non-endpoint score.
    ambiguous = qualify._outcomes(a, panel("ab", 0))["subject"]["errors"]
    assert ambiguous["second"]["successful"] == 0
    assert ambiguous["shared_successful"] is None

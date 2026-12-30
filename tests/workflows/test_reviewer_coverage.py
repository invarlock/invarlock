"""Detached panel summaries. The rows are synthetic and carry no ratings of real text."""

from invarlock.workflows.contracts import SIDES, encode
from invarlock.workflows.diagnostics import _ratings_summary, _reviewer_coverage
from invarlock.workflows.report import workflow_lines


def _panel(controls, *, size=2, reserve=True):
    rating = {
        "repetitions": size,
        "reviewers": [f"hidden-{n}" for n in range(size)],
        "adjudicator": "hidden-reserve" if reserve else None,
    }
    variants = {}
    for i, marks in enumerate(controls):
        if marks is None:
            votes = [{"stop": "missing_answer", "answer": None}] * (size + int(reserve))
        else:
            votes = [{"answer": encode({"rating": v}).decode()} for v in marks]
        assert len(votes) == size + int(reserve)
        variants[str(i)] = {
            side: {"ratings": _ratings_summary(rating, votes)} for side in SIDES
        }
    workflow = {"rating": rating, "variants": [{"id": i} for i in variants]}
    coverage = _reviewer_coverage(workflow, variants)
    usage = {
        "included": 0,
        "matched": 0,
        "missing": len(controls),
        "status": "empty",
        "endpoint": 1,
    }
    explanation = {"paired_usage": {"w": usage}, "reviewer_coverage": {"w": coverage}}
    lines = workflow_lines(explanation, "w")
    assert "hidden-" not in str([lines, coverage])
    return coverage["subject"], lines[-1]


def test_unused_adjudication_and_missing_answers():
    panel, line = _panel([(1, 1, 0), None, (1, 1, None)])
    assert panel["primary_numeric"] == panel["primary_ballots"] == 4
    assert panel["missing_answers"] == panel["adjudicator_unused_numeric"] == 1
    assert panel["answered_variants"] == panel["adjudicator_unused"] == 2
    assert (
        panel["adjudicator_consulted"]
        == panel["numeric_conflicts"]
        == panel["primary_abstentions"]
        == 0
    )
    assert "Unused adjudicator ballots 2" in line
    missing, line = _panel([None])
    assert not missing["primary_ballots"] and "No ballots assigned" in line


def test_same_numeric_counts_different_primary_support():
    one, line = _panel([(None, 0, 1), (None, 0, 1)])
    two, other = _panel([(1, 0, 1), (None, None, 1)])
    for p in (one, two):
        assert p["adjudicator_consulted_numeric"] == p["adjudicator_consulted"] == 2
        assert p["primary_numeric"] == p["primary_abstentions"] == 2
    assert one["numeric_conflicts"] == one["adjudicator_only_numeric"] == 0
    assert two["numeric_conflicts"] == two["adjudicator_only_numeric"] == 1
    assert "1 without any numeric primary" in other and line != other


def test_no_adjudicator_and_incomplete_conflict():
    single, line = _panel([(1,), (None,)], size=1, reserve=False)
    assert not single["adjudicator_scheduled"] and "No adjudicator scheduled" in line
    assert single["primary_abstentions"] == 1 and single["numeric_conflicts"] == 0
    three, _ = _panel([(0, 1, None, None)], size=3)
    assert three["primary_abstentions"] == three["numeric_conflicts"] == 1
    assert (
        three["adjudicator_consulted"] == 1
        and not three["adjudicator_consulted_numeric"]
    )

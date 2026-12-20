"""Judge diagnostics describe the retained ratings without attributing cause."""

from __future__ import annotations

import json

import pytest

from invarlock.report_insights import judge_review
from invarlock.report_outputs import OutputDiff

A, B = "a" * 64, "b" * 64


def _review(ratings, bindings, *, direction="higher", outputs=None, shared=False):
    units = [{"case_id": k, "unit_id": "shared" if shared else k} for k in ratings]
    plan = {"sampling": {"case_units": units}}
    if bindings is not None:
        plan["answer_bindings"] = [
            {
                "case_id": key,
                "baseline_answer_sha256": A,
                "subject_answer_sha256": answer,
                "baseline_request_sha256": B,
                "subject_request_sha256": request,
            }
            for key, (answer, request) in bindings.items()
        ]
    trials = [
        {
            "case_id": key,
            "side": side,
            "status": "complete",
            "parse": {"value": str(value)},
        }
        for key, pair in ratings.items()
        for side, values in zip(("baseline", "subject"), pair, strict=True)
        for value in values
    ]
    analysis = {"decision": "pass", "counts": {"repetitions": 2}}
    return judge_review(
        plan,
        {"direction": direction},
        analysis,
        trials,
        {key: {} for key in ratings},
        outputs=outputs,
    )[0]


@pytest.mark.parametrize("direction", ["higher", "lower"])
def test_rating_changes_use_binding_identity_and_complete_mean_direction(direction):
    lower = ([1, 1], [0, 1])
    higher = ([1, 0], [1, 1])
    ratings = {
        "z": lower,
        "a": lower,
        "b": lower,
        "c": lower,
        "d": higher,
        "e": higher,
        "tie": ([1, 0], [0, 1]),
        "gap": ([0], [1, 1]),
    }
    bindings = {
        "z": (A, B),
        "a": (B, A),
        "b": (A, A),
        "c": (A, None),
        "d": (A, B),
        "e": (B, A),
        "tie": (A, B),
        "gap": (A, B),
    }
    result = _review(ratings, bindings, direction=direction)
    rows = {r.key: r for r in result.population}
    assert "1 of 4 cases rated lower" in result.rating_summary
    assert "1 of 2 cases rated higher" in result.rating_summary
    assert "same answer" in result.rating_summary.lower()
    assert "normalized judge request" in result.rating_summary
    assert "Same answer" in rows["z"].detail and "ratings" in rows["z"].detail
    assert "Changed answer" in rows["a"].detail
    assert "different judge request" in rows["b"].detail
    assert "unconfirmed" in rows["c"].detail.lower()
    assert rows["tie"].outcome == "Unchanged" and not rows["tie"].detail
    assert (
        rows["gap"].outcome == "Missing" and "incomplete" in rows["gap"].detail.lower()
    )
    assert rows["z"].outcome == ("Regressed" if direction == "higher" else "Improved")
    assert rows["z"].delta == -0.5
    assert set(result.variable) == set(ratings) - {"gap"}
    assert all(r.outcome == "Regressed" for r, _ in result.shortlist)
    matched = "z" if direction == "higher" else "d"
    assert any(r.key == matched and "Same answer" in why for r, why in result.shortlist)
    assert result.action_key == matched and "ratings" in result.action
    first_group = result.rating_groups[0]
    assert {result.population[i].key for i in first_group.members} == {matched}
    assert "cause" in " ".join(result.notes)
    assert A not in str(result) and B not in str(result)
    assert result == _review(
        dict(reversed(ratings.items())), bindings, direction=direction
    )
    groups = {
        note.label: {result.population[i].key for i in note.members}
        for note in result.linked_notes
    }
    assert groups["Lower mean rating · Same answer and judge request"] == {"z"}
    assert groups["Higher mean rating · Same answer and judge request"] == {"d"}
    assert groups["Lower mean rating · Changed answer"] == {"a"}
    assert all(note.text in result.notes for note in result.linked_notes)


@pytest.mark.parametrize(
    "bindings", [None, {}, {"x": (None, None)}, {"x": ("bad", B)}, {"x": (B, None)}]
)
def test_limited_plans_and_display_aliases_cannot_establish_answer_identity(bindings):
    result = _review(
        {"x": ([1, 1], [0, 0])},
        bindings,
        outputs={"x": OutputDiff("Answer 1", "Answer 1", ())},
    )
    assert "unconfirmed" in result.cases[0].detail.lower()
    assert "same answer" not in result.rating_summary.lower()
    assert "Changed answer" not in str(result.shortlist)
    assert "unconfirmed" in result.shortlist[0][1].lower()


def test_links_preserve_full_population_positions_and_exclude_missing_ratings():
    ratings = {f"gap-{i:02}": ([], []) for i in range(21)}
    ratings["gain"] = ([0, 0], [1, 1])
    result = _review(ratings, dict.fromkeys(ratings, (A, B)), shared=True)
    assert len(result.cases) == 21 and len(result.population) == 22
    assert "1 of 1 case rated higher on average." in result.rating_summary
    assert not result.shortlist
    assert result.population[21].key == "gain"
    assert any(n.members == (21,) for n in result.linked_notes)
    assert any(len(n.members) == 22 for n in result.linked_notes)


def test_shortlist_covers_distinct_inputs_before_filling_by_id():
    ratings = {str(i): ([1, 1], [0, 0]) for i in range(9)}
    bindings = dict.fromkeys(ratings, (A, B))
    bindings.update({"6": (B, A), "7": (A, A), "8": (None, None)})
    changed = OutputDiff("Answer 1", "Answer 2", ())
    result = _review(ratings, bindings, outputs={"6": changed})
    assert len(result.shortlist) == 5
    assert {"6", "7", "8"} <= {c.key for c, _ in result.shortlist}
    assert [c.output for c, _ in result.shortlist if c.output] == [changed]
    assert all("Lower mean rating" in why for _, why in result.shortlist)


def test_replayed_judge_report_uses_verified_bindings_without_changing_analysis(
    tmp_path,
):
    from invarlock.judge_measurements.reporting import _snapshot, _view
    from tests.judge_measurements.support import _publish

    path = _publish(tmp_path, baseline=1, subject=0)[0].path
    publication, artifacts = _snapshot(path)
    original = json.dumps(artifacts, sort_keys=True)
    analysis = publication.analysis_result.to_dict()
    view, facts = _view(publication, artifacts)
    review = view.metrics[0].cases
    assert "16 of 16 cases rated lower" in review.rating_summary
    assert len(review.shortlist) == 5
    assert all(
        "Same answer" in why and case.output is None for case, why in review.shortlist
    )
    assert facts["analysis"] == analysis
    assert view.decision == analysis["decision"]
    assert json.dumps(artifacts, sort_keys=True) == original

    from typer.testing import CliRunner

    from invarlock.cli.app import app
    from invarlock.evidence_reporting import render_evidence

    data = tmp_path / "insights.json"
    page = tmp_path / "judge.html"
    report = render_evidence(path, insights_path=data, html_path=page)
    metric = report.insights["metrics"][0]
    assert json.loads(data.read_bytes())["metrics"] == [metric]
    assert (
        len(
            metric["rating_changes"][
                "Lower mean rating · Same answer and judge request"
            ]
        )
        == 16
    )
    assert "Inspect lower ratings" in page.read_text()
    assert review.rating_summary in page.read_text()
    result = CliRunner().invoke(app, ["report", str(path)])
    assert result.exit_code == 0
    assert " ".join(result.output.split()).count("16 of 16 cases rated lower") == 1


def test_brief_retains_each_single_direction_category_once():
    from invarlock.cli.report_summary import _brief_insights
    from invarlock.report_explorer import opening_findings
    from invarlock.report_presentation import MetricView, ReportView

    review = _review(
        dict.fromkeys("xyz", ([1, 1], [0, 0])),
        {
            "x": (A, B),
            "y": (A, A),
            "z": (B, B),
        },
    )
    metric = MetricView("Judge", "overall", "pass", "", "", "", "", "", cases=review)
    view = ReportView("Test", "Judge", "pass", "", (metric,), ())
    title, lead = opening_findings(view)[0]
    text = "\n".join([title, lead, *_brief_insights(view, (lead,))])
    assert text.count("1 of 3 cases rated lower") == 3
    assert text.count("Changed answer") == 1
    assert text.count("different judge request") == 1

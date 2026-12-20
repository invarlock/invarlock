"""Diagnostic observations belong to the presentation, never to the decision."""

import json
from pathlib import Path
from xml.etree.ElementTree import fromstring

from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.evaluation_records.templates import example_project
from invarlock.record_reporting import _view
from invarlock.report_presentation import render_html, render_markdown
from tests._evaluation_support import build_pack, pack_json, write_snapshot


def changed_pack():
    a, b, p = example_project("judge")
    p["slices"] = []
    for side in (a, b):
        for i, row in enumerate(side["records"]):
            row["metadata"] = {
                "source_cluster_id": f"private-dialogue-{i // 4}",
                "category": "short" if i < 4 else "long",
            }
            if i < 10:
                row["metadata"]["conversation_id"] = f"private-conversation-{i}"
            row["metadata"]["document_id"] = f"private-document-{i // 8}"
            row["output"] = "private original"
            if i == 39:
                row["output"] = [2**53 + 1, 1.0] if side is a else [2**53, 1]
            if side is b:
                row["scores"]["latency_ms"] = 121 if i < 39 else 20
                if i < 6:
                    row["scores"]["quality"] = 0.5
                    row["output"] = "private fallback"
    return build_pack(a, b, p)


def test_diagnostics_reach_plain_cli_html_and_markdown(tmp_path: Path):
    pack = changed_pack()
    root = tmp_path / "evidence"
    write_snapshot(root, pack)
    html, md, xml = (tmp_path / f"report.{ext}" for ext in ("html", "md", "xml"))
    data = tmp_path / "insights.json"
    args = ["report", str(root)]
    runner = CliRunner()
    plain = runner.invoke(app, args)
    generated = runner.invoke(
        app,
        [
            *args,
            "--html",
            str(html),
            "--markdown",
            str(md),
            "--junit",
            str(xml),
            "--insights",
            str(data),
        ],
    )
    assert plain.exit_code == generated.exit_code == 0, plain.output
    assert int(fromstring(xml.read_bytes()).get("failures")) == 0
    resources = json.loads(data.read_bytes())["resources"]
    assert {r["name"]: r["unit"] for r in resources} == {
        "Latency": "ms",
        "P95 latency": "ms",
    }
    for content in (plain.output, html.read_text(), md.read_text()):
        text = " ".join(content.split())
        for expected in (
            "6 of 6",
            "same answer",
            "10 distinct",
            "Incomplete conversation_id",
            "5 distinct source IDs",
            "39 slower",
            "median",
            "Regression test shortlist",
            "case-0",
            "category=short",
        ):
            assert expected in text, expected
        assert "private" not in text
    assert "Paired changes" in html.read_text()


def test_partial_source_metadata_cannot_hide_repeats_or_other_fields():
    from invarlock.report_insights import review_cases, scored_case

    rows = [scored_case(str(i), 1, 1, True) for i in range(4)]
    metadata = {
        r.key: {"dialogue_id": r.key, "document_id": f"private-{i // 2}"}
        for i, r in enumerate(rows)
    }
    metadata["0"]["source_cluster_id"] = "private-cluster"
    metadata["1"]["source_cluster_id"] = "private-cluster"
    metadata["2"]["source_cluster_id"] = "  "
    plain = review_cases(rows, limit=1)
    review = review_cases(rows, metadata=metadata, limit=1)
    assert review.cases == plain.cases
    assert review.summary == plain.summary
    assert review.shortlist == plain.shortlist == ()
    notes = " ".join(review.notes)
    assert "Incomplete source_cluster_id coverage (2 of 4 cases)" in notes
    assert "one source ID" in notes
    assert "2 distinct source IDs" in notes and "document_id" in notes
    assert "dialogue_id" not in notes
    assert "private" not in notes
    assert review_cases(rows[::-1], metadata=metadata, limit=1).notes == review.notes


def test_repeated_answer_lead_uses_a_case_with_that_answer():
    from invarlock.report_explorer import first_check, opening_findings

    a, b, policy = example_project("judge")
    policy["slices"] = []
    # The most frequent transition ends at a less common answer.
    for i, (left, right) in enumerate(zip(a["records"], b["records"], strict=True)):
        left["metadata"] = right["metadata"] = {}
        if i < 5:
            left["output"] = "private common" if i < 2 else f"private {i}"
            right["output"] = "private pair" if i < 2 else "private fallback"
            right["scores"]["quality"] = 0.5
    pack = build_pack(a, b, policy)
    report = pack_json(pack, "report")
    view = _view(report, pack)
    review = next(m.cases for m in view.metrics if m.name == "quality")
    rows = {case.key: case for case in review.cases}
    target = rows["case-2"].output.after
    pair = rows["case-0"].output
    assert target != pair.after
    assert "3 of 5 regressions" in opening_findings(view)[0][1]
    assert opening_findings(view)[0][1].endswith(f" · {target}.")
    assert f"{pair.before} → {pair.after} in 2 regressions" in review.transitions[1]
    assert first_check(view) == review.action
    assert "case-2" in review.action
    assert review.action_key == "case-2"
    assert review.shortlist[0][0] == rows["case-2"]
    assert rows["case-0"] in [case for case, _ in review.shortlist]
    for text in (render_html(view), render_markdown(view)):
        assert review.action in text
        assert "private fallback" not in text
    assert pack_json(pack, "report") == report


def test_repeated_answer_examples_prefer_one_case_covering_both_findings():
    from invarlock.report_insights import Case, review_cases, scored_case
    from invarlock.report_outputs import compare_outputs

    outputs = compare_outputs(
        {"a": ("first", "x"), "b": ("same", "x"), "c": ("same", "x")}
    )
    rows = [scored_case(k, 1, 0, True) for k in outputs]
    review = review_cases(rows, outputs=outputs)
    assert len(review.transitions) == 2
    assert " in b " in review.action
    assert review.shortlist[0][0].key == "b"

    # With no scores the next check still follows the leading answer.
    raw = {
        "a": ("first", "x"),
        "b": ("next", "x"),
        "c": ("last", "x"),
        "d": ("left", "y"),
        "e": ("left", "y"),
    }
    changed = [Case(k, "Changed", "—", "—") for k in raw]
    unscored = review_cases(changed[::-1], outputs=compare_outputs(raw))
    assert " in a " in unscored.action
    assert unscored.action_key == "a"
    assert not unscored.shortlist
    assert unscored == review_cases(changed, outputs=compare_outputs(raw))


def test_secondary_transition_respects_the_five_case_limit():
    from invarlock.report_insights import review_cases, scored_case
    from invarlock.report_outputs import compare_outputs

    rows = []
    metadata = {}
    for i in range(30):
        key = f"k{i:02}"
        after = 0.0 if i == 5 else 0.5 if i < 12 else 1.0
        rows.append(scored_case(key, 1, after, True))
        metadata[key] = {"group": str(i // 2) if 6 <= i < 12 else "other"}
    outputs = compare_outputs(
        {f"k{i:02}": ("same", "x") if i < 2 else (str(i), "y") for i in range(5)}
    )
    review = review_cases(rows, metadata=metadata, outputs=outputs, limit=1)
    # The lead, largest decline and three distinct groups occupy all five slots.
    assert [c.key for c, _ in review.shortlist] == ["k02", "k05", "k06", "k08", "k10"]
    assert len(review.transitions) == 2
    assert "k02" in review.action


def test_structured_diff_exposes_changes_without_disclosing_keys_or_values():
    a, b, p = example_project("extraction")
    for row in b["records"][:3]:
        row["output"] = {"amount": ["private value"], "private key": True}
    snap = build_pack(a, b, p)
    view = _view(pack_json(snap, "report"), snap)
    for text in (render_html(view), render_markdown(view)):
        assert "Field " in text and "array" in text and "removed" in text
        assert "array · 1 item" in text and "1 items" not in text
        assert "private" not in text
        assert "Regression test shortlist" in text
        assert "3 regressed" in text and "Built-in json_fields agreement" in text


def test_group_rate_and_impact_and_full_sample_shortlist_outside_index():
    from invarlock.report_insights import review_cases, scored_case

    rows = []
    metadata = {}
    for i in range(100):
        # The high-rate group is late in ID order and smaller than the broad groups.
        group = "rare" if i >= 96 else "broad" if i < 60 else "control"
        score = 0.2 if i >= 96 else 0.4 if i < 20 else 1.0
        key = f"k{i:02}"
        rows.append(scored_case(key, 1, score, True))
        metadata[key] = {"category": group, "source_cluster_id": str(i // 2)}
    review = review_cases(rows, metadata=metadata, limit=3)
    assert "Largest net loss · category=broad" in review.findings[0]
    assert "category=rare" in review.findings[1]
    assert "100.00% vs 24.00%" in review.findings[1]
    assert review == review_cases(rows[::-1], metadata=metadata, limit=3)
    ids = [r.key for r, _ in review.shortlist]
    assert "k96" in ids and len(ids) == len(set(ids)) == 5
    assert all(c.outcome == "Regressed" for c, _ in review.shortlist)
    assert "50 distinct source IDs" in str(review.notes)
    assert len(review.cases) == 3
    assert all(c.key not in ids or c.key.startswith("k0") for c in review.cases)


def test_output_aliases_follow_values_and_typed_nested_differences():
    from invarlock.report_outputs import compare_outputs

    raw = {
        "a": ("x z", "x! z"),
        "b": ("abcdef", "x! z"),
        "c": ({"k": [False, "ok", None]}, {"k": [0, "ok", "new", []]}),
        "d": ([1, 2, 3, 4, 5, 6], []),
        "e": ({"b": None, "a": 0}, {"a": 0, "b": None}),
        "f": (
            {"k": {"k": {"k": {"k": {"k": 1}}}}},
            {"k": {"k": {"k": {"k": {"k": 2}}}}},
        ),
        "g": ({"a": 0, "b": 0, "c": 0, "d": 0, "e": 0}, {}),
    }
    changed = compare_outputs(raw)
    assert changed == compare_outputs(dict(reversed(list(raw.items()))))
    assert changed["a"].edits == (("Changed span", "No text", "Character 2"),)
    assert changed["a"].after == changed["b"].after
    assert changed["c"].edits[0][1:] == ("boolean", "number")
    assert "Item 4 added" in changed["c"].edits[-1][0]
    assert "null" in changed["c"].edits[1]
    assert "e" not in changed
    assert changed["f"].edits[0][1] == "object · 1 field"
    assert (
        compare_outputs({"id": (None, "x")})["id"].edits[0][2] == "text · 1 character"
    )
    for key in ("d", "g"):
        assert (
            changed[key].edits[-1][0] == "More changes" and len(changed[key].edits) == 5
        )


def test_percentages_reject_invalid_rates_before_choosing_precision():
    import pytest

    from invarlock.report_distributions import percentages

    for rate in (float("nan"), float("inf"), -0.01, 1.01):
        with pytest.raises(ValueError, match="between 0 and 1"):
            percentages(0.5, rate)


def test_rare_paired_changes_remain_visible_in_text_and_chart():
    from invarlock.report_distributions import Distribution
    from invarlock.report_explorer import _plot

    data = Distribution((("lower", 1), ("unchanged", 2000), ("higher", 0)), "")
    chart = _plot("Score", data)
    for label in ("1 lower (0.05%)", "2,000 unchanged (99.95%)", "0 higher (0.00%)"):
        assert label in data.directions
        assert label in chart
    tied = Distribution((("lower", 1), ("unchanged", 0), ("higher", 1)), "")
    assert tied.directions == "1 lower (50.0%) · 0 unchanged (0.0%) · 1 higher (50.0%)"


def test_repeated_answer_share_reserves_endpoints_for_exact_counts():
    from invarlock.report_outputs import OutputDiff, repeated_changes

    ids = [str(i) for i in range(4001)]
    change = OutputDiff("A", "B", ())
    for count, share in ((2, "0.05%"), (4000, "99.98%"), (4001, "100.0%")):
        outputs = dict.fromkeys(ids[:count], change)
        findings, examples = repeated_changes(ids, outputs, scored=True)
        assert f"{count:,} of 4,001 regressions ({share})" in findings[0]
        assert examples[0] == "0"


def test_above_average_group_does_not_display_as_a_tie():
    from invarlock.report_insights import review_cases, scored_case

    rows = [scored_case(str(i), 1, int(i >= 2), True) for i in range(2001)]
    metadata = {r.key: {"category": "large"} for r in rows}
    metadata[rows[-1].key] = {"category": "other"}
    review = review_cases(rows, metadata=metadata, limit=1)
    assert review.overall_rate == 2 / 2001
    assert review.concentrations[0].n == 2000
    assert "0.10000% vs 0.09995% overall" in review.findings[0]
    assert "95% reference range 0.03%–0.36%" in review.findings[0]


def test_all_losses_keep_an_exact_upper_reference_bound():
    from invarlock.report_analysis import rate_range
    from invarlock.report_data import insights
    from invarlock.report_insights import review_cases, scored_case
    from invarlock.report_presentation import MetricView, ReportView

    rows = [scored_case(str(i), 1, int(i >= 29), True) for i in range(60)]
    metadata = {
        r.key: {"category": "all" if i < 29 else "none"} for i, r in enumerate(rows)
    }
    review = review_cases(rows, metadata=metadata, limit=1)
    assert "95% reference range 88.3%–100.0%" in review.findings[0]
    metric = MetricView(
        "Quality", "all", "pass", "1", "0.52", "-0.48", "60", "", cases=review
    )
    view = ReportView("Title", "Family", "pass", "", (metric,), ())
    (group,) = insights(view)["metrics"][0]["groups"]
    assert group["wilson_95"][1] == 1.0
    assert rate_range(0, 29)[0] == 0.0


def test_source_sensitivity_distinguishes_rates_but_preserves_true_ties():
    from invarlock.report_analysis import source_findings
    from invarlock.report_insights import scored_case

    rows = [scored_case(str(i), 1, int(i >= 2), True) for i in range(2001)]
    metadata = {r.key: {"document_id": r.key} for r in rows}
    metadata[rows[-1].key] = metadata[rows[-2].key]
    (note,) = source_findings(rows, metadata)
    assert "0.09995% by case, 0.10000% with equal weight" in note.text

    rows = [scored_case(str(i), 1, int(i % 5 != 0), True) for i in range(15)]
    metadata = {r.key: {"document_id": str(i // 5)} for i, r in enumerate(rows)}
    (note,) = source_findings(rows, metadata)
    assert "20.00% by case, 20.00% with equal weight" in note.text


def test_failure_concentration_reserves_endpoints_for_exact_counts():
    from invarlock.report_analysis import Case, concentration
    from invarlock.report_outputs import OutputDiff

    change = OutputDiff("A", "B", ())
    for count, share in ((2, "0.05%"), (4000, "99.98%"), (4001, "100.0%")):
        rows = [
            Case(str(i), "Lost", "", "", output=change if i < count else None)
            for i in range(4001)
        ]
        (note,) = concentration(tuple(rows))
        assert f"{count:,} of 4,001 regressions ({share})" in note.text
        assert note.members == tuple(range(count))


def test_display_precision_preserves_float_ties_and_separates_neighbors():
    import math

    from invarlock.report_distributions import display_precision

    assert display_precision(0.25, 0.5, 1, digits=4) == 4
    assert display_precision(1, math.nextafter(1.0, 2.0)) == 17
    assert display_precision(2**53, 2**53 + 1) == 5
    assert display_precision(float("nan"), float("nan"), 0.5) == 5


def test_latency_quantiles_share_enough_digits_to_distinguish_every_rank():
    from invarlock.report_distributions import distribution

    changes = {str(i): 1.000001 + i * 1e-6 for i in range(21)}
    summary = distribution(changes, "ms", latency=True).summary
    assert "median +1.000011 ms" in summary
    assert "middle 50% from +1.000006 ms to +1.000016 ms" in summary
    assert "5th to 95th percentile of changes +1.000002 ms to +1.00002 ms" in summary


def test_distributions_are_paired_and_robust_to_zero_spread():
    from dataclasses import replace

    from invarlock.report_distributions import distribution
    from invarlock.report_explorer import _timing
    from invarlock.report_resources import measured_resources

    def run(delays):
        return {
            "records": [
                {"id": str(i), "context": {"latency_ms": d}}
                for i, d in enumerate(delays)
            ]
        }

    base = run([100] * 10)
    other = run([1, 100, 101, 102, 103, 104, 105, 106, 107, 108])
    other["records"].reverse()
    mean, p95 = measured_resources(base, other)
    assert p95.paired is None
    assert "8 slower (80.0%)" in mean.paired.directions
    assert "median +3.5 ms" in mean.paired.summary
    assert "1 outlier · 0 (-99 ms)" in mean.paired.summary
    pack = changed_pack()
    view = _view(pack_json(pack, "report"), pack)
    for a, b in [(base, other), (other, base)]:
        assert "opposite directions" in _timing(
            replace(view, resources=measured_resources(a, b))
        )
    assert not distribution({}, "s")
    assert not distribution({"x": float("inf")}, "s")
    tied = distribution({str(i): float(i == 0) for i in range(20)}, "tokens")
    assert not tied.extremes and "outlier" not in tied.summary
    assert "median 0" in distribution({"x": -1e308, "y": 1e308}, "s").summary


def test_missing_scores_and_shared_sources_are_never_inferred_as_losses():
    from invarlock.report_insights import review_cases, scored_case
    from invarlock.report_outputs import compare_outputs
    from invarlock.report_resources import measured_resources

    rows = [scored_case(str(i), 1, None if i < 2 else i, False) for i in range(6)]
    metadata = {r.key: {} for r in rows}
    metadata["2"] = {"conversation_id": "private-source"}
    outputs = compare_outputs({r.key: (r.key, "same") for r in rows})
    base = {"records": [{"id": "mismatch", "context": {"latency_ms": 20}}]}
    review = review_cases(
        rows,
        metadata=metadata,
        outputs=outputs,
        resources=measured_resources(base, base),
    )
    assert "4 of 4" in review.transitions[0]
    assert len(review.transitions) == 1
    assert "Incomplete conversation_id" in str(review.notes)
    assert "Latency across" not in str(review.notes)
    assert len(review.shortlist) == 4 and all(
        c.outcome == "Regressed" for c, _ in review.shortlist
    )
    assert all(c.output is None for c in review.cases if c.outcome == "Missing")
    assert not review_cases(rows[:2], outputs=outputs).shortlist
    assert "private-source" not in str(review)
    assert review_cases([]).shortlist == ()

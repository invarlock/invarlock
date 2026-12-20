"""Reviewers can follow findings without disclosing source IDs or original values."""

import re

from invarlock.report_analysis import Case
from invarlock.report_data import insights
from invarlock.report_explorer import html as explore
from invarlock.report_insights import review_cases, scored_case
from invarlock.report_outputs import OutputDiff
from invarlock.report_presentation import MetricView, ReportView, comparison_label
from invarlock.report_resources import measured_resources
from tests.reporting._support_review import index


def view(cases=None, resources=(), **kw):
    metric = MetricView(
        "quality", "overall", "pass", "1", "1", "0", "8", "", cases=cases
    )
    return ReportView(
        "Review", "Captured", "pass", "", (metric,), (), resources=resources, **kw
    )


def test_show_actual_changes_and_skip_ambiguous_context():
    report = view(
        context=(
            ("Baseline observation window", "old"),
            ("Subject observation window", "new"),
            ("Baseline deployment", "reference"),
            ("Candidate deployment", "trial"),
            ("Baseline prompt", "a"),
            ("Baseline prompt", "b"),
            ("Candidate prompt", "z"),
        )
    )
    label = comparison_label(report)
    assert "reference → trial" in label and "deployment" in label.lower()
    assert "prompt" not in label and "window" not in label
    assert not comparison_label(
        view(context=(("Baseline temperature", "0"), ("Candidate temperature", "0")))
    )


def test_link_population_notes_to_exact_members_beyond_the_preview():
    rows = [scored_case(str(i), 1, 0 if i in (1, 2, 6) else 1, True) for i in range(8)]
    sources = {
        str(i): {"source_cluster_id": "private-source-" + str(i // 2)} for i in range(8)
    }
    outputs = {str(i): OutputDiff("A" if i != 6 else "C", "B", ()) for i in (1, 2, 6)}
    result = explore(
        view(review_cases(rows, limit=1, metadata=sources, outputs=outputs))
    )
    assert "private-source" not in result
    data, groups, _ = index(result)
    assert len(data) == 8
    for note, expected in (
        ("Failure concentration", {"1", "2"}),
        ("Source sensitivity", {"0", "1", "2", "3", "6", "7"}),
    ):
        part = result.split(note, 1)[1].split("</p>", 1)[0]
        group = int(re.search(r"cases-1\?g=(\d+)", part).group(1))
        assert {data[j][0] for j in groups[group - 1][1]} == expected


def test_measurement_gaps_preserve_which_side_and_case_without_value():
    def row(k, value):
        return {
            "id": k,
            "scores": {},
            "context": {} if value is None else {"latency_ms": value},
        }

    a = {"records": [row("x", 12), row("y", None), row("z", 10)]}
    b = {"records": [row("x", 10), row("y", 3), row("z", "private-unusable")]}
    resources = measured_resources(a, b, explain_gaps=True)
    cases = review_cases(
        [Case(i, "Unchanged", "1", "1") for i in "xyz"], resources=resources
    )
    report = view(cases, resources)
    body = explore(report)
    assert "private-unusable" not in body and "Unavailable" in body
    details = insights(report)["resources"][0]["issues"]
    assert [(i["id"], i["side"], i["reason"]) for i in details] == [
        ("y", "baseline", "missing"),
        ("z", "candidate", "not numeric"),
    ]
    assert "Inspect affected cases" in body
    data, groups, _ = index(body)
    assert [data[i][0] for i in dict(groups)["Latency · measurement gaps"]] == [
        "y",
        "z",
    ]


def test_ranking_and_ambiguous_shortening():
    base = "a" * 66
    report = view(
        context=tuple(
            (f"{side} {field}", value)
            for field, vals in [
                ("Deployment", ("local", "other")),
                ("Prompt", ("user", "system → user")),
                ("Quantization", (base + "A" + base, base + "B" + base)),
                ("Runtime", ("v1", "v2")),
            ]
            for side, value in zip(("Baseline", "Candidate"), vals, strict=True)
        )
    )
    label = comparison_label(report)
    assert "Changed quantization" in label and "“user” → “system → user”" in label
    assert "+2 more" in label and "Deployment" not in label


def test_different_sources_and_units_are_run_level_issues():
    from copy import deepcopy

    from invarlock.evaluation_records.templates import example_project

    a, b, _ = example_project("judge")
    for field, value, expected in (
        ("kind", "derived", "not a measurement"),
        ("unit", "seconds", "Incompatible candidate unit"),
        ("source", "different", "declarations differ"),
    ):
        candidate = deepcopy(b)
        candidate["score_provenance"]["latency_ms"][field] = value
        (gap,) = measured_resources(a, candidate, explain_gaps=True)
        assert gap.change == "Unavailable" and expected in gap.source and not gap.issues
    a["score_provenance"].pop("latency_ms")
    (gap,) = measured_resources(a, b, explain_gaps=True)
    assert "Missing baseline declaration" in gap.source and not gap.gap_examples


def test_partial_measurement_diagnostics_across_outputs():
    from invarlock.report_data import bind_report, selected_cases
    from invarlock.report_explorer import markdown

    def sample(i, raw):
        return {
            "id": str(i),
            "context": {"http_observation": {"id": str(i), "elapsed_seconds": raw}},
        }

    a = {"records": [sample(i, 1) for i in range(7)]}
    b = {
        "records": [
            sample(i, v) for i, v in enumerate((None, -1, False, float("inf"), 1, 2, 3))
        ]
    }
    b["records"][4]["context"]["http_observation"]["id"] = "private"
    b["records"][5]["context"].clear()
    b["records"][6]["error"] = "private"
    resources = measured_resources(a, b, explain_gaps=True)
    (r,) = resources
    assert [issue.reason for issue in r.issues] == [
        "null",
        "negative",
        "not numeric",
        "outside finite range",
        "unmatched observation",
        "missing observation",
        "record error",
    ]
    assert "4 more" in r.gap_examples
    cases = review_cases(
        [Case(str(i), "Unchanged", "1", "1") for i in range(7)], resources=resources
    )
    report = bind_report(view(cases, resources), "digest", ("6",))
    assert (
        "Candidate http_observation.elapsed_seconds · record error"
        in selected_cases(report)[0][1].detail
    )
    assert "private" not in explore(report)
    assert "4 more" in "\n".join(markdown(report))


def test_exact_match_links_distinguish_joint_misses_from_punctuation_only_losses():
    from invarlock.report_cases import _literal_cases
    from invarlock.report_links import filters, note_target
    from invarlock.report_presentation import MatchChanges

    rows, notes, highlight = _literal_cases(
        {"lost": ("a", "a", "a."), "joint": ("a", "z", "a!"), "other": ("b", "b", "b")},
        MatchChanges(1, 0, both_matched=1, both_missed=1),
    )
    cases = review_cases(rows, notes=notes, highlight=highlight)
    groups = filters(cases, view(cases))

    def affected(text):
        target = note_target(cases, next(n for n in notes if n.startswith(text)))
        return {cases.population[i].key for i in groups[target]}

    assert affected("Only trailing") == {"lost"}
    assert (
        affected("Ignoring trailing")
        == affected("The candidate missed")
        == {"lost", "joint"}
    )
    assert "reverses" in highlight and "Inspect cases" in explore(view(cases))


def test_punctuation_links_use_the_recorded_rule_if_detail_wording_changes():
    from invarlock.report_links import filters

    rows = [
        Case(
            key, outcome, "", "", "Edited wording", sensitive=("trailing punctuation",)
        )
        for key, outcome in (
            ("loss", "Lost"),
            ("gain", "Gained"),
            ("joint", "Both missed"),
        )
    ]
    rows.append(Case("detail", "Lost", "Match", "Miss", "Trailing punctuation only"))
    review = review_cases(rows)
    groups = filters(review, view(review))
    assert {review.population[i].key for i in groups["Punctuation-only changes"]} == {
        "loss",
        "gain",
        "detail",
    }


def test_repeated_output_links_prefer_losses_and_break_ties_in_population_order():
    from invarlock.report_insights import CaseReview
    from invarlock.report_links import filters

    def row(key, outcome, before, after):
        return Case(key, outcome, "", "", output=OutputDiff(before, after, ()))

    changed = (
        row("c1", "Changed", "c", "d"),
        row("c2", "Changed", "c", "d"),
    )
    losses = (
        row("l1", "Lost", "b", "z"),
        row("l2", "Regressed", "a", "y"),
        row("l3", "Lost", "x", "y"),
        row("l4", "Lost", "b", "z"),
    )
    review = CaseReview(
        "", 6, changed, retained=changed + losses, transitions=("answer", "pair")
    )
    groups = filters(review, view(review))
    assert groups["Changed outputs"] == (0, 1)
    assert groups["Regressions"] == (2, 3, 4, 5)
    assert groups["Recurring answer"] == groups["Frequent transition"] == (2, 5)

    review = CaseReview("", 2, changed, transitions=("answer",))
    groups = filters(review, view(review))
    assert groups["Recurring answer"] == (0, 1)
    assert "Frequent transition" not in groups


def test_formatting_links_keep_rule_order_and_count_each_case_once():
    from invarlock.report_links import filters

    rows = [
        Case("a", "Lost", "", "", sensitive=("outer whitespace", "letter case")),
        Case("b", "Gained", "", "", sensitive=("letter case", "letter case")),
    ]
    review = review_cases(rows)
    groups = filters(review, view(review))
    labels = [label for label in groups if label in ("Letter case", "Outer whitespace")]
    assert labels == ["Letter case", "Outer whitespace"]
    assert [review.population[i].key for i in groups["Letter case"]] == ["a", "b"]
    assert [review.population[i].key for i in groups["Outer whitespace"]] == ["a"]


def test_scope_finding_uses_exact_slice_even_if_identical_to_a_group():
    from dataclasses import replace

    from invarlock.report_links import result_links

    rows = [scored_case(str(i), 1, int(i >= 2), True) for i in range(8)]
    meta = {str(i): {"category": "short" if i < 4 else "long"} for i in range(8)}
    cases = review_cases(
        rows, metadata=meta, slices=[{"name": "small", "where": {"category": "short"}}]
    )
    report = view(cases)
    overall = report.metrics[0]
    sliced = replace(overall, scope="small", decision="regression", cases=None)
    report = replace(report, metrics=(sliced, overall))
    link = result_links(report)[1]
    assert "#cases-2?" in link and "Inspect slice" in link
    assert dict(cases.groups)["Slice · small"] == (0, 1, 2, 3)


def test_unresolved_check_on_a_passing_result_links_to_its_cases():
    from dataclasses import replace

    from invarlock.report_presentation import CheckView, _findings, _findings_html

    cases = review_cases([Case("sample", "Unchanged", "1", "1")], reconciled=True)
    report = view(cases)
    passed = report.metrics[0]
    pending = replace(
        passed, name="pending", checks=(CheckView("Independent units", "1", "2", None),)
    )
    advisory = replace(
        passed,
        name="advisory",
        required=False,
        decision="regression",
        checks=(
            CheckView("Allowed change", "1", ">= 2", False),
            CheckView("Subject minimum", "1", ">= 3", False),
        ),
    )
    report = replace(report, metrics=(advisory, passed, pending))
    findings, _ = _findings(report)
    assert findings == [(3, pending), (1, advisory)]
    body = _findings_html(report)
    assert "#cases-3?" in body and "#cases-1?" in body and "#cases-2?" not in body
    assert "Allowed change" in body and "Candidate minimum" in body


def test_incomplete_latency_appears_once_with_its_reason():
    from invarlock.evaluation_records.templates import example_project
    from invarlock.record_reporting import _view
    from tests._evaluation_support import build_pack, pack_json

    baseline, subject, policy = example_project("classification")
    subject["records"][-1]["scores"].pop("latency_ms")
    snapshot = build_pack(baseline, subject, policy)
    report = _view(pack_json(snapshot, "report"), snapshot)
    table = explore(report).split('class="tradeoffs"')[1].split("</table>")[0]
    assert table.count('scope="row"') == 2
    assert "Inspect affected cases" in table
    assert "candidate scores.latency_ms · missing" in table
    assert "1 missing results" not in next(
        m.count_summary for m in report.metrics if m.name == "latency"
    )

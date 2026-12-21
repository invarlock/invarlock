"""Exercise the ordinary CLI paths, with no review context or new policy."""

from decimal import Decimal
from pathlib import Path
from xml.etree.ElementTree import fromstring

from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.evaluation_records.templates import example_project
from invarlock.record_reporting import _view
from invarlock.report_presentation import render_html, render_markdown
from tests._evaluation_support import build_pack, pack_json

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_plain_report_surfaces_reversal_without_changing_policy(tmp_path):
    source = EXAMPLES / "hosted-service/references/mistral-7b-http/evidence"
    html, md, xml = (tmp_path / f"report.{ext}" for ext in ("html", "md", "xml"))
    result = CliRunner().invoke(
        app,
        [
            "report",
            str(source),
            "--html",
            str(html),
            "--markdown",
            str(md),
            "--junit",
            str(xml),
        ],
    )
    assert result.exit_code == 0, result.output
    assert fromstring(xml.read_bytes()).get("failures") == "0"
    for text in (result.output, html.read_text(), md.read_text()):
        for expected in (
            "Policy satisfied",
            "13 gained",
            "9 lost",
            "11 of 13 gains",
            "300",
            "286",
            "trailing punctuation",
            "Latency",
        ):
            assert expected in text
        assert "ultrasound" not in text
    assert "Inspect cases in this report" in html.read_text()
    assert "lambada-openai-1088" in html.read_text()


def test_overall_gain_does_not_hide_a_subgroup_or_resource_increase():
    a, b, p = example_project("judge")
    p["slices"] = []
    for run in (a, b):
        run["score_provenance"]["peak_memory_mib"] = dict(
            run["score_provenance"]["latency_ms"], unit="MiB"
        )
        for i, r in enumerate(run["records"]):
            r["scores"].update(
                quality=0.8 if run is a else 0.7 if i < 10 else 1,
                peak_memory_mib=128 if run is a else 256,
            )
            r["metadata"] = {"category": "rare" if i < 10 else "common"}
    snap = build_pack(a, b, p)
    view = _view(pack_json(snap, "report"), snap)
    for text in (render_html(view), render_markdown(view)):
        for label in (
            "category=rare",
            "10 regressed",
            "+128 MiB",
            "Peak memory",
            "MiB",
            "Latency",
        ):
            assert label in text


def test_incomplete_plan_gives_a_count_without_promising_a_pass():
    a, b, p = example_project("classification")
    p["metrics"][0]["minimum_count"] = 50
    p["slices"] = []
    snap = build_pack(a, b, p)
    view = _view(pack_json(snap, "report"), snap)
    assert "10 more" in render_html(view)
    assert "10 more" in render_markdown(view)


def test_width_advice_keeps_a_nearby_policy_limit_distinct():
    baseline, candidate, policy = example_project("classification")
    policy["metrics"] = policy["metrics"][:1]
    policy["metrics"][0]["maximum_interval_width"] = 0.17524
    policy["slices"] = []
    snap = build_pack(baseline, candidate, policy)
    report = pack_json(snap, "report")
    view = _view(report, snap)
    assert view.decision == "insufficient_evidence"
    interval = report["metrics"][0]["interval"]
    width = interval["upper"] - interval["lower"]
    assert width > 0.17524
    for text in (render_html(view), render_markdown(view)):
        assert "Interval width 0.175243 score exceeds 0.17524 score" in text
        assert f"{Decimal(str(width)).scaleb(2)} pp" in text
        assert "17.524 pp" in text


def test_recorded_case_counts_and_preview_use_the_comparison_precision():
    baseline, candidate, policy = example_project("judge")
    policy["metrics"] = policy["metrics"][:1]
    policy["slices"] = []
    # Only the second difference survives conversion to binary64.
    for i in range(2):
        baseline["records"][i]["scores"]["quality"] = 2**53 + i + 1
        candidate["records"][i]["scores"]["quality"] = 2**53
    snap = build_pack(baseline, candidate, policy)
    view = _view(pack_json(snap, "report"), snap)
    cases = view.metrics[0].cases
    assert cases.summary == "1 regressed · 39 unchanged"
    details = dict(view.explanations)
    assert "1 regressed, 39 unchanged" in details["quality case population"]
    assert "Record ID case-1:" in details["quality: regressed"]
    for text in (render_html(view), render_markdown(view)):
        assert "Record ID case-0: retained baseline score 9007199254740993" in text
        assert "retained candidate score 9007199254740992" in text
        assert "same 64-bit floating-point value" in text


def test_reordered_results_keep_the_correct_measurement_and_scope():
    a, b, p = example_project("judge")
    for i, r in enumerate(b["records"]):
        if i % 2 == 0:
            r["scores"]["latency_ms"] = 155
    p["metrics"][1]["maximum_regression"] = 28
    snap = build_pack(a, b, p)
    view = _view(pack_json(snap, "report"), snap)
    failure = view.metrics[0]
    assert (failure.name, failure.scope, failure.decision) == (
        "latency",
        "exceptions",
        "regression",
    )
    assert "overall result passed" in failure.guidance[0]
    totals = {m.name: m.cases for m in view.metrics if m.scope == "overall"}
    assert "20 regressed" in totals["latency"].summary
    assert "40 unchanged" in totals["quality"].summary
    assert totals["latency"].cases[0].baseline == "120"
    assert totals["latency"].cases[0].candidate == "155"
    assert totals["quality"].cases[0].baseline == "0.9"
    assert (
        render_html(view)
        .split('<table class="tradeoffs">')[1]
        .split("</table>")[0]
        .count("Latency")
        == 1
    )


def test_diagnostic_checks_include_joint_misses_and_handle_empty_targets():
    from invarlock.report_cases import _literal_cases
    from invarlock.report_presentation import MatchChanges

    records = {
        "punctuation": ("a", "a。", "a"),
        "whitespace": ("x", " x", "x "),
        "case": ("ss", "ß", "SS"),
        "target": ("!", "", "?"),
        "lost": ("x", "x", "y"),
    }
    cases, notes, highlight = _literal_cases(
        records, MatchChanges(1, 1, both_matched=0, both_missed=3)
    )
    assert not highlight
    assert [r.detail for r in cases] == [
        "Trailing punctuation only",
        "Outer whitespace only",
        "Letter case only",
        "",
        "",
    ]
    assert any("punctuation gives 2 baseline and 1 candidate" in x for x in notes)
    for label in ("letter case", "outer whitespace"):
        assert any(f"{label} gives 2 baseline and 2 candidate" in x for x in notes)


def test_bound_field_agreement_discloses_no_raw_content():
    from invarlock.report_cases import _output_case

    a, b, p = example_project("extraction")
    for row in b["records"][:3]:
        row["output"] = {"amount": -1, "private-answer": "undisclosed"}
    snap = build_pack(a, b, p)
    view = _view(pack_json(snap, "report"), snap)
    for text in (render_html(view), render_markdown(view)):
        assert (
            "Fields · 1 removed, 1 added, 1 changed in 3 of 3 regressed cases" in text
        )
        assert "undisclosed" not in text and "private-answer" not in text
        assert "Built-in json_fields agreement" in text
    assert _output_case("a", {"n": [True]}, {"n": [1]}).outcome == "Changed"
    for after, expected in (
        ("", "Empty candidate"),
        ("hello!", "Trailing punctuation only"),
        ("hello ", "Outer whitespace only"),
        ("Hello", "Letter case only"),
        ("bye", ""),
    ):
        assert _output_case("a", "hello", after).detail == expected


def test_groups_intersections_are_leads_and_use_complete_denominators():
    from invarlock.report_insights import review_cases, scored_case

    # Each of the single-dimension groups has a nonnegative net outcome.
    rows = [scored_case(str(i), 1, 0 if i < 3 else 2, True) for i in range(16)]
    meta = {
        str(i): {
            "language": "fr" if i < 8 else "en",
            "category": "small" if i % 8 < 4 else "large",
            "private": "excluded",
            "topic": "unsafe<" if i % 2 else "unsafe>",
        }
        for i in range(16)
    }
    subset = {"name": "northern", "where": {"language": "fr"}}
    review = review_cases(rows, metadata=meta, slices=[subset], limit=6)
    assert review.patterns == (
        "category=small + language=fr · 3 regressed, 1 improved in 4 pairs",
    )
    assert "excluded" not in str(review) and "unsafe" not in str(review)
    assert review.total == 16 and len(review.cases) == 6
    assert review == review_cases(rows[::-1], metadata=meta, slices=[subset], limit=6)
    assert [c.key for c in review.cases[:3]] == ["0", "1", "2"]
    full = review_cases(rows, metadata=meta, slices=[subset])
    assert len(dict(full.groups)["Slice · northern"]) == 8
    assert len(dict(full.groups)["category=small + language=fr"]) == 4


def test_case_index_is_inert_bounded_and_scored_against_the_original_ids():
    from dataclasses import replace

    from invarlock.report_explorer import html
    from invarlock.report_insights import review_cases, scored_case

    a, b, p = example_project("judge")
    snapshot = build_pack(a, b, p)
    view = _view(pack_json(snapshot, "report"), snapshot)
    attack = "</template><script>bad()</script>\u202e"
    data = [scored_case(str(i), None, 0, False) for i in range(25)]
    data.append(scored_case(attack, 1, 1.000000001, False))
    cases = review_cases(data)
    assert len(cases.cases) == 21 and "25 missing" in cases.summary
    assert cases.cases[0].candidate == "1.000000001"
    metric = replace(view.metrics[0], cases=cases)
    result = html(replace(view, metrics=(metric,)))
    assert "<script>" not in result and "\u202e" not in result
    assert "&lt;/template&gt;" in result and result.count("</template>") == 2
    assert result.count("<template") == 2 and 'id="retest-data"' in result
    assert "All 26 cases are searchable" in result


def test_resources_require_matched_ids_complete_finite_data_and_source():
    from copy import deepcopy

    from invarlock.report_resources import measured_resources

    a, b, _ = example_project("judge")
    b["records"].reverse()
    for row in b["records"]:
        row["scores"]["latency_ms"] = 90
    (measured,) = measured_resources(a, b)
    assert measured.change == "-30 ms (-25%)" and "40/40" in measured.source
    for invalid in (None, False, -1, float("inf")):
        row = b["records"][0]
        row["scores"]["latency_ms"] = invalid
        (partial,) = measured_resources(a, b)
        assert "39/40" in partial.source and partial.change == "Unavailable"
        assert "0 baseline and 1 candidate" in partial.source
    b["score_provenance"]["latency_ms"]["source"] = "different"
    assert not measured_resources(a, b)
    (gap,) = measured_resources(a, b, explain_gaps=True)
    assert (
        "same measurement source and unit" in gap.source and gap.change == "Unavailable"
    )
    for old, new in zip(a["records"], b["records"], strict=True):
        old["context"] = {"elapsed_s": 0.2, "generated_tokens": 0, "memory_mb": 60}
        new["context"] = {"elapsed_s": 0.1, "generated_tokens": 2, "memory_mib": 60}
    values = {r.name: r for r in measured_resources(a, b)}
    assert values["Latency"].change == "-100 ms (-50%)"
    assert values["Generated tokens"].change == "+2 tokens"
    assert values["Memory"].change == "Unavailable"
    b["records"][0]["error"] = "failed"
    assert all(r.change == "Unavailable" for r in measured_resources(a, b))
    b["records"].append(deepcopy(b["records"][0]))
    assert not measured_resources(a, b)


def test_native_observation_ambiguity_and_units():
    from invarlock.report_resources import missing_resources, observed_resources

    records = [
        {
            "kind": "resources",
            "scope": side,
            "payload": {"peak_memory_bytes": value, "generated_tokens": 2},
        }
        for side, value in (("baseline", 100), ("subject", 80), ("comparison", 50))
    ]
    tokens, memory = observed_resources(records)
    assert (tokens.unit, memory.unit) == ("tokens", "bytes")
    assert memory.change == "-20 bytes (-20%)" and tokens.change == "No change"
    assert (
        missing_resources((tokens, memory)) == "No comparable measurements for latency."
    )
    assert all(r.change == "Unavailable" for r in observed_resources(records + records))


def test_native_and_likelihood_indexes_come_from_retained_pairs(tmp_path):
    from invarlock.evidence_reporting import render_evidence

    for name, source, expected in (
        ("native", "acceptance-handoff/golden/evidence", "50 both matched"),
        (
            "loss",
            "captured-results/references/mistral-7b-likelihood/evidence",
            "370 regressed · 30 improved",
        ),
    ):
        dest = tmp_path / (name + ".html")
        render_evidence(EXAMPLES / source, html_path=dest)
        assert expected in dest.read_text()
        assert "Inspect cases in this report" in dest.read_text()


def test_judge_width_uses_independent_units_and_skips_missing_side(tmp_path):
    from invarlock.judge_measurements.reporting import _snapshot
    from invarlock.judge_measurements.reporting import _view as judge_view
    from tests.judge_measurements.support import _publish

    pub, _ = _publish(
        tmp_path,
        incomplete=True,
        policy_changes={"minimum_units": 20, "maximum_interval_width": "0.3"},
    )
    view, _ = judge_view(*_snapshot(pub.path))
    (metric,) = view.metrics
    assert metric.cases.summary == "1 missing · 15 improved"
    assert "missing or incomplete" in metric.guidance[0]
    assert "complete independent units" in metric.guidance[-1]
    assert "still depends on scores" in render_html(view)


def test_evidence_set_preserves_each_component_and_shares_measurements(tmp_path):
    from invarlock.evidence_sets.reporting import build_evidence_set_view
    from tests.evidence_sets.support import fixture

    view, _, _ = build_evidence_set_view(fixture(tmp_path)[0])
    cases = [m for m in view.metrics if m.cases]
    assert {m.name.split(" · ")[0] for m in cases} == {"Deterministic", "Judge"}
    assert render_html(view).count('<details class="case-browser" id="cases-') >= 1


def test_configured_limits_are_never_operational_measurements():
    from invarlock.report_resources import measured_resources, observed_resources

    limits = {
        "settings": {"memory_mib": 4096, "latency_ms": 1000},
        "token_budget": 400,
        "max_tokens": 100,
        "runtime_memory_mib": 512,
        "timeout_s": 60,
    }
    run = {"records": [{"id": "a", "context": limits, "scores": {"memory_mib": 4}}]}
    assert not measured_resources(run, run)
    observations = [
        {"scope": side, "kind": "settings", "payload": limits["settings"]}
        for side in ("baseline", "subject")
    ]
    assert not observed_resources(observations)


def test_faster_mean_can_hide_slower_tail_and_measures_require_paired_ids():
    from invarlock.report_resources import measured_resources

    def run(times):
        return {
            "records": [
                {
                    "id": str(i),
                    "context": {
                        "http_observation": {"id": str(i), "elapsed_seconds": t}
                    },
                }
                for i, t in enumerate(times)
            ]
        }

    left, right = run([0.15] * 20), run([0.1] * 18 + [0.4, 0.5])
    mean, tail = measured_resources(left, right)
    assert mean.candidate == "135 ms" and mean.change == "-15 ms (-10%)"
    assert (
        tail.name == "P95 latency"
        and tail.candidate == "400 ms"
        and tail.baseline == "150 ms"
    )
    right["records"][-1]["context"]["http_observation"]["id"] = "other"
    (unavailable,) = measured_resources(left, right)
    assert unavailable.change == "Unavailable" and "19/20" in unavailable.source


def test_latency_keeps_seconds_when_milliseconds_obscure_the_mean_or_p95():
    from invarlock.report_resources import measured_resources

    def run(times):
        return {
            "records": [
                {"id": str(i), "context": {"elapsed_seconds": t}}
                for i, t in enumerate(times)
            ]
        }

    a, b = 0.0021, 0.0021000000000000003
    assert a < b and a * 1000 == b * 1000
    (single,) = measured_resources(run([a]), run([b]))
    assert (single.baseline, single.candidate) == (f"{a} s", f"{b} s")
    assert single.latency_changes == {"0": b - a}
    assert single.change != "No change"

    # The two P95 values come from different cases. The means remain distinct.
    left = run([0.001] * 18 + [a, 0.010])
    right = run([0.001] * 17 + [b, 0.004, 0.0009])
    mean, tail = measured_resources(left, right)
    assert mean.unit == tail.unit == "s"
    assert (tail.baseline, tail.candidate) == (f"{a} s", f"{b} s")
    assert mean.latency_changes["17"] == b - 0.001
    assert tail.change != "No change"

    (extreme,) = measured_resources(run([1e306]), run([1e307]))
    assert extreme.unit == "s" and "inf" not in extreme.change


def test_extreme_values_do_not_produce_nonfinite_or_contradictory_summaries():
    from invarlock.report_resources import measured_resources

    def records(value):
        return {
            "records": [
                {"id": str(i), "context": {"latency_ms": value}} for i in range(2)
            ]
        }

    assert not measured_resources(records(1e308), records(0))
    (precise,) = measured_resources(records(1.0000001), records(1.0000002))
    assert precise.candidate != precise.baseline
    (extreme,) = measured_resources(records(1e-320), records(1))
    assert "inf" not in extreme.change


def test_adverse_groups_and_missing_cases_survive_small_index_limit():
    from invarlock.report_insights import review_cases, scored_case

    rows = [scored_case(str(i), 1, 0 if i < 4 else 2, True) for i in range(12)]
    details = {
        str(i): {"category": "unindexed" if i in (2, 3) else "other"} for i in range(12)
    }
    cases = review_cases(rows, metadata=details, limit=2)
    assert cases.patterns == (
        "category=unindexed · 2 regressed, 0 improved in 2 pairs",
    )
    assert dict(cases.groups)["category=unindexed"] == (2, 3)
    assert cases.summary == "4 regressed · 8 improved"


def test_missing_and_width_guidance_do_not_predict_a_sample_size():
    from invarlock.report_insights import evidence_gaps

    missing, short, wide = evidence_gaps(
        40, 45, 1, width=0.32, maximum=0.1, unit="score"
    )
    assert "1 missing result in" in missing
    assert "5 more than the 40" in short
    assert "0.32 score exceeds 0.1 score" in wide
    assert "depends on their variation" in wide
    assert not evidence_gaps(40, 40, 0, width=0.1, maximum=0.1, unit="score")


def test_judge_precision_reports_when_no_width_target_is_supported(tmp_path):
    from invarlock.judge_measurements.reporting import _snapshot
    from invarlock.judge_measurements.reporting import _view as judge_view
    from tests.judge_measurements.support import _publish

    pub, _ = _publish(
        tmp_path,
        policy_changes={"maximum_interval_width": "0.001", "subject_bound": "0.5"},
    )
    retained, artifacts = _snapshot(pub.path)
    view, _ = judge_view(retained, artifacts)
    advice = view.metrics[0].guidance
    assert "No worst-case width guarantee found through 10,000" in advice[-1]
    # Rendering an altered plan must not attach a forecast to the old policy.
    artifacts["plan"]["prompt"]["reference_mode"] = "per_case"
    unbound, _ = judge_view(retained, artifacts)
    assert "No width forecast available" in unbound.metrics[0].guidance[-1]


def test_unbound_comparison_cannot_infer_cases_or_measurements():
    a, b, p = example_project("classification")
    p["metrics"] = p["metrics"][:1]
    p["slices"] = []
    snap = build_pack(a, b, p)
    comparison = pack_json(snap, "report")
    raw = _view(comparison, None)
    assert not raw.resources and not raw.metrics[0].cases
    for text in (render_html(raw), render_markdown(raw)):
        assert "What changed across cases" not in text
    bound = _view(comparison, snap)
    assert "Built-in normalized_match agreement" in render_html(bound)
    assert "scores.latency_ms" in render_html(bound)

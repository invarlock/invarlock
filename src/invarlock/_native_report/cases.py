"""Reconcile optional case detail without changing the recorded policy verdict."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from invarlock._native_report.bindings import load_object_with_bytes
from invarlock._numeric import finite_float
from invarlock.report_presentation import ReportView
from invarlock.report_result import EvidenceReportError


def attach_insights(
    root: Path,
    view: ReportView,
    report: dict[str, Any],
    observations: list[dict[str, Any]],
) -> ReportView:
    """Use only fixed members of the authenticated, materialized snapshot."""
    from invarlock.report_analysis import precision_hint
    from invarlock.report_cases import _literal_cases
    from invarlock.report_insights import evidence_gaps, review_cases, scored_case
    from invarlock.report_outputs import compare_outputs
    from invarlock.report_resources import observed_resources

    def records(path: str) -> dict[str, dict[str, Any]]:
        data, _ = load_object_with_bytes(root / path, label="case records")
        items = data["records"]
        if not isinstance(items, list) or len(items) != report["record_count"]:
            raise ValueError("inconsistent record count")
        by_id = {
            r["record_id"]: r
            for r in items
            if isinstance(r, dict) and isinstance(r.get("record_id"), str)
        }
        if len(by_id) != len(items):
            raise ValueError("case identity unavailable")
        return by_id

    metric = view.metrics[0]
    sample = report.get("sample_qualification", {})
    width = sample.get("interval_width")
    guidance: tuple[str, ...] = ()
    if width is not None:
        guidance = evidence_gaps(
            report["record_count"],
            sample["record_count"]["minimum"],
            0,
            width=width["observed"],
            maximum=width["maximum"],
            unit=width["unit"].replace("_", " "),
        )
    try:
        pairs = records("records/paired-records.json")
        # Read both scores before loading any supporting records. Exact-match
        # rows are built from the reconciled outputs below.
        rows = []
        for key, pair in pairs.items():
            baseline_score = finite_float(pair["baseline"]["score"])
            subject_score = finite_float(pair["subject"]["score"])
            higher = report["metric"] != "normalized_nll_per_utf8_byte"
            if not metric.match_changes:
                rows.append(scored_case(key, baseline_score, subject_score, higher))

        notes: tuple[str, ...] = ("Recorded scores from records/paired-records.json.",)
        outputs = {}
        highlight = ""
        if metric.match_changes:
            schedule = records("schedule/runtime-behavioral-schedule.json")
            before, after = (
                records(f"providers/{side}/runtime-scoring.observation.json")
                for side in ("baseline", "subject")
            )
            text = {}
            for k, pair in pairs.items():
                target = schedule[k]["expected_output"]
                a, b = before[k]["output_text"], after[k]["output_text"]
                if (
                    not all(isinstance(v, str) for v in (a, b, target))
                    or not pair["input_sha256"]
                    == schedule[k]["input_sha256"]
                    == before[k]["input_sha256"]
                    == after[k]["input_sha256"]
                    or (pair["baseline"]["score"], pair["subject"]["score"])
                    != (int(a == target), int(b == target))
                ):
                    raise ValueError("unreconciled case")
                text[k] = (target, a, b)
            rows, notes, highlight = _literal_cases(text, metric.match_changes)
            outputs = compare_outputs({k: (a, b) for k, (_, a, b) in text.items()})
            if (
                sum(r.outcome == "Lost" for r in rows) != metric.match_changes.lost
                or sum(r.outcome == "Gained" for r in rows)
                != metric.match_changes.gained
                or sum(r.outcome == "Both matched" for r in rows)
                != metric.match_changes.both_matched
            ):
                raise ValueError("unreconciled tally")
        if (
            width is not None
            and report["metric"] == "exact_match"
            and all(row.delta is not None for row in rows)
        ):
            hint = precision_hint(
                len(rows),
                width["observed"],
                width["maximum"],
                minimum=sample["record_count"]["minimum"],
            )
            if hint:
                guidance += (hint,)
        cases = review_cases(
            rows,
            notes=notes,
            highlight=highlight,
            outputs=outputs,
            unit="match"
            if metric.match_changes
            else "nats/byte"
            if report["metric"] == "normalized_nll_per_utf8_byte"
            else "score",
        )
    except (ValueError, KeyError, TypeError, EvidenceReportError):
        cases = None
        guidance += (
            "Case detail unavailable. Check the original paired records with the independent verifier.",
        )
    return replace(
        view,
        metrics=(replace(metric, cases=cases, guidance=guidance),),
        resources=observed_resources(observations),
    )

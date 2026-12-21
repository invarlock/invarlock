"""Describe retained cases and literal matches without invoking policy replay."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from invarlock._numeric import finite_float
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.report_analysis import SOURCE_FIELDS, precision_hint
from invarlock.report_insights import (
    MAX_CASES,
    MAX_REPORT_CASES,
    Case,
    evidence_gaps,
    review_cases,
    score_outcome,
    scored_case,
)
from invarlock.report_outputs import compare_outputs
from invarlock.report_presentation import (
    AnswerGroup,
    MatchChanges,
    MetricView,
    ReportView,
)
from invarlock.report_resources import measured_resources


def _stem(text: str) -> str:
    end = len(text)
    while end and unicodedata.category(text[end - 1]).startswith("P"):
        end -= 1
    return text[:end]


def with_match_changes(
    view: ReportView,
    inputs: dict[str, dict[str, Any]],
    *,
    include_scored_answers: bool = False,
) -> ReportView:
    """Reconcile a descriptive tally with complete literal comparisons."""
    from invarlock.record_reporting import _binary_match_counts

    eligible = {
        m["name"]
        for m in inputs["policy"]["metrics"]
        if m["kind"] == "exact_match" and not m.get("configuration")
    }
    totals = {
        m["name"]: (m["count"], _binary_match_counts(m))
        for m in inputs["report"]["metrics"]
        if m["name"] in eligible and m["slice"] == "overall" and not m["missing_ids"]
    }
    if not totals:
        return view
    left = {r["id"]: r for r in inputs["baseline"]["records"]}
    right = {r["id"]: r for r in inputs["subject"]["records"]}
    if (
        left.keys() != right.keys()
        or len(left) != len(inputs["baseline"]["records"])
        or len(right) != len(inputs["subject"]["records"])
    ):
        return view
    # Partition changed cases only. This never normalizes the actual scoring inputs.
    counts = {(gain, punct): 0 for punct in (True, False) for gain in (True, False)}
    examples: dict[tuple[bool, bool], list[tuple[str, tuple[str, str, str] | None]]] = {
        key: [] for key in counts
    }
    both = 0
    lost_ids: list[str] = []
    gained_ids: list[str] = []
    for key in sorted(left):
        a, b = left[key], right[key]
        if (
            a.get("error") is not None
            or b.get("error") is not None
            or a.get("expected") != b.get("expected")
            or not all(
                isinstance(v, str)
                for v in (a.get("output"), b.get("output"), a.get("expected"))
            )
        ):
            return view
        before, after = a["output"] == a["expected"], b["output"] == b["expected"]
        if before and after:
            both += 1
        elif before != after:
            ids = gained_ids if after else lost_ids
            if len(ids) < 20:
                ids.append(key)
            common = _stem(a["output"])
            group = (after, bool(common) and common == _stem(b["output"]))
            counts[group] += 1
            if len(examples[group]) < 20:
                fields = (a["expected"], a["output"], b["output"])
                # Never truncate an answer into an apparent match.
                reveal = include_scored_answers and all(len(t) <= 160 for t in fields)
                examples[group].append((key, fields if reveal else None))
    gained = counts[True, True] + counts[True, False]
    lost = counts[False, True] + counts[False, False]
    expected = (len(left), (both + lost, both + gained))
    changes = MatchChanges(
        lost,
        gained,
        tuple(lost_ids),
        tuple(gained_ids),
        both_matched=both,
        both_missed=len(left) - both - lost - gained,
        groups=tuple(
            AnswerGroup(gain, punct, n, tuple(examples[gain, punct]))
            for (gain, punct), n in counts.items()
        )
        if lost or gained
        else (),
    )
    metrics = tuple(
        replace(m, match_changes=changes)
        if m.scope == "overall" and totals.get(m.name) == expected
        else m
        for m in view.metrics
    )
    if not any(m.match_changes for m in metrics):
        return view
    return replace(
        view,
        metrics=metrics,
        assurance=tuple(
            (
                label,
                "This report counted literal matches for exploration. The policy was not replayed.",
            )
            if label == "Replay and scoring"
            else (label, value)
            for label, value in view.assurance
        ),
    )


_ROUNDED_TIE = "The retained scores round to the same 64-bit floating-point value"


def captured_case_readings(
    inputs: dict[str, dict[str, Any]],
    comparison: dict[str, Any],
) -> tuple[tuple[str, str], ...]:
    baseline = {r["id"]: r for r in inputs["baseline"]["records"]}
    candidate = {r["id"]: r for r in inputs["subject"]["records"]}
    rows = [
        (
            "Case selection",
            "Each example is the first record in stable ID order in its category. Counts cover each overall metric once across the retained pairs. A different output alone says nothing about quality. See the companion evidence for raw inputs and outputs.",
        )
    ]
    overall: dict[str, list[str]] = {}
    for row in comparison["metrics"]:
        if row["slice"] == "overall":
            overall.setdefault(row["name"], row["missing_ids"])
    for metric in inputs["policy"]["metrics"]:
        recorded = metric["kind"] == "recorded"
        score_key = metric.get("score_key")
        higher = metric.get("direction") == "higher"
        missing_ids = set(overall[metric["name"]])
        likelihood = metric["kind"] == "normalized_nll_per_utf8_byte"
        categories = (
            ("improved", "regressed", "unchanged", "missing")
            if recorded
            else ("paired likelihoods", "missing")
            if likelihood
            else ("output changed", "unchanged", "missing")
        )
        counts = dict.fromkeys(categories, 0)
        first: dict[str, str] = {}
        for key, left in baseline.items():
            right = candidate[key]
            if key in missing_ids:
                category = "missing"
            elif likelihood:
                category = "paired likelihoods"
            elif recorded:
                # Match the binary64 scores used for the comparison and preview.
                old = finite_float(left["scores"][score_key])
                new = finite_float(right["scores"][score_key])
                category = (
                    "missing"
                    if old is None or new is None
                    else score_outcome(old, new, higher).lower()
                )
            else:
                category = (
                    "unchanged"
                    if _same_output(left["output"], right["output"])
                    else "output changed"
                )
            counts[category] += 1
            # The smallest ID is independent of input order. Format only those examples.
            if category not in first or key < first[category]:
                first[category] = key
        rows.append(
            (
                f"{metric['name']} case population",
                f"{len(baseline)} paired records; "
                + ", ".join(
                    "1 paired likelihood"
                    if k == "paired likelihoods" and n == 1
                    else f"{n} {k}"
                    for k, n in counts.items()
                )
                + (
                    ". The loss comparison uses reference likelihoods. It does not compare generated answers."
                    if likelihood
                    else "."
                )
                + " Attempted and excluded totals outside these retained runs are unknown.",
            )
        )
        for category in categories:
            label = f"{metric['name']}: {category}"
            if category not in first:
                rows.append(
                    (label, "No cases in this category in the retained population.")
                )
                continue
            key = first[category]
            if category == "missing":
                detail = "a retained result is missing or errored"
            elif likelihood:
                detail = "both runs retained likelihoods for the reference continuation"
            elif recorded:
                old = baseline[key]["scores"][score_key]
                new = candidate[key]["scores"][score_key]
                detail = f"retained baseline score {old}; retained candidate score {new} {metric['unit']}"
                if category == "unchanged" and old != new:
                    detail += ". " + _ROUNDED_TIE
            else:
                detail = "retained output comparison only; task-score direction is not inferred"
            rows.append((label, f"Record ID {key}: {detail}."))
    return tuple(rows)


def _literal_cases(
    text: dict[str, tuple[str, str, str]],
    changes: MatchChanges,
) -> tuple[list[Case], tuple[str, ...], str]:
    """Check formatting sensitivity across *all* retained answers, including joint misses."""
    rows = []
    punctuation_gains = punctuation_losses = 0
    variants: tuple[tuple[str, Callable[[str], str]], ...] = (
        ("trailing punctuation", _stem),
        ("outer whitespace", str.strip),
        ("letter case", str.casefold),
    )
    tallies = [[0, 0] for _ in variants]
    for key, (expected, a, b) in text.items():
        before, after = a == expected, b == expected
        outcome = {
            (True, True): "Both matched",
            (False, False): "Both missed",
            (False, True): "Gained",
            (True, False): "Lost",
        }[before, after]
        detail = "Empty candidate" if a and not b else ""
        sensitive_rules = []
        for j, (label, transform) in enumerate(variants):
            target, left, right = transform(expected), transform(a), transform(b)
            # A punctuation-only reference cannot become a match to an empty answer.
            tallies[j][0] += int(target == left if target else before)
            tallies[j][1] += int(target == right if target else after)
            if target and ((target == left) != before or (target == right) != after):
                sensitive_rules.append(label)
            if a != b and left and left == right and not detail:
                detail = label.capitalize() + " only"
                if j == 0 and before != after:
                    punctuation_gains += int(after)
                    punctuation_losses += int(before)
        rows.append(
            Case(
                key,
                outcome,
                "Match" if before else "Miss",
                "Match" if after else "Miss",
                detail,
                int(after) - int(before),
                sensitive=tuple(sensitive_rules),
            )
        )
    notes = []
    highlight = ""
    original = changes.gained - changes.lost
    both = changes.both_matched or 0
    missed = len(rows) - both - changes.gained
    if missed:
        notes.append(
            f"The candidate missed {missed:,} of {len(rows):,} under the recorded rule."
        )
    sensitive = False
    for (label, _), (base, candidate) in zip(variants, tallies, strict=True):
        delta = candidate - base
        if (base, candidate) == (both + changes.lost, both + changes.gained):
            continue
        sensitive = True
        if delta * original < 0 and not highlight:
            highlight = f"Ignoring {label} reverses the observed change from {original:+,} to {delta:+,} matches."
        notes.append(
            f"Ignoring {label} gives {base:,} baseline and {candidate:,} candidate matches out of {len(rows):,} ({delta:+,} net)."
        )
    changed = []
    for count, total, group in (
        (punctuation_gains, changes.gained, "gains"),
        (punctuation_losses, changes.lost, "losses"),
    ):
        if count:
            changed.append(f"{count:,} of {total:,} {group}")
    if changed:
        notes.append(
            "Only trailing punctuation changed in " + " and ".join(changed) + "."
        )
    if sensitive:
        notes.append(
            "Confirm which formatting differences matter for this task before using the result."
        )
    return rows, tuple(notes), highlight


def _same_output(a: Any, b: Any) -> bool:
    # JSON booleans and numbers compare equal in Python, even in nested objects.
    if isinstance(a, (dict, list)) and isinstance(b, type(a)):
        return canonical_json_bytes(a) == canonical_json_bytes(b)
    return type(a) is type(b) and a == b


def _output_case(key: str, a: Any, b: Any) -> Case:
    detail = ""
    if _same_output(a, b):
        return Case(key, "Unchanged", "—", "—")
    if isinstance(a, dict) and isinstance(b, dict):
        removed = len(a.keys() - b.keys())
        added = len(b.keys() - a.keys())
        changed = sum(not _same_output(a[k], b[k]) for k in a.keys() & b.keys())
        detail = f"Fields · {removed} removed, {added} added, {changed} changed"
    elif isinstance(a, str) and isinstance(b, str) and a != b:
        if a and not b:
            detail = "Empty candidate"
        elif _stem(a) and _stem(a) == _stem(b):
            detail = "Trailing punctuation only"
        elif a.strip() == b.strip():
            detail = "Outer whitespace only"
        elif a.casefold() == b.casefold():
            detail = "Letter case only"
    return Case(
        key,
        "Changed",
        "—",
        "—",
        detail,
    )


def _reconciled(
    spec: dict[str, Any],
    result: dict[str, Any],
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
) -> list[Case] | None:
    """Only describe complete built-in outcomes consistent with both recorded means."""
    from invarlock.core.scoring import KINDS, agreement, captured_output_available

    kind = spec["kind"]
    if (
        kind not in KINDS
        or kind == "exact_match"
        or not left
        or left.keys() != right.keys()
        or result["missing_ids"]
        or result.get("kind") != kind
        or result.get("scoring_assurance") != "recomputed"
        or result.get("aggregation") != "mean"
        or result.get("direction") != spec["direction"]
    ):
        return None
    rows = []
    before, after = [], []
    try:
        for key, a in left.items():
            b = right[key]
            if (
                any(
                    r.get("error") is not None
                    or not captured_output_available(kind, r["output"])
                    for r in (a, b)
                )
                or canonical_json_bytes(a["expected"])
                != canonical_json_bytes(b["expected"])
                or canonical_json_bytes(a["input"]) != canonical_json_bytes(b["input"])
            ):
                return None
            x, y = (
                agreement(kind, r["expected"], r["output"], spec["configuration"])
                for r in (a, b)
            )
            before.append(x)
            after.append(y)
            rows.append(
                scored_case(
                    key,
                    x,
                    y,
                    spec["direction"] == "higher",
                    detail=_output_case(key, a["output"], b["output"]).detail
                    if x != y
                    else "",
                )
            )
    except (ArithmeticError, ValueError, KeyError, TypeError, RecursionError):
        return None
    if any(
        math.fsum(col) / len(rows) != result.get(side + "_mean")
        for side, col in (("baseline", before), ("subject", after))
    ):
        return None
    return rows


def _captured_cases(
    metric: MetricView,
    policy: dict[str, Any],
    result: dict[str, Any],
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
) -> tuple[list[Case], tuple[str, ...], str]:
    if metric.match_changes:
        return _literal_cases(
            {
                k: (a["expected"], a["output"], right[k]["output"])
                for k, a in left.items()
            },
            metric.match_changes,
        )
    kind = policy["kind"]
    higher = policy["direction"] == "higher"
    if (matched := _reconciled(policy, result, left, right)) is not None:
        return (
            matched,
            (
                f"Built-in {kind} agreement reconciles with both recorded means. Higher is better."
                if higher
                else f"Built-in {kind} agreement reconciles with both recorded means. Lower is better.",
            ),
            "",
        )
    missing = set(result["missing_ids"])
    rows = []
    for key, a in left.items():
        b = right[key]
        if key in missing or a.get("error") is not None or b.get("error") is not None:
            rows.append(Case(key, "Missing", "—", "—"))
        elif kind == "recorded":
            score = policy["score_key"]
            old, new = a["scores"].get(score), b["scores"].get(score)
            row = scored_case(key, finite_float(old), finite_float(new), higher)
            if row.outcome == "Unchanged" and old != new:
                row = row._replace(detail=_ROUNDED_TIE)
            elif row.outcome == "Regressed":
                row = row._replace(
                    detail=_output_case(key, a.get("output"), b.get("output")).detail
                )
            rows.append(row)
        elif kind == "normalized_nll_per_utf8_byte":
            from invarlock.evaluation_comparison.likelihood import likelihood_value

            rows.append(
                scored_case(key, likelihood_value(a), likelihood_value(b), False)
            )
        else:
            rows.append(_output_case(key, a.get("output"), b.get("output")))
    if kind == "recorded":
        return (
            rows,
            (
                f"Recorded {policy['unit']} per case. {'Higher' if higher else 'Lower'} is better.",
            ),
            "",
        )
    if kind == "normalized_nll_per_utf8_byte":
        return (
            rows,
            (
                "Reference loss in nats per byte. Lower is better. The policy compares the two means by ratio.",
            ),
            "",
        )
    return (
        rows,
        (
            "Output differences only. Per-case scores are unavailable. A change alone gives no quality direction.",
        ),
        "",
    )


def captured_insights(
    view: ReportView, inputs: dict[str, dict[str, Any]]
) -> ReportView:
    from invarlock.core.scoring import KINDS as BUILT_INS

    view = with_match_changes(view, inputs)
    policy = inputs["policy"]
    definitions = {m["name"]: m for m in policy["metrics"]}
    left, right = (
        {r["id"]: r for r in inputs[side]["records"]}
        for side in ("baseline", "subject")
    )
    if left.keys() != right.keys() or any(
        len(inputs[s]["records"]) != len(left) for s in ("baseline", "subject")
    ):
        return view
    metadata = {
        k: a.get("metadata", {})
        for k, a in left.items()
        if a.get("metadata") == right[k].get("metadata")
    }
    limit = min(MAX_CASES, MAX_REPORT_CASES // len(definitions))
    resources = measured_resources(
        inputs["baseline"], inputs["subject"], explain_gaps=True
    )
    measurements = {r.key for r in resources if r.key}
    has_source_fields = len(metadata) != len(left) or any(
        field in meta for meta in metadata.values() for field in SOURCE_FIELDS
    )
    outputs = (
        compare_outputs(
            {
                k: (r["output"], right[k]["output"])
                for k, r in left.items()
                if r.get("error") is None and right[k].get("error") is None
            }
        )
        if any(
            m["kind"] != "normalized_nll_per_utf8_byte"
            and m.get("score_key") not in measurements
            for m in definitions.values()
        )
        else {}
    )
    metrics = []
    # Findings are displayed in urgency order, independent of the signed array order.
    results = {(r["name"], r["slice"]): r for r in inputs["report"]["metrics"]}
    for metric in view.metrics:
        result = results[metric.name, metric.scope]
        spec = definitions[metric.name]
        raw_interval = result["interval"]
        advice = evidence_gaps(
            result["count"],
            spec["minimum_count"],
            len(result["missing_ids"]),
            width=(raw_interval["upper"] - raw_interval["lower"])
            if raw_interval
            else None,
            maximum=spec.get("maximum_interval_width"),
            unit="ratio"
            if spec["kind"] == "normalized_nll_per_utf8_byte"
            else spec["unit"],
        )
        if (
            raw_interval
            and not result["missing_ids"]
            and result["aggregation"] == "mean"
            and not has_source_fields
        ):
            hint = precision_hint(
                result["count"],
                raw_interval["upper"] - raw_interval["lower"],
                spec.get("maximum_interval_width"),
                minimum=spec["minimum_count"],
            )
            if hint:
                advice += (hint,)
        cases = None
        if metric.scope == "overall" and len(left) == result["count"]:
            rows, notes, highlight = _captured_cases(metric, spec, result, left, right)
            measurement = spec.get("score_key") in measurements
            cases = review_cases(
                rows,
                metadata=metadata if len(metadata) == len(left) else None,
                slices=policy["slices"],
                limit=limit,
                notes=notes,
                highlight=highlight,
                outputs=outputs
                if not measurement and spec["kind"] != "normalized_nll_per_utf8_byte"
                else None,
                resources=resources,
                measurement=measurement,
                reconciled=spec["kind"] in BUILT_INS
                and spec["kind"] != "exact_match"
                and all(r.delta is not None for r in rows),
                unit="match"
                if metric.match_changes
                else "nats/byte"
                if spec["kind"] == "normalized_nll_per_utf8_byte"
                else spec["unit"],
            )
        elif (
            metric.scope != "overall"
            and metric.decision != "pass"
            and any(
                m.name == metric.name and m.scope == "overall" and m.decision == "pass"
                for m in view.metrics
            )
        ):
            advice = (
                "The overall result passed, but this slice needs review.",
                *advice,
            )
        metrics.append(
            replace(
                metric,
                cases=cases,
                guidance=advice,
                scoring_key=(
                    spec["kind"],
                    spec["score_key"]
                    if spec["kind"] == "recorded"
                    else canonical_json_bytes(spec["configuration"]).decode(),
                ),
                measurement_key=spec.get("score_key", "")
                if result["aggregation"] == "mean"
                else "",
            )
        )
    if any(m.cases and m.cases.reconciled for m in metrics):
        view = replace(
            view,
            assurance=tuple(
                (
                    label,
                    "This report checked built-in agreement against the recorded means for exploration. The policy was not replayed."
                    if label == "Replay and scoring"
                    else text,
                )
                for label, text in view.assurance
            ),
        )
    return replace(
        view,
        metrics=tuple(metrics),
        resources=resources,
    )

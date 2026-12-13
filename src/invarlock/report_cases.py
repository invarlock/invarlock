"""Describe retained cases and literal matches without invoking policy replay."""

from __future__ import annotations

import unicodedata
from dataclasses import replace
from typing import Any

from invarlock.report_presentation import AnswerGroup, MatchChanges, ReportView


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
    """Add a descriptive tally only to packaged, complete literal comparisons."""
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
                "Packaging counted literal matches against the retained references. The policy was not replayed.",
            )
            if label == "Replay and scoring"
            else (label, value)
            for label, value in view.assurance
        ),
    )


def captured_case_readings(
    inputs: dict[str, dict[str, Any]],
    comparison: dict[str, Any],
) -> tuple[tuple[str, str], ...]:
    baseline = {r["id"]: r for r in inputs["baseline"]["records"]}
    candidate = {r["id"]: r for r in inputs["subject"]["records"]}
    rows = [
        (
            "Case selection",
            "Each example is the first record in stable ID order in its category. Counts cover each overall metric once across the retained pairs. Only recorded scores support per-case quality comparisons here. A different output alone says nothing about quality. See the companion evidence for raw inputs and outputs.",
        )
    ]
    overall: dict[str, list[str]] = {}
    for row in comparison["metrics"]:
        if row["slice"] == "overall":
            overall.setdefault(row["name"], row["missing_ids"])
    for metric in inputs["policy"]["metrics"]:
        recorded = metric["kind"] == "recorded"
        score_key = metric.get("score_key")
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
                old, new = left["scores"][score_key], right["scores"][score_key]
                if old == new:
                    category = "unchanged"
                elif (new > old) == (metric["direction"] == "higher"):
                    category = "improved"
                else:
                    category = "regressed"
            else:
                category = (
                    "unchanged"
                    if left["output"] == right["output"]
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
            else:
                detail = "retained output comparison only; task-score direction is not inferred"
            rows.append((label, f"Record ID {key}: {detail}."))
    return tuple(rows)

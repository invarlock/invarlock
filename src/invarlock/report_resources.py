"""Compare timing, memory and output length across retained measurements."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from invarlock._numeric import finite_float
from invarlock.report_distributions import Distribution, distribution, paired_numbers


class MeasurementIssue(NamedTuple):
    id: str
    side: str
    field: str
    reason: str


class Resource(NamedTuple):
    name: str
    baseline: str
    candidate: str
    change: str
    source: str
    key: str = ""
    paired: Distribution | None = None
    latency_changes: dict[str, float] | None = None
    timing_reversal: bool = False
    unit: str = ""
    issues: tuple[MeasurementIssue, ...] = ()

    @property
    def gap_examples(self) -> str:
        if not self.issues:
            return ""
        examples = [
            f"{x.id} · {x.side} {x.field} · {x.reason}" for x in self.issues[:3]
        ]
        if len(self.issues) > 3:
            examples.append(f"{len(self.issues) - 3:,} more in the case details")
        return " / ".join(examples)


# Field names include the unit. A score additionally needs matching source
# declarations on both runs. Do not equate e.g. MB and MiB or peak and mean.
_FIELDS = {
    "latency_ms": ("Latency", "ms", ("ms", "milliseconds")),
    "duration_ms": ("Latency", "ms", ("ms", "milliseconds")),
    "elapsed_s": ("Latency", "s", ("s", "seconds")),
    "elapsed_seconds": ("Latency", "s", ("s", "seconds")),
    "peak_memory_bytes": ("Peak memory", "bytes", ("bytes",)),
    "peak_memory_mib": ("Peak memory", "MiB", ("mib",)),
    "peak_memory_mb": ("Peak memory", "MB", ("mb",)),
    "memory_bytes": ("Memory", "bytes", ("bytes",)),
    "memory_mib": ("Memory", "MiB", ("mib",)),
    "memory_mb": ("Memory", "MB", ("mb",)),
    "generated_tokens": ("Generated tokens", "tokens", ("tokens",)),
}


def _value(raw: object) -> float | None:
    value = finite_float(raw)
    return value if value is not None and value >= 0 else None


def _row(name: str, unit: str, a: float, b: float, source: str) -> Resource:
    change = f"{b - a:+.4g} {unit}" if a != b else "No change"
    if a and b != a:
        percent = (b - a) / a * 100
        if math.isfinite(percent):
            change += f" ({percent:+.3g}%)"
    before, after = paired_numbers(a, b)
    return Resource(
        name,
        f"{before} {unit}",
        f"{after} {unit}",
        change,
        source,
        unit=unit,
    )


def _context(row: dict[str, Any]) -> dict[str, Any]:
    context = row.get("context")
    return context if isinstance(context, dict) else {}


def _measurement(
    row: dict[str, Any], location: str, field: str
) -> tuple[float | None, str]:
    """Describe a failed measurement without copying its value or the error text."""
    if row.get("error") is not None:
        return None, "record error"
    data = row.get("scores", {}) if location == "scores" else _context(row)
    if location == "http_observation":
        if location not in data:
            return None, "missing observation"
        data = data[location]
        if not isinstance(data, dict) or data.get("id") != row["id"]:
            return None, "unmatched observation"
    if field not in data:
        return None, "missing"
    raw = data[field]
    if raw is None:
        return None, "null"
    if isinstance(raw, bool) or not isinstance(raw, (float, int)):
        return None, "not numeric"
    value = finite_float(raw)
    if value is None:
        return None, "outside finite range"
    return (None, "negative") if value < 0 else (value, "")


def _provenance_problem(
    a: dict[str, Any], b: dict[str, Any], key: str, units: tuple[str, ...]
) -> str:
    for side, run in (("baseline", a), ("candidate", b)):
        source = run.get("score_provenance", {}).get(key)
        if not source:
            return f"Missing {side} declaration."
        if source["kind"] != "measurement":
            return f"The {side} field is not a measurement."
        if source["unit"].lower() not in units:
            return f"Incompatible {side} unit."
    return "Measurement declarations differ."


def _can_use_milliseconds(before: float, after: float) -> bool:
    """Keep the existing scale bound and never turn unequal seconds into a tie."""
    return max(before, after) < 1e300 and (
        before == after or before * 1000 != after * 1000
    )


def _measurement_sources(
    a: dict[str, Any], b: dict[str, Any], *, explain_gaps: bool
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Prefer declared scores, then HTTP observations, then context fields."""
    sources: list[tuple[str, str]] = []
    gaps: dict[str, str] = {}
    for key, (_, _, units) in _FIELDS.items():
        p = a.get("score_provenance", {}).get(key)
        if (
            p
            and p == b.get("score_provenance", {}).get(key)
            and p["kind"] == "measurement"
            and p["unit"].lower() in units
        ):
            sources.append(("scores", key))
        elif explain_gaps and (p or key in b.get("score_provenance", {})):
            gaps[_FIELDS[key][0]] = (
                f"scores.{key} · {_provenance_problem(a, b, key, units)} Check that both runs declare the same measurement source and unit."
            )
    keys = {
        key
        for run in (a, b)
        for row in run["records"]
        for key in _context(row)
        if key in _FIELDS or key == "http_observation"
    }
    if "http_observation" in keys:
        sources.append(("http_observation", "elapsed_seconds"))
    sources.extend(("context", key) for key in _FIELDS if key in keys)
    return sources, gaps


def _measurement_pairs(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    location: str,
    field: str,
) -> tuple[list[tuple[float, float]], list[MeasurementIssue]]:
    """Match the same path for each pair, retaining issues in case and side order."""
    pairs = []
    issues = []
    path = f"{location}.{field}"
    for key, row in left.items():
        x, reason_a = _measurement(row, location, field)
        y, reason_b = _measurement(right[key], location, field)
        if x is not None and y is not None:
            pairs.append((x, y))
        if reason_a:
            issues.append(MeasurementIssue(key, "baseline", path, reason_a))
        if reason_b:
            issues.append(MeasurementIssue(key, "candidate", path, reason_b))
    return pairs, issues


def measured_resources(
    a: dict[str, Any], b: dict[str, Any], *, explain_gaps: bool = False
) -> tuple[Resource, ...]:
    left, right = ({row["id"]: row for row in run["records"]} for run in (a, b))
    if (
        not left
        or left.keys() != right.keys()
        or any(len(run["records"]) != len(left) for run in (a, b))
    ):
        return ()
    sources, gaps = _measurement_sources(a, b, explain_gaps=explain_gaps)
    rows: dict[str, Resource] = {}
    for location, field in sources:
        name, unit, _ = _FIELDS[field]
        if name in rows and rows[name].change != "Unavailable":
            continue

        pairs, issues = _measurement_pairs(left, right, location, field)
        if len(issues) == 2 * len(left) and not explain_gaps:
            continue
        n = len(pairs)
        source = f"{location}.{field} · {n:,}/{len(left):,} pairs"
        if issues:
            missing_a = sum(issue.side == "baseline" for issue in issues)
            missing_b = len(issues) - missing_a
            source += f" · Missing or invalid on {missing_a:,} baseline and {missing_b:,} candidate records."
            if name in rows:
                prior = rows[name]
                source = prior.source + " " + source
                issues = [*prior.issues, *issues]
            rows[name] = Resource(
                name,
                "—",
                "—",
                "Unavailable",
                source,
                key=field if location == "scores" else "",
                issues=tuple(issues),
            )
            continue
        # Per-case means. Denominators must agree with the whole schedule.
        try:
            av, bv = (math.fsum(col) / n for col in zip(*pairs, strict=True))
        except OverflowError:
            if explain_gaps:
                gaps[name] = (
                    f"{source} · The total exceeds the numeric range. Inspect the recorded units."
                )
            continue
        tail = None
        if name == "Latency" and any(pair != pairs[0] for pair in pairs):
            # Nearest rank on each side can select two different cases.
            rank = n - n // 20
            pa, pb = (sorted(col)[rank - 1] for col in zip(*pairs, strict=True))
            tail = (pa, pb)
        scale = 1
        if (
            unit == "s"
            and _can_use_milliseconds(av, bv)
            and (tail is None or _can_use_milliseconds(*tail))
            and all(_can_use_milliseconds(x, y) for x, y in pairs)
        ):
            scale, unit = 1000, "ms"
        changes = {k: (y - x) * scale for k, (x, y) in zip(left, pairs, strict=True)}
        # Use unrounded means and directions, counting ties in the denominator.
        reversal = name == "Latency" and (
            (bv < av and 2 * sum(d > 0 for d in changes.values()) > n)
            or (bv > av and 2 * sum(d < 0 for d in changes.values()) > n)
        )
        rows[name] = _row(
            name, unit, av * scale, bv * scale, "Mean · " + source
        )._replace(
            key=field if location == "scores" else "",
            paired=distribution(changes, unit, latency=name == "Latency"),
            latency_changes=changes if name == "Latency" else None,
            timing_reversal=reversal,
        )
        if tail is not None:
            rows["P95 latency"] = _row(
                "P95 latency",
                unit,
                tail[0] * scale,
                tail[1] * scale,
                "Nearest rank · " + source,
            )
    for name, reason in gaps.items():
        rows.setdefault(name, Resource(name, "—", "—", "Unavailable", reason))
    return tuple(rows.values())


def observed_resources(observations: list[dict[str, Any]]) -> tuple[Resource, ...]:
    grouped: dict[tuple[str, str], dict[str, list[float | None]]] = {}
    for item in observations:
        # Configured limits can use the same units as measured usage.
        if item["kind"] not in {
            "resources",
            "resource_usage",
            "performance",
            "measurement",
            "latency",
            "memory",
        }:
            continue
        if item["scope"] in ("baseline", "subject"):
            for key in item["payload"].keys() & _FIELDS.keys():
                sides = grouped.setdefault(
                    (item["kind"], key), {"baseline": [], "subject": []}
                )
                sides[item["scope"]].append(_value(item["payload"][key]))
    rows = []
    for (kind, field), sides in sorted(grouped.items()):
        name, unit, _ = _FIELDS[field]
        a, b = sides["baseline"], sides["subject"]
        if len(a) == len(b) == 1 and a[0] is not None and b[0] is not None:
            rows.append(
                _row(name, unit, a[0], b[0], f"Run observation · {kind}.{field}")
            )
        else:
            rows.append(
                Resource(
                    name,
                    "—",
                    "—",
                    "Unavailable",
                    f"Unpaired or ambiguous · {kind}.{field} · "
                    + ", ".join(
                        f"{side} {len(samples)} observations"
                        if len(samples) != 1
                        else f"{side} invalid"
                        for side, samples in (("baseline", a), ("candidate", b))
                        if len(samples) != 1 or samples[0] is None
                    ),
                )
            )
    return tuple(rows)


def missing_resources(rows: tuple[Resource, ...]) -> str:
    missing = [
        name
        for name in ("Latency", "Memory")
        if not any(r.name.lower().split()[-1] == name.lower() for r in rows)
    ]
    return (
        "No comparable measurements for " + ", ".join(missing).lower() + "."
        if missing
        else ""
    )

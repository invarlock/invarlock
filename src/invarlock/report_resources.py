"""Compare timing, memory and output length across retained measurements."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

from invarlock._numeric import finite_float
from invarlock.report_distributions import Distribution, distribution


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
    before, after = f"{a:.5g}", f"{b:.5g}"
    if before == after and a != b:
        before, after = str(a), str(b)
    return Resource(
        name,
        f"{before} {unit}",
        f"{after} {unit}",
        change,
        source,
    )


def _context(row: dict[str, Any]) -> dict[str, Any]:
    context = row.get("context")
    return context if isinstance(context, dict) else {}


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
    # Match the exact same measurement path across every retained pair.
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
                f"scores.{key} · Check that both runs declare the same measurement source and unit."
            )
    sources.append(("http_observation", "elapsed_seconds"))
    keys = {
        key
        for records in (left, right)
        for row in records.values()
        for key in _context(row)
        if key in _FIELDS
    }
    sources.extend(("context", key) for key in _FIELDS if key in keys)
    rows: dict[str, Resource] = {}
    for location, field in sources:
        name, unit, _ = _FIELDS[field]
        if name in rows and rows[name].change != "Unavailable":
            continue

        def read(
            row: dict[str, Any], location: str = location, field: str = field
        ) -> float | None:
            if row.get("error") is not None:
                return None
            data = row["scores"] if location == "scores" else _context(row)
            if location == "http_observation":
                data = data.get(location)
                if not isinstance(data, dict) or data.get("id") != row["id"]:
                    return None
            return _value(data.get(field))

        values = [(read(row), read(right[key])) for key, row in left.items()]
        if not any(x is not None or y is not None for x, y in values):
            if explain_gaps and (
                location != "http_observation"
                or any(
                    location in _context(row)
                    for records in (left, right)
                    for row in records.values()
                )
            ):
                gaps[name] = (
                    f"{location}.{field} · No usable measurements. Check errors, case IDs and finite nonnegative values."
                )
            continue
        pairs = [(x, y) for x, y in values if x is not None and y is not None]
        n = len(pairs)
        source = f"{location}.{field} · {n:,}/{len(values):,} pairs"
        if n != len(values):
            missing_a = sum(x is None for x, _ in values)
            missing_b = sum(y is None for _, y in values)
            source += f" · Missing or invalid on {missing_a:,} baseline and {missing_b:,} candidate records. Check errors, units and the recorded field on both sides."
            rows.setdefault(name, Resource(name, "—", "—", "Unavailable", source))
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
        scale = 1
        if unit == "s" and max(max(pair) for pair in pairs) < 1e300:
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
            unit=unit,
        )
        if name == "Latency" and any(pair != pairs[0] for pair in pairs):
            # Nearest rank on each side, with no distributional assumptions.
            rank = n - n // 20
            pa, pb = (sorted(col)[rank - 1] * scale for col in zip(*pairs, strict=True))
            rows["P95 latency"] = _row(
                "P95 latency", unit, pa, pb, "Nearest rank · " + source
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
                    f"Unpaired or ambiguous · {kind}.{field}",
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

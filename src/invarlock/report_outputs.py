"""Compare outputs without embedding original values or field names in reports."""

from __future__ import annotations

from collections import Counter
from typing import Any, NamedTuple

from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.report_distributions import percentages


class OutputDiff(NamedTuple):
    before: str
    after: str
    edits: tuple[tuple[str, str, str], ...]


def _kind(value: Any) -> str:
    def describe(kind: str, unit: str) -> str:
        n = len(value)
        return f"{kind} · {n:,} {unit}" + ("" if n == 1 else "s")

    if isinstance(value, str):
        return describe("text", "character")
    if isinstance(value, list):
        return describe("array", "item")
    if isinstance(value, dict):
        return describe("object", "field")
    if isinstance(value, bool):
        return "boolean"
    return "null" if value is None else "number"


def _text_edit(a: str, b: str) -> tuple[str, str, str]:
    """Trim the common prefix and suffix, keeping insertions distinguishable."""
    start = 0
    end = min(len(a), len(b))
    while start < end and a[start] == b[start]:
        start += 1
    suffix = 0
    while suffix < end - start and a[-1 - suffix] == b[-1 - suffix]:
        suffix += 1

    def span(text: str) -> str:
        stop = len(text) - suffix
        if start == stop:
            return "No text"
        if start + 1 == stop:
            return f"Character {stop:,}"
        return f"Characters {start + 1:,}–{stop:,}"

    return "Changed span", span(a), span(b)


def compare_outputs(
    outputs: dict[str, tuple[Any, Any]],
) -> dict[str, OutputDiff]:
    """Assign local aliases in stable order. Only derived descriptions escape."""
    answers: dict[bytes, str] = {}
    fields: dict[str, str] = {}
    changes = {}
    absent = object()

    def alias(value: Any) -> str:
        return answers.setdefault(
            canonical_json_bytes(value), f"Answer {len(answers) + 1}"
        )

    def edits(left: Any, right: Any, path: str, depth: int) -> None:
        if len(rows) > 4:
            return
        if left is absent:
            rows.append((path + " added", "Absent", _kind(right)))
        elif right is absent:
            rows.append((path + " removed", _kind(left), "Absent"))
        elif canonical_json_bytes(left) == canonical_json_bytes(right):
            return
        elif depth < 4 and isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(left.keys() | right.keys()):
                field = fields.setdefault(key, f"Field {len(fields) + 1}")
                edits(
                    left.get(key, absent),
                    right.get(key, absent),
                    f"{path} / {field}" if path else field,
                    depth + 1,
                )
                if len(rows) > 4:
                    break
        elif depth < 4 and isinstance(left, list) and isinstance(right, list):
            for i in range(max(len(left), len(right))):
                edits(
                    left[i] if i < len(left) else absent,
                    right[i] if i < len(right) else absent,
                    f"{path} / Item {i + 1}" if path else f"Item {i + 1}",
                    depth + 1,
                )
                if len(rows) > 4:
                    break
        elif isinstance(left, str) and isinstance(right, str):
            label, a, b = _text_edit(left, right)
            rows.append((f"{path} · {label}" if path else label, a, b))
        else:
            rows.append(((path or "Value") + " changed", _kind(left), _kind(right)))

    for key in sorted(outputs):
        a, b = outputs[key]
        before, after = alias(a), alias(b)
        if before == after:
            continue
        rows: list[tuple[str, str, str]] = []
        edits(a, b, "", 0)
        if len(rows) > 4:
            rows[4] = ("More changes", "…", "…")
        changes[key] = OutputDiff(before, after, tuple(rows))
    return changes


def repeated_changes(
    ids: list[str], changes: dict[str, OutputDiff], *, scored: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Summarize changed answers within a single outcome, with its full denominator."""
    counts = Counter(changes[k].after for k in ids if k in changes)
    if not counts:
        return (), ()
    target, n = counts.most_common(1)[0]
    category = "regressions" if scored else "changed cases"
    findings = []
    examples = []
    if n >= 2:
        (share,) = percentages(n / len(ids))
        findings.append(
            f"{n:,} of {len(ids):,} {category} ({share}) switched to the same answer · {target}."
        )
        examples.append(
            next(k for k in ids if k in changes and changes[k].after == target)
        )
    pairs = Counter((changes[k].before, changes[k].after) for k in ids if k in changes)
    (a, b), count = pairs.most_common(1)[0]
    if count >= 2:
        findings.append(
            f"Most frequent transition · {a} → {b} in {count:,} {category}."
        )
        # Prefer one case illustrating both findings. Otherwise keep the
        # destination example first, in the same order as the findings.
        if b == target:
            examples.clear()
        examples.append(
            next(k for k in ids if k in changes and changes[k][:2] == (a, b))
        )
    return tuple(findings), tuple(examples)

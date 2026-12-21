"""Compare outputs without embedding original values or field names in reports."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from itertools import islice, zip_longest
from typing import Any, NamedTuple

from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.report_distributions import percentages

_Edit = tuple[str, str, str]
_ABSENT = object()


class OutputDiff(NamedTuple):
    before: str
    after: str
    edits: tuple[_Edit, ...]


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


def _text_edit(a: str, b: str) -> _Edit:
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


def _edits(
    left: Any,
    right: Any,
    fields: dict[str, str],
    path: str = "",
    depth: int = 0,
) -> Iterator[_Edit]:
    """Walk paired containers in display order, sharing field aliases across cases."""
    prefix = path + " / " if path else ""
    if left is _ABSENT:
        yield path + " added", "Absent", _kind(right)
    elif right is _ABSENT:
        yield path + " removed", _kind(left), "Absent"
    elif canonical_json_bytes(left) == canonical_json_bytes(right):
        return
    elif depth < 4 and isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            field = fields.setdefault(key, f"Field {len(fields) + 1}")
            yield from _edits(
                left.get(key, _ABSENT),
                right.get(key, _ABSENT),
                fields,
                prefix + field,
                depth + 1,
            )
    elif depth < 4 and isinstance(left, list) and isinstance(right, list):
        pairs = zip_longest(left, right, fillvalue=_ABSENT)
        for i, (a, b) in enumerate(pairs, 1):
            yield from _edits(a, b, fields, f"{prefix}Item {i}", depth + 1)
    elif isinstance(left, str) and isinstance(right, str):
        label, a, b = _text_edit(left, right)
        yield f"{path} · {label}" if path else label, a, b
    else:
        yield (path or "Value") + " changed", _kind(left), _kind(right)


def compare_outputs(
    outputs: dict[str, tuple[Any, Any]],
) -> dict[str, OutputDiff]:
    """Assign local aliases in stable order. Only derived descriptions escape."""
    answers: dict[bytes, str] = {}
    fields: dict[str, str] = {}
    changes = {}

    def alias(value: Any) -> str:
        return answers.setdefault(
            canonical_json_bytes(value), f"Answer {len(answers) + 1}"
        )

    for key in sorted(outputs):
        a, b = outputs[key]
        before, after = alias(a), alias(b)
        if before == after:
            continue
        # Stop at the first omitted edit so hidden fields consume no more aliases.
        rows = list(islice(_edits(a, b, fields), 5))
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

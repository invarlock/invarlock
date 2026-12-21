"""Pair displayed fields and describe the comparison without inferring missing values."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .views import ReportView


@dataclass(frozen=True)
class _ComparisonContext:
    rows: tuple[tuple[str, str, str, bool], ...]
    matching: tuple[tuple[str, str], ...]
    additional: tuple[tuple[str, str], ...]

    def field_sections(self) -> Iterator[tuple[str, str, tuple[tuple[str, str], ...]]]:
        if self.matching:
            yield "Matching displayed fields", _MATCHING_CONTEXT_NOTE, self.matching
        if self.additional:
            yield "Additional fields", "", self.additional


def _comparison_view(view: ReportView) -> _ComparisonContext:
    """Align unambiguous sides and compare displayed text, not hidden full values."""
    side_names = {"Baseline": "Baseline", "Subject": "Subject", "Candidate": "Subject"}
    grouped: dict[str, list[tuple[str, str, str]]] = {}
    shared = []
    matching = []
    for label, value in view.context:
        side, separator, name = label.partition(" ")
        if separator and name and side in side_names:
            grouped.setdefault(name, []).append((label, side_names[side], value))
        else:
            shared.append((label, value))
    paired = {}
    for name, entries in grouped.items():
        if len(entries) == 2 and {side for _, side, _ in entries} == {
            "Baseline",
            "Subject",
        }:
            paired[name] = {side: value for _, side, value in entries}
        else:
            # Repeated fields and competing Subject/Candidate labels cannot be
            # resolved by choosing whichever appeared first or last.
            shared.extend((label, value) for label, _, value in entries)
    rows = []
    subject_entries = []
    for label, value in view.subjects:
        side, _, name = label.partition(" ")
        subject_entries.append((side_names.get(side, side), name, value))
    unambiguous_subjects = (
        len(subject_entries) == 2
        and {side for side, _, _ in subject_entries} == {"Baseline", "Subject"}
        and len({name for _, name, _ in subject_entries}) == 1
    )
    subjects = (
        {side: value for side, _, value in subject_entries}
        if unambiguous_subjects
        else {}
    )
    subject_field = subject_entries[0][1] if unambiguous_subjects else ""
    if unambiguous_subjects and not subject_field:
        for field_name in ("Recorded model ID", "Recorded model key", "Recorded run"):
            prefix = field_name + ": "
            if all(
                value.startswith(prefix) and value[len(prefix) :]
                for value in subjects.values()
            ):
                subject_field = field_name
                subjects = {
                    side: value[len(prefix) :] for side, value in subjects.items()
                }
                break
    observed = paired.get("observed model", {})
    deployment = paired.get("deployment", {})
    represented = (
        unambiguous_subjects
        and not subject_field
        and all(
            side in observed
            and side in deployment
            and subjects.get(side)
            == f"Observed model: {observed[side]} · Deployment: {deployment[side]}"
            for side in ("Baseline", "Subject")
        )
    )
    if represented:
        # The complete displayed subject labels are already represented by rows.
        paired = {"observed model": paired["observed model"], **paired}
    elif unambiguous_subjects:
        rows.append(
            (
                subject_field[:1].upper() + subject_field[1:]
                if subject_field
                else "Subject identity",
                subjects["Baseline"],
                subjects["Subject"],
                subjects["Baseline"] != subjects["Subject"],
            )
        )
    else:
        shared.extend(view.subjects)
    for name, sides in paired.items():
        if sides["Baseline"] == sides["Subject"]:
            matching.append((name[:1].upper() + name[1:], sides["Baseline"]))
        else:
            rows.append(
                (name[:1].upper() + name[1:], sides["Baseline"], sides["Subject"], True)
            )
    return _ComparisonContext(tuple(rows), tuple(matching), tuple(shared))


_MATCHING_CONTEXT_NOTE = (
    "Matching previews do not establish equality of the complete retained fields."
)


def comparison_label(view: ReportView) -> str:
    """Only promote already displayed, unambiguous identity and configuration fields."""
    context = _comparison_view(view)

    def short(value: str) -> str:
        value = " ".join(value.split())
        return value if len(value) <= 58 else value[:24] + "…" + value[-28:]

    parts = []
    rows = {name: (a, b, diff) for name, a, b, diff in context.rows}
    for label in (
        "Observed model",
        "Recorded model ID",
        "Recorded model key",
        "Model ID",
        "Recorded run",
        "Artifact",
        "Subject identity",
    ):
        if label in rows:
            a, b, different = rows[label]
            parts.append(
                f"{short(a)} → {short(b)}" if different else f"{short(a)} · both sides"
            )
            break
    for name in ("Workflow", "Task", "Dataset"):
        parts.extend(
            short(v)
            for k, v in (*context.matching, *context.additional)
            if k == name and not v.startswith(("Unavailable", "schedule/"))
        )
    # Prefer the settings that define what ran. Only use already-displayed
    # pairs, and never make a comparison between ambiguous or hidden values.
    skip = {
        "Observation window",
        "Recorded run",
        "Model ID",
        "Recorded model key",
        "Subject identity",
        "Recorded model ID",
        "Artifact",
        "Observed model",
    }
    priority = (
        "configuration",
        "quantization",
        "precision",
        "prompt",
        "role",
        "runtime",
        "deployment",
    )
    changes = [(k, a, b) for k, a, b, diff in context.rows if diff and k not in skip]

    def rank(item: tuple[str, str, str]) -> int:
        return next(
            (i for i, term in enumerate(priority) if term in item[0].lower()),
            len(priority),
        )

    for name, before, after in sorted(changes, key=rank)[:2]:
        a, b = short(before), short(after)
        if a == b:
            parts.append(f"Changed {short(name).lower()} (see recorded context)")
        else:
            if "→" in a or "→" in b:
                a, b = f"“{a}”", f"“{b}”"
            parts.append(f"{short(name)} {a} → {b}")
    if len(changes) > 2:
        parts.append(f"+{len(changes) - 2} more in recorded context")
    return " · ".join(parts)

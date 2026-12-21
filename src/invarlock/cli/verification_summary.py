"""Local GitHub Actions summaries for the recipient verification command."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import Any

from invarlock.evidence_verification import _require_outside_evidence

_FAMILIES = {
    "captured": ("Captured comparison", "pack_manifest_digest"),
    "judge": ("Judge evaluation", "envelope_sha256"),
    "evidence_set": ("Evidence set", "index_sha256"),
}
_CHECKS = {
    "Complete paired results",
    "Included pair count",
    "Allowed change",
    "Maximum NLL ratio",
    "Interval width",
    "Score and uncertainty",
    "Subject score bound",
    "Subject score bound interval width",
    "Subject minimum",
    "Subject maximum",
    "Schedule completeness",
    "Independent units",
    "Paired score change interval width",
    "Paired score change",
}
# Metric names, scope labels, units and errors can all come from submitted data.
# Only format known numeric expressions and fixed check labels for a shared log.
_DECIMAL = r"[+−-]?\d[\d,]*(?:\.\d+)?(?:[eE][+\-]?\d+)?"
_VALUE = re.compile(
    rf"(?:[<>]=? )?{_DECIMAL}"
    r"(?:%| (?:pp|score|ms|milliseconds|s|seconds|tokens|bytes|MiB|MB|nats/byte|nats / byte|ratio|of [\d,]+))?"
    r"|Unavailable|Not evaluated|Complete results and sufficient count|All included pairs"
    r"|\d+/\d+ completed trials|\d+ complete / \d+ scheduled|at least \d+ complete independent units?"
    rf"|(?:interval width <=|lower >=|upper <=) {_DECIMAL}"
    rf"|mean {_DECIMAL}; lower {_DECIMAL}; upper {_DECIMAL}",
    re.ASCII,
)


def _value(value: str) -> str:
    # Keep the applicable threshold and bounds from a judge check.
    value = (
        value.partition("; adverse if ")[0]
        .removesuffix(" (required)")
        .removesuffix(" (advisory)")
    )
    value = (
        value.partition("; incomplete planned schedule")[0]
        .removesuffix("; adverse")
        .removesuffix("; inconclusive")
    )
    return (
        f"`{value.replace('; ', ' · ')}`"
        if len(value) <= 120 and _VALUE.fullmatch(value)
        else "see report"
    )


def _details(evidence: Path, kind: str, digest: str, decision: str) -> list[str]:
    from invarlock.evidence_reporting import render_evidence

    report = render_evidence(evidence)
    view = report._terminal_view
    if (
        report.kind != kind
        or report.pack_manifest_digest != digest
        or not view
        or view.decision != decision
    ):
        return [
            "Evidence or decision differs from verification. Repeat independent verification."
        ]
    lines = []
    for i, m in enumerate(view.metrics[:6], 1):
        label = {
            "accuracy": "Accuracy",
            "rubric": "Judge rating",
            "loss": "Reference NLL",
        }.get(m.scores.kind if m.scores else "", "Comparison")
        if m.baseline == m.candidate == m.change == "Unavailable":
            values_line = "Baseline, candidate and change unavailable"
        else:
            values_line = f"Baseline {_value(m.baseline)} → Candidate {_value(m.candidate)} · Change {_value(m.change)}"
        lines.append(f"- Result {i} · {label} · {values_line}")
        for c in m.checks:
            if c.passed is not True:
                check = c.name if c.name in _CHECKS else "requirement"
                values = (_value(c.observed), _value(c.required))
                observed = "Upper bound" if check == "Maximum NLL ratio" else "Observed"
                extra = (
                    f" · {observed} {values[0]} · Required {values[1]}"
                    if "see report" not in values
                    else ""
                )
                lines.append(f"  - Unmet or unresolved {check}{extra}")
    if len(view.metrics) > 6:
        lines.append(
            f"- {len(view.metrics) - 6} additional results in the local report."
        )
    return lines


def _summary(evidence: Path, kind: str, data: dict[str, Any]) -> str:
    title, field = _FAMILIES[kind]
    captured = kind == "captured"
    integrity = data.get("integrity_ok" if captured else "authenticated") is True
    replay = (
        data.get("replay_status") == "completed"
        if captured
        else data.get("replayed") is True
    )
    decision = data.get("decision") or ""
    complete = (
        integrity
        and replay
        and (captured or data.get("verified") is True)
        and decision in ("pass", "regression", "insufficient_evidence")
    )
    accepted = (
        complete
        and decision == "pass"
        and data.get("ok") is True
        and (captured or data.get("accepted") is True)
    )
    lines = [
        f"### InvarLock · {title}",
        "",
        " · ".join(
            [
                "Integrity verified" if integrity else "Integrity unverified",
                "Replay complete" if replay else "Replay incomplete",
                "Policy " + decision.replace("_", " ")
                if complete
                else "Policy unavailable",
                "**Accepted**" if accepted else "**Not accepted**",
            ]
        ),
        "",
    ]
    if complete:
        try:
            lines.extend(_details(evidence, kind, data[field], decision))
        except (OSError, ValueError, RuntimeError, KeyError):
            lines.append("Report details unavailable. Inspect the verifier result.")
        lines.append("")
    if not complete:
        lines.append(
            "Check the independent trust inputs and verification output before retrying."
        )
    elif accepted:
        lines.append(
            "Keep the verification result and confirm the intended use before release."
        )
    elif decision == "pass":
        lines.append("Check the recipient policy and whether this result is advisory.")
    elif decision == "insufficient_evidence":
        lines.append(
            "Review missing pairs, independent units and interval requirements in the local report."
        )
    else:
        lines.append(
            "Inspect the unmet requirements and affected cases in the local report."
        )
    return "\n".join(lines) + "\n"


def append_job_summary(evidence: Path, data: dict[str, Any], *, captured: bool) -> None:
    """Best effort only. The runner owns the file and verification owns the exit code."""
    destination = os.environ.get("GITHUB_STEP_SUMMARY")
    kind = "captured" if captured else data.get("kind")
    if (
        not destination
        or os.environ.get("GITHUB_ACTIONS") != "true"
        or kind not in _FAMILIES
    ):
        return
    try:
        path = Path(destination)
        if path.parent.name != "_runner_file_commands" or not path.name.startswith(
            "step_summary_"
        ):
            return
        _require_outside_evidence(evidence, path, label="job summary")
        if path.is_symlink() or not path.is_file():
            return
        body = _summary(evidence, kind, data)
        flags = (
            os.O_WRONLY
            | os.O_APPEND
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        with os.fdopen(os.open(path, flags), "a", encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                stream.write("\n" + body)
    except Exception:
        # A presentation failure cannot change a verification or suppress its receipt.
        return

"""Local navigation for the report, decision brief and recipient guide."""

from __future__ import annotations

import re

from .formatting import escape
from .views import ReportView


def _handoff_links(
    view: ReportView,
    *,
    markdown: bool = False,
    omit: tuple[str, ...] = (),
    current: str = "",
) -> str:
    links = []
    for label, target in view.handoff_links:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", target):
            raise ValueError("handoff links must name local package files")
        if target in omit:
            continue
        active = ' aria-current="page"' if target == current else ""
        links.append(
            f"[{escape(label)}]({target})"
            if markdown
            else f'<a href="{target}"{active}>{escape(label)}</a>'
        )
    return (" · " if markdown else "").join(links)


def _review_navigation(view: ReportView, current: str) -> str:
    links = _handoff_links(view, omit=("verification.receipt.json",), current=current)
    return (
        f'<nav class="views" aria-label="Review views">{links}</nav>' if links else ""
    )


def _handoff_footer(view: ReportView) -> str:
    if not view.handoff_links:
        return ""
    return (
        '<nav class="review-footer" aria-label="Review shortcuts">'
        '<a href="#top">Back to top</a>'
        '<a href="brief.html">Decision brief</a>'
        '<a href="technical-report.html">Technical appendix</a>'
        '<a href="verification.html">Recipient guide</a></nav>'
    )


_MISSING_RECORD = "Not supplied with this view"


def _record_link(source: str) -> str:
    """Only renderer-owned relative record paths become navigation."""
    from pathlib import PurePosixPath

    file = source.split("#", 1)[0]
    if (
        not file.startswith("evidence/")
        or not file
        or ":" in file
        or "\\" in file
        or file.startswith("/")
        or ".." in PurePosixPath(file).parts
    ):
        return escape(source or _MISSING_RECORD)
    return f'<a href="{escape(file)}">{escape(source)}</a>'

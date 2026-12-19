"""Optional browser checks of report navigation, reflow and offline presentation.

Set INVARLOCK_REPORT_PLAYWRIGHT_MODULE to an installed Playwright Node module.
The fixture deliberately uses synthetic stress labels, not real evaluation data.
"""

import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from invarlock.record_reporting import _view
from invarlock.report_insights import review_cases, scored_case
from invarlock.report_presentation import render_html
from tests._evaluation_support import write_snapshot
from tests.reporting.test_case_diagnostics import changed_pack
from tests.reporting.test_report_experience import evidence, pack_json

pytestmark = pytest.mark.manual


def test_keyboard_narrow_spacing_contrast_and_offline_report(tmp_path):
    module = os.environ.get("INVARLOCK_REPORT_PLAYWRIGHT_MODULE")
    if not module:
        pytest.skip("Set the report browser module path for this check")
    pack = evidence()
    original = _view(pack_json(pack, "report"), pack)
    cases = review_cases(
        [scored_case(f"stress-{i:02}", 1, 0 if i < 22 else 2, True) for i in range(40)],
        metadata={
            f"stress-{i:02}": {"category": "rare" if i < 15 else "other"}
            for i in range(40)
        },
    )
    metrics = tuple(
        replace(
            original.metrics[0],
            cases=cases,
            name=("layout-stress-" + "x" * 180) if i == 2 else f"metric_{i}",
            scope="Synthetic scope " + "long-identifier-" * 12,
            decision=("pass", "regression", "insufficient_evidence")[i],
            evidence_source=f"synthetic-layout-only/{'long-source/' * 12}result.json#/metrics/{i}",
        )
        for i in range(3)
    )
    view = replace(
        original,
        title="Synthetic layout fixture: not evaluation evidence",
        decision="insufficient_evidence",
        summary="Synthetic presentation stress test with three metric groups.",
        metrics=metrics,
    )
    html = tmp_path / "stress.html"
    html.write_text(render_html(view))
    # Exercise a fifth metric beyond both former HTML limits, including a late
    # measurement gap that is outside the static preview.
    from invarlock.report_resources import MeasurementIssue, Resource

    resources = (
        Resource(
            "Latency",
            "—",
            "—",
            "Unavailable",
            "Missing sample",
            issues=(
                MeasurementIssue(
                    "item-05001", "candidate", "context.latency_ms", "missing"
                ),
            ),
        ),
    )
    large_cases = review_cases(
        [scored_case(f"item-{i:05}", 1, 1, True) for i in range(5002)],
        resources=resources,
        limit=4000,
    )
    large = tmp_path / "large.html"
    large.write_text(
        render_html(
            replace(
                original,
                metrics=tuple(
                    replace(original.metrics[0], name=f"metric_{i}", cases=large_cases)
                    for i in range(5)
                ),
                resources=resources,
            )
        )
    )
    source = changed_pack()
    write_snapshot(tmp_path / "evidence", source)
    comparison = tmp_path / "comparison.html"
    comparison.write_text(render_html(_view(pack_json(source, "report"), source)))
    result = subprocess.run(
        [
            "node",
            str(Path(__file__).with_name("report_browser_access.cjs")),
            module,
            html.as_uri(),
            str(tmp_path / "access.png"),
            comparison.as_uri(),
            str(tmp_path / "evidence" / "records"),
            large.as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

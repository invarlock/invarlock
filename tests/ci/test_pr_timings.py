"""CI feedback times require complete successes across the whole PR."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from scripts.ci import pr_timings as timings

REPO = "https://github.com/example/project"


def head(index, seconds):
    start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=index)
    return [
        {
            "name": name,
            "head_sha": str(index),
            "id": index * 10 + offset,
            "status": "completed",
            "conclusion": "success",
            "run_attempt": 1,
            "created_at": start.isoformat(),
            "updated_at": (start + timedelta(seconds=seconds)).isoformat(),
        }
        for offset, name in enumerate(sorted(timings.EXPECTED))
    ]


def test_nearest_rank_budget_boundaries_and_recent_heads():
    rows = [
        run
        for i, seconds in enumerate([999] + [180] * 95 + [300] * 4 + [301])
        for run in head(i, seconds)
    ]
    summary = timings.summarize(rows, REPO)
    assert "| 100 | 180s | 180s | 301s | 95 | 1 |" in summary
    assert "999" not in summary
    assert "preliminary" not in summary
    assert "target was exceeded" not in summary
    assert summary.count("/actions/runs/") == 1


def test_all_workflows_including_optional_and_original_start_of_retry(tmp_path, capsys):
    runs = head(1, 120)
    failed = dict(runs[0], id=900, name="untrusted <title>", conclusion="failure")
    retried = dict(
        failed,
        conclusion="success",
        run_attempt=2,
        updated_at="2026-01-01T00:06:01+00:00",
    )
    paths = []
    for i, page in enumerate([[retried, *runs], [failed, *runs], head(2, 180)]):
        path = tmp_path / str(i)
        path.write_text(json.dumps(page))
        paths.append(str(path))
    timings.main(["--repository-url", REPO, *paths])
    output = capsys.readouterr()
    assert "::warning::PR feedback p95 reached 301s" in output.err
    assert "::warning::PR feedback exceeded 300s on 1 of 2" in output.err
    summary = output.out
    assert "2 successful** (1 retried)" in summary
    assert "| 2 | 240.5s | 301s | 301s | 1 | 1 |" in summary
    assert f"({REPO}/actions/runs/900)" in summary
    assert "target was exceeded" in summary and "preliminary" in summary
    assert "untrusted" not in summary


def test_incomplete_failed_and_nonterminal_heads_never_count_as_fast():
    cancelled, failed, pending, partial = (head(i, 1) for i in range(4))
    cancelled[0].update(conclusion="cancelled")
    cancelled[1].update(conclusion="failure")
    failed[0].update(conclusion="failure")
    pending[0].update(status="queued", conclusion=None)
    release = head(4, 600)
    release.append(dict(release[0], id=999, name="Main branch guard"))
    summary = timings.summarize(
        cancelled + failed + pending + partial[:-1] + release, REPO
    )
    assert "1 main-branch heads excluded" in summary
    assert "0 successful" in summary
    assert "1 pending, 1 cancelled, 1 unsuccessful, 1 missing workflows" in summary
    assert "p95" not in summary
    assert "/actions/runs/" not in timings.summarize(head(0, 300), REPO)
    with pytest.raises(ValueError, match="before"):
        timings.summarize(head(1, -1), REPO)


def test_measurement_is_read_only_and_off_the_pull_request_path():
    workflows = Path(".github/workflows")
    config = yaml.safe_load((workflows / "ci-timings.yml").read_text())
    assert config[True] == {
        "push": {"branches": ["staging/next"]},
        "workflow_dispatch": None,
    }
    assert config["permissions"] == {"actions": "read", "contents": "read"}
    assert config["jobs"]["timings"]["steps"][1]["with"]["persist-credentials"] is False
    actual = {
        yaml.safe_load(path.read_text())["name"] for path in workflows.glob("*.yml")
    }
    assert timings.EXPECTED <= actual

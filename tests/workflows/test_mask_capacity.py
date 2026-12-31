"""Budget private reviewer copies separately from journal and package bytes."""

import json

from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.workflows import collect, preflight, storage_requirements
from invarlock.workflows.contracts import digest, encode, read
from tests.workflows.test_criterion_review import panel
from tests.workflows.test_session_boundaries import approve


def test_capacity_matches_materialized_mixed_tasks_at_max_escaping(tmp_path):
    path, trust, key, people = panel(tmp_path, mixed=True)
    plan = read(path)
    plan["limits"]["bytes"] = 1024
    w, other = plan["workflows"]
    w["rating"]["rubric"] = "\0" * 16384
    w["scenarios"][0]["variants"][0]["criteria"] = [
        {
            "id": "c" * 38 + f"{i:02d}",
            "requirement": "雪" * 2048,
            "evidence": "\0" * 4096,
        }
        for i in range(16)
    ]
    other["rating"].update(reviewers=list(people)[:1], repetitions=1, adjudicator=None)
    for side in ("baseline", "subject"):
        script = tmp_path / f"{side}.json"
        answers = {case: ["\0" * 1024] for case in read(script)}
        script.write_bytes(encode(answers))
        plan[side]["artifact"] = digest(answers)
    approve(path, trust, plan)
    projected = storage_requirements(path, trust)["masked_tasks"]
    assert preflight(path, trust)["masked_tasks"] == projected
    for role in ("baseline", "subject", "mask"):
        collect(path, trust, key, tmp_path / "journal", role)
    sizes = [task.stat().st_size for task in tmp_path.glob("tasks-*.json")]
    assert len(sizes) == 3
    assert projected == {
        "files": 3,
        "projected_bytes": sum(sizes),
        "largest_file_bytes": max(sizes),
        "warning": None,
    }


def test_large_repeated_rubric_reports_private_reader_limit(tmp_path):
    path, trust, _, _ = panel(tmp_path)
    plan = read(path)
    workflow = plan["workflows"][0]
    workflow["rating"]["rubric"] = "\0" * 16384
    scenario = workflow["scenarios"][0]
    scenario["variants"][0]["prompt"] = "Summarize."
    workflow["scenarios"] = [dict(scenario, id=f"item-{i}") for i in range(345)]
    approve(path, trust, plan)
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(path),
            "--workflow-trust",
            str(trust),
            "--workflow-stage",
            "storage",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.stdout
    sizing = json.loads(result.stdout)
    assert sizing["storage_warning"] is None
    masked = sizing["masked_tasks"]
    assert masked["largest_file_bytes"] >= 690 * 6 * 16384 > 64 * 1024**2
    assert "64 MiB" in masked["warning"]

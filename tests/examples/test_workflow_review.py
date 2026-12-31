"""Reproduce the example on a local, installed command line."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import preflight


def test_qualified_example(tmp_path):
    from examples.workflow_review.qualify import compare, summarize

    directory = Path(__file__).parents[2] / "examples" / "workflow_review"
    runs = []
    for n in (1, 4):
        path = tmp_path / str(n)
        output = subprocess.check_output(
            [
                sys.executable,
                str(directory / "benchmark.py"),
                str(path),
                "--batch-size",
                str(n),
            ],
            text=True,
        )
        summary = json.loads(output)
        assert summary["sessions"] == 28 and summary["matched"] == 14
        assert summary["stages"]["baseline"]["p95_session_ms"] > 0
        assert summary["stages"]["subject"]["output_tokens"] > 0
        runs.append((path / "evidence", path / "trust.json"))
    first, second = runs
    assert summarize(*first)["synthetic"]
    with pytest.raises(ValueError, match="distinct"):
        compare(*first, *first)
    comparison = compare(*first, *second)
    assert comparison["comparable"] and not comparison["changed"]
    assert comparison["sessions"] == 28
    root = tmp_path / "changed"
    generate(root, reject=True)
    with pytest.raises(ValueError):
        compare(*first, second[0], root / "trust.json")


def test_size_and_selection(tmp_path):
    with pytest.raises(ValueError):
        generate(tmp_path, answer_bytes=90000)
    plan, trust, _ = generate(tmp_path, group=True, full=True)
    assert preflight(plan, trust)["tool_scenarios"] == 146
    plan, trust, _ = generate(
        tmp_path / "tiny",
        selection=["intake"],
        answer_bytes=19600,
        missing=True,
        reject=True,
    )
    assert preflight(plan, trust)["pairs"] == 2
    plan, _, _ = generate(
        tmp_path / "worker", selection=["repair"], function_image="sha256:" + "a" * 64
    )
    assert json.loads(plan.read_bytes())["runner"].startswith("sha256:")
    with pytest.raises(ValueError, match="select software"):
        generate(
            tmp_path / "empty",
            selection=["intake"],
            function_image="sha256:" + "a" * 64,
        )


def test_prepared_controls_do_not_mix_inputs(tmp_path):
    from examples.workflow_review.qualify import compare

    script = Path(__file__).parents[2] / "examples" / "workflow_review" / "benchmark.py"
    runs = []
    for name in ("intake", "actions"):
        source = tmp_path / name
        _, trust, _ = generate(source, selection=[name])
        output = tmp_path / (name + "-control")
        command = [sys.executable, script, output, "--prepared", source]
        info = json.loads(subprocess.check_output(command))
        assert info["synthetic"] and info["sessions"] == 4
        runs.append((output / "evidence", trust))
    with pytest.raises(ValueError, match="different workloads"):
        compare(*runs[0], *runs[1])
    invalid = subprocess.run(
        [sys.executable, script, tmp_path / "conflict", "--prepared", source, "--full"],
        capture_output=True,
    )
    assert invalid.returncode == 2 and b"preapproved" in invalid.stderr


def test_prepared_benchmark_can_measure_without_a_forced_restart(tmp_path):
    script = Path(__file__).parents[2] / "examples" / "workflow_review" / "benchmark.py"
    source, root = tmp_path / "inputs", tmp_path / "run"
    generate(source, selection=["repair"], scenarios=2, batch_size=1)
    command = [sys.executable, script, root, "--uninterrupted"]
    invalid = subprocess.run(command, capture_output=True)
    assert invalid.returncode == 2 and b"requires --prepared" in invalid.stderr
    assert not root.exists()
    summary = json.loads(
        subprocess.check_output(
            [
                *command,
                "--prepared",
                source,
                "--parallel-preflight",
                "--check-workers",
                "2",
                "--single-pass-report",
            ]
        )
    )
    assert summary["synthetic"] and summary["sessions"] == 8
    assert summary["policy_result"] == "pass"
    assert summary["execution"] == {
        "parallel_preflight": True,
        "check_workers": 2,
        "pause_requested": False,
        "single_pass_report": True,
    }
    assert {"pause", "report", "verify"}.isdisjoint(summary["seconds"])
    assert summary["seconds"]["verify-and-report"] > 0
    assert not (root / "pause.json").exists()
    assert (root / "recipient/review.html").stat().st_size > 0
    assert (
        json.loads((root / "recipient/profile.json").read_bytes())
        == json.loads((root / "verify-and-report.json").read_bytes())
        == json.loads((root / "run-publish.json").read_bytes())
    )


@pytest.mark.slow
def test_full_synthetic_session_inventory(tmp_path):
    script = Path(__file__).parents[2] / "examples" / "workflow_review" / "benchmark.py"
    result = json.loads(
        subprocess.check_output(
            [sys.executable, script, tmp_path / "capacity", "--full"]
        )
    )
    assert result["synthetic"] and result["policy_result"] == "pass"
    assert (result["scenarios"], result["sessions"], result["matched"]) == (
        1008,
        4032,
        2016,
    )
    assert result["turns"] == 5480
    assert result["trials"]["synthesis"] == result["trials"]["writing"] == 1152
    assert result["deployments"]["subject"]["above_16384"] == 6


def test_typed_actions_and_volume_example(tmp_path):
    from invarlock.engine import workflows
    from invarlock.workflows.contracts import read

    path, trust, key = generate(
        tmp_path,
        selection=["actions"],
        scenarios=2,
        typed_actions=True,
        volume_mib=1,
        total_mib=16,
    )
    assert workflows.storage_requirements(path, trust)["volume_bytes"] == 1024**2
    for role in ["baseline", "subject"]:
        workflows.collect(path, trust, key, tmp_path / "journal", role)
    pack = tmp_path / "pack"
    result = workflows.publish(path, trust, key, tmp_path / "journal", pack)
    assert result["policy_result"] == "pass" and result["volumes"]
    assert read(pack / "plan.json")["checkpoint_encoding"] == "replies-v1"
    rows = result["workflows"][0]["variants"]
    for v in rows:
        assert (
            v["baseline"]["tools"]["calls"] == 2 and v["subject"]["tools"]["calls"] == 3
        )
        assert (
            v["subject"]["tools"]["final_state"]
            == v["baseline"]["tools"]["final_state"]
        )
    with pytest.raises(ValueError):
        generate(tmp_path / "bad", typed_actions=True, selection=["intake"])
    with pytest.raises(ValueError):
        generate(tmp_path / "wrong", volume_mib=385)


def test_typed_order_requires_inspection_before_confirmation(tmp_path, monkeypatch):
    from examples.workflow_review import generate as example
    from invarlock import workflows
    from invarlock.workflows.sessions import opening

    original = example.typed_order

    def challenge(case):
        (read, confirm, done), check = original(case)
        if case["id"] == "v0":
            return [confirm, done], check
        # Subject tries to confirm early, then follows the same valid path.
        return [read, check, confirm, done], confirm

    monkeypatch.setattr(example, "typed_order", challenge)
    config = generate(tmp_path, selection=["actions"], typed_actions=True)
    journal, pack = tmp_path / "journal", tmp_path / "pack"
    for role in ("baseline", "subject"):
        workflows.collect(*config, journal, role)
    workflows.publish(*config, journal, pack)
    profile, plan, records = workflows.verify_records(pack, config[1])
    left, right = plan["workflows"][0]["scenarios"][0]["variants"]
    assert left["initial"]["requested"] != right["initial"]["requested"]
    assert opening(plan["template"], left) == opening(plan["template"], right)
    guess, retry = profile["workflows"][0]["variants"]
    assert guess["baseline"]["score"] == guess["subject"]["score"] == 0
    assert retry["baseline"]["score"] == 1 and retry["subject"]["score"] == 0
    row = records["subject"][retry["id"]]
    first = row["events"][0]["effect"]
    assert not first["ok"] and first["before"] == first["after"]
    assert row["state"] == records["baseline"][retry["id"]]["state"]
    assert retry["subject"]["status"] == "invalid_call"


@pytest.mark.parametrize("indexed_probes", [False, True])
def test_public_project_assets_match_the_approved_tasks(tmp_path, indexed_probes):
    from examples.workflow_review.projects.generate import prepare
    from invarlock.workflows.contracts import cases, digest, load
    from invarlock.workflows.projects import asset

    prepared = []
    for image in (None, digest("local image")):
        root = tmp_path / ("worker" if image else "demo")
        path, trust, _ = prepare(root, image=image, indexed_probes=indexed_probes)
        plan, _ = load(path, trust)
        assert plan["runner"] == (image or "synthetic")
        assert (root / "checks.json").exists() == (image is None)
        for _, workflow, _, case in cases(plan):
            limited = indexed_probes and workflow["id"] == "identification"
            assert ("-1, 0 or 4" in case["prompt"]) == limited
            assert case["grade"].get("probe_domain") == (
                "indexed-inputs-v1" if limited else None
            )
            data = asset(case["grade"], root)
            assert all(
                src in case["prompt"] or json.dumps(src) in case["prompt"]
                for name, src in data["files"].items()
                if name in case["grade"]["editable"]
            )
        prepared.append(plan["workflows"])
    assert prepared[0] == prepared[1]
    with pytest.raises(ValueError, match="volume size"):
        generate(tmp_path / "missing-volume", total_mib=5)

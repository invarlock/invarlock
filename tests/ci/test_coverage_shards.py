from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from coverage import CoverageData

from scripts.ci import coverage_runner as runner
from tests._support_repository_contracts import MakefileContract


def test_all_live_example_helpers_belong_only_to_example_partition():
    paths = {
        path.relative_to(runner.ROOT).as_posix()
        for path in (runner.ROOT / "tests/evaluation_records").glob("test_live_*.py")
    }
    examples = runner.selection("examples")
    core = runner.selection("core")
    assert paths
    assert paths <= set(examples)
    assert all(
        examples.count(path) == 1 and f"--ignore={path}" in core for path in paths
    )
    result = subprocess.run(
        ["make", "--dry-run", "examples-check", "PYTHON=true", "PYTEST_WORKERS=0"],
        cwd=runner.ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert all(result.stdout.count(path) == 1 for path in paths)


def write_data(path: Path, name: str = "src/invarlock/probe.py") -> None:
    data = CoverageData(basename=str(path))
    data.add_arcs({name: [(-1, 1), (1, 2), (2, -1)]})
    data.write()


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "source_identity", lambda *args: "source")
    root = tmp_path / "artifacts"
    for shard in runner.SHARDS:
        folder = root / shard
        folder.mkdir(parents=True)
        inventory = [f"tests/{shard}/test_probe.py::test_probe"]
        runner._write_json(folder / "inventory.json", inventory)
        write_data(folder / ".coverage", f"src/invarlock/{shard}.py")
        runner._write_json(
            folder / "manifest.json",
            {
                "version": 1,
                "shard": shard,
                "status": "passed",
                "source_identity": "source",
                "exit_code": 0,
                "inventory": inventory,
                "data_sha256": runner._data_digest(folder / ".coverage"),
            },
        )
    return root


def test_combine_preserves_each_shards_branches(artifacts, tmp_path):
    output = tmp_path / "combined"
    write_data(output, "stale.py")
    runner.combine(artifacts, output)
    data = CoverageData(basename=str(output))
    data.read()
    assert data.measured_files() == {
        str(runner.ROOT / f"src/invarlock/{shard}.py") for shard in runner.SHARDS
    }
    assert data.arcs(str(runner.ROOT / "src/invarlock/core.py")) == [
        (-1, 1),
        (1, 2),
        (2, -1),
    ]
    assert all((artifacts / shard / ".coverage").is_file() for shard in runner.SHARDS)


@pytest.mark.parametrize("extra", [False, True])
def test_combine_requires_every_declared_shard(artifacts, tmp_path, extra):
    if extra:
        folder = artifacts / "unexpected"
        folder.mkdir()
        runner._write_json(folder / "manifest.json", {})
    else:
        (artifacts / "support/manifest.json").unlink()
    with pytest.raises(ValueError, match="exactly"):
        runner.combine(artifacts, tmp_path / "out")


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", 2),
        ("shard", "examples"),
        ("status", "running"),
        ("status", "failed"),
        ("exit_code", 1),
        ("source_identity", "other"),
    ],
)
def test_combine_rejects_failed_or_mismatched_run(artifacts, tmp_path, field, value):
    path = artifacts / "core/manifest.json"
    record = json.loads(path.read_text())
    record[field] = value
    runner._write_json(path, record)
    with pytest.raises(ValueError, match="failed or mismatched"):
        runner.combine(artifacts, tmp_path / "out")


@pytest.mark.parametrize("value", [[], ["plain"], [None], ["a::b", "a::b"], {}])
def test_combine_rejects_invalid_inventory(artifacts, tmp_path, value):
    runner._write_json(artifacts / "core/inventory.json", value)
    with pytest.raises(ValueError, match="invalid or empty"):
        runner.combine(artifacts, tmp_path / "out")


@pytest.mark.parametrize("overlap", [False, True])
def test_combine_rejects_changed_or_overlapping_inventory(artifacts, tmp_path, overlap):
    inventory = ["tests/runtime/test_probe.py::test_probe"]
    runner._write_json(artifacts / "core/inventory.json", inventory)
    if overlap:
        path = artifacts / "core/manifest.json"
        record = json.loads(path.read_text())
        record["inventory"] = inventory
        runner._write_json(path, record)
    with pytest.raises(ValueError, match="changed or overlapping"):
        runner.combine(artifacts, tmp_path / "out")


@pytest.mark.parametrize("mode", ["changed", "missing", "lines"])
def test_combine_rejects_invalid_coverage(artifacts, tmp_path, mode):
    path = artifacts / "core/.coverage"
    path.unlink()
    if mode == "changed":
        write_data(path, "changed.py")
    elif mode == "lines":
        data = CoverageData(basename=str(path))
        data.add_lines({"file.py": [1]})
        data.write()
    with pytest.raises(ValueError, match="coverage data"):
        runner.combine(artifacts, tmp_path / "out")


def test_combine_rejects_nonobject_manifest(artifacts, tmp_path):
    runner._write_json(artifacts / "core/manifest.json", [])
    with pytest.raises(ValueError, match="failed or mismatched"):
        runner.combine(artifacts, tmp_path / "out")


@pytest.mark.parametrize(
    "source",
    ["../outside.py", "/outside.py", "src/../../outside.py", "src\\outside.py"],
)
def test_combine_rejects_source_paths_outside_checkout(artifacts, tmp_path, source):
    path = artifacts / "core/.coverage"
    path.unlink()
    write_data(path, source)
    manifest = artifacts / "core/manifest.json"
    record = json.loads(manifest.read_text())
    record["data_sha256"] = runner._data_digest(path)
    runner._write_json(manifest, record)
    with pytest.raises(ValueError, match="invalid relative"):
        runner.combine(artifacts, tmp_path / "out")


def test_source_path_rejects_empty_and_symlink_escape(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "linked.py").symlink_to(tmp_path.parent / "outside.py")
    with pytest.raises(ValueError, match="invalid relative"):
        runner._source_path("")
    with pytest.raises(ValueError, match="escapes"):
        runner._source_path("linked.py")


def test_source_identity_includes_content_deletions_links_and_commit(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    source = tmp_path / "file.py"
    source.write_text("before")
    link = tmp_path / "link.py"
    link.symlink_to("file.py")
    commit = [b"commit-one"]

    def git(command, **kwargs):
        assert kwargs["cwd"] == tmp_path
        return commit[0] if command[1] == "rev-parse" else b"file.py\0link.py\0"

    monkeypatch.setattr(runner.subprocess, "check_output", git)
    snapshot = {"stale": "discard"}
    identities = [runner.source_identity(snapshot)]
    assert set(snapshot) == {"HEAD", "file.py", "link.py"}
    assert snapshot["HEAD"] == "commit-one"
    assert snapshot["file.py"] != snapshot["link.py"]
    source.write_text("after")
    identities.append(runner.source_identity())
    source.unlink()
    identities.append(runner.source_identity())
    link.unlink()
    link.symlink_to("elsewhere.py")
    identities.append(runner.source_identity())
    commit[0] = b"commit-two"
    identities.append(runner.source_identity())
    assert len(set(identities)) == len(identities)


def test_inventory_labels_limit_large_parameters_only(pytestconfig):
    def label(value):
        return pytestconfig.hook.pytest_make_parametrize_id(
            config=pytestconfig, val=value, argname="payload"
        )

    assert label(b"x" * 65_535) is None
    assert label("example") is None
    assert label(b"x" * 65_536) == "payload-65536-bytes"
    assert label("é" * 65_537) == "payload-65537-chars"


def test_inventory_plugin_handles_empty_master_and_atomic_worker_collection(
    tmp_path, monkeypatch
):
    path = tmp_path / "inventory.json"
    monkeypatch.delenv("INVARLOCK_COVERAGE_INVENTORY", raising=False)
    runner.pytest_collection_finish(SimpleNamespace(items=[]))
    monkeypatch.setenv("INVARLOCK_COVERAGE_INVENTORY", str(path))
    runner.pytest_collection_finish(SimpleNamespace(items=[]))
    assert not path.exists()
    runner.pytest_collection_finish(
        SimpleNamespace(
            items=[SimpleNamespace(nodeid="b::test"), SimpleNamespace(nodeid="a::test")]
        )
    )
    assert json.loads(path.read_text()) == ["a::test", "b::test"]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "shard,workers,exit_code,changed",
    [
        ("core", 0, 0, False),
        ("core", 2, 0, False),
        ("core", 2, 1, False),
        ("core", 0, 0, True),
        ("support", 0, 0, False),
        ("runtime", 0, 0, False),
    ],
)
def test_run_records_success_only_after_validating_outputs(
    tmp_path, monkeypatch, shard, workers, exit_code, changed
):
    identities = iter(["before", "after" if changed else "before"])

    def identity(snapshot):
        value = next(identities)
        snapshot["tracked.py"] = value
        snapshot["HEAD"] = "unchanged"
        return value

    monkeypatch.setattr(runner, "source_identity", identity)

    def execute(command, *, cwd, env, check):
        assert cwd == runner.ROOT and check is False
        assert ("-n" in command) is bool(workers)
        assert ("--dist=worksteal" in command) is bool(workers)
        assert "--cov-report=" in command and "--durations=20" in command
        assert "--cov-branch" in command
        assert "-m" in command
        assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
        assert "scripts/ci" in env["PYTHONPATH"]
        assert "addins" not in env["PYTHONPATH"]
        path = Path(env["COVERAGE_FILE"])
        manifest = json.loads((path.parent / "manifest.json").read_text())
        assert manifest["status"] == "running"
        write_data(path)
        runner._write_json(
            Path(env["INVARLOCK_COVERAGE_INVENTORY"]), ["tests/test_a.py::test_a"]
        )
        return SimpleNamespace(returncode=exit_code)

    monkeypatch.setattr(runner.subprocess, "run", execute)
    if changed:
        with pytest.raises(ValueError, match="source files changed"):
            runner.run(shard, tmp_path, workers)
    else:
        assert runner.run(shard, tmp_path, workers) == exit_code
    record = json.loads((tmp_path / shard / "manifest.json").read_text())
    assert record["status"] == ("passed" if not exit_code and not changed else "failed")
    assert record["duration_seconds"] >= 0
    if changed:
        assert record["changed_source_paths"] == ["tracked.py"]


def test_invalid_shard_and_worker_count_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        runner.selection("unknown")
    with pytest.raises(ValueError, match="nonnegative"):
        runner.run("core", tmp_path, -1)


def test_cli_reports_errors_and_dispatches(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "run", lambda *args: 7)
    assert runner.main(["run", "core"]) == 7
    monkeypatch.setattr(runner, "combine", lambda *args: None)
    assert runner.main(["combine", str(tmp_path)]) == 0

    def failure(*args):
        raise ValueError("missing shard")

    monkeypatch.setattr(runner, "combine", failure)
    assert runner.main(["combine", str(tmp_path)]) == 2
    assert "missing shard" in capsys.readouterr().err


def test_support_inventory_matches_existing_specialized_targets():
    make = MakefileContract.read(runner.ROOT / "Makefile")
    selected = set()
    for target in (
        "coverage-qualification",
        "coverage-release",
        "coverage-maintenance",
    ):
        selected.update(
            re.findall(r"(?<![\w/])tests/[\w/]+\.py", make.target(target).text)
        )
    assigned = (*runner.SUPPORT_TESTS, *runner.RUNTIME_SUPPORT_TESTS)
    assert set(assigned) == selected
    assert len(assigned) == len(selected)
    canary = "tests/runtime/test_tensorrt_llm_canary_preflight.py"
    assert canary in make.target("coverage-qualification").text
    assert any(canary.startswith(path + "/") for path in runner.selection("runtime"))
    assert f"--ignore={canary}" in runner.selection("runtime")


@pytest.mark.parametrize("select", [runner.selection, runner.test_selection])
def test_checks_requiring_optional_dependencies_run_only_in_full_runtime(select):
    for path in (
        "tests/docs/offline/test_python.py",
        "tests/docs/test_external_links.py",
        "tests/scripts/test_core_wheel_consumers.py",
        "tests/scripts/test_package_rendering.py",
        "tests/scripts/test_qualification_render_preflight.py",
        "tests/scripts/test_qualification_render_gguf.py",
        "tests/scripts/test_qualification_render_multimodal.py",
    ):
        assert select("runtime").count(path) == 1
        assert path not in select("examples")
        assert path not in select("support")
        assert f"--ignore={path}" in select("core")


@pytest.mark.parametrize("select", [runner.selection, runner.test_selection])
def test_documented_examples_with_optional_dependencies_use_full_example_job(select):
    path = "tests/docs/test_documentation.py"
    assert select("examples").count(path) == 1
    assert path not in select("runtime")
    assert f"--ignore={path}" in select("core")


def test_harness_examples_keep_the_minimum_python_marker_policy():
    for path in (
        "tests/examples/test_lm_evaluation_harness_example.py",
        "tests/examples/test_lm_evaluation_harness_completion.py",
        "tests/examples/test_lm_evaluation_harness_launcher.py",
        "tests/examples/test_lm_evaluation_harness_model_inputs.py",
        "tests/examples/test_integration_entrypoints.py",
    ):
        assert runner.selection("runtime").count(path) == 1
        assert f"--ignore={path}" in runner.selection("examples")
        assert path not in runner.test_selection("runtime")
        assert f"--ignore={path}" not in runner.test_selection("examples")
    assert "tests/examples" in runner.test_selection("examples")
    assert runner.test_selection("examples")[-2:] == ["-m", runner.FAST_MARKERS]


def isolated_env() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COVERAGE_", "COV_CORE_", "INVARLOCK_COVERAGE_"))
        and key != "PYTEST_DISABLE_PLUGIN_AUTOLOAD"
    }


def test_real_collection_is_disjoint_and_preserves_marker_exceptions(
    tmp_path, monkeypatch
):
    support = "tests/support/test_support.py"
    replay_support = "tests/support/test_replay.py"
    replay_runtime = "tests/runtime/test_replay_runtime.py"
    monkeypatch.setattr(runner, "SUPPORT_TESTS", (support, replay_support))
    monkeypatch.setattr(runner, "REPLAY_TESTS", (replay_support, replay_runtime))
    runtime_paths = ("tests/runtime", *runner.COVERAGE_JUDGE_REVIEW)
    monkeypatch.setattr(runner, "RUNTIME_TESTS", runtime_paths)
    files = {
        "tests/test_core.py": "def test_core(): pass\n",
        "tests/test_slow.py": "import pytest\n@pytest.mark.slow\ndef test_slow(): pass\n",
        "tests/evidence_packs/test_receipt.py": "def test_receipt(): pass\n",
        "tests/judge_measurements/test_collector.py": (
            "import pytest\n@pytest.mark.slow\ndef test_collector(): pass\n"
        ),
        "tests/examples/test_duplicate.py": "def test_example(): pass\n",
        "tests/integration/test_evaluator_parity.py": "def test_parity(): pass\n",
        "tests/evaluation_records/test_sdk_capture.py": "def test_sdk(): pass\n",
        support: "import pytest\n@pytest.mark.integration\ndef test_container(): pass\n",
        "tests/runtime/test_duplicate.py": "def test_runtime(): pass\n",
        replay_support: "def test_saved_receipt(): pass\n",
        replay_runtime: "import pytest\n@pytest.mark.slow\ndef test_full_judge(): pass\n",
    }
    for name in runner.EXAMPLE_TESTS:
        if name.endswith(".py"):
            files.setdefault(name, "def test_example_helper(): pass\n")
    for name in runner.COVERAGE_JUDGE_REVIEW:
        files[name] = "import pytest\n@pytest.mark.slow\ndef test_review(): pass\n"
    for name in runner.COVERAGE_RUNTIME_EXAMPLES:
        files[name] = "def test_harness(): pass\n"
    for paths in runner.EXAMPLE_PARTITIONS.values():
        for name in paths:
            files.setdefault(name, "def test_partitioned_example(): pass\n")
    for paths in runner.CORE_PARTITIONS.values():
        for name in paths:
            if not name.endswith(".py"):
                # These synthetic directories are not Python packages.
                name += f"/test_{Path(name).name}.py"
            files.setdefault(name, "def test_partitioned_capacity(): pass\n")
    for name, contents in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n slow\n integration\n")
    inventories = []
    for shard in runner.SHARDS:
        path = tmp_path / f"{shard}.json"
        env = isolated_env()
        env["PYTHONPATH"] = str(runner.ROOT / "scripts/ci")
        env["INVARLOCK_COVERAGE_INVENTORY"] = str(path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "coverage_runner",
                *runner.selection(shard),
            ],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        inventories.append(set(json.loads(path.read_text())))
    union = set().union(*inventories)
    assert sum(map(len, inventories)) == len(union) == len(files) - 1
    examples = set().union(
        *(
            inventory
            for shard, inventory in zip(runner.SHARDS, inventories, strict=True)
            if shard.startswith("examples")
        )
    )
    assert "tests/integration/test_evaluator_parity.py::test_parity" in examples
    assert "tests/evaluation_records/test_sdk_capture.py::test_sdk" in examples
    runtime = inventories[runner.SHARDS.index("runtime")]
    assert all(
        f"{path}::test_harness" in runtime for path in runner.COVERAGE_RUNTIME_EXAMPLES
    )
    assert all(
        any(node.startswith(name + "::") for node in examples)
        for name in runner.EXAMPLE_TESTS
        if name.endswith(".py")
    )
    assert (
        "tests/judge_measurements/test_collector.py::test_collector"
        in inventories[runner.SHARDS.index("judge-offline")]
    )
    assert f"{support}::test_container" in union
    assert inventories[runner.SHARDS.index("evidence-replay")] == {
        f"{replay_support}::test_saved_receipt",
        f"{replay_runtime}::test_full_judge",
    }
    assert replay_support in runner.test_selection("support")
    assert runner.test_selection("runtime") == list(runtime_paths)
    review = inventories[runner.SHARDS.index("examples-judge-review")]
    assert all(
        f"{path}::test_review" in review for path in runner.COVERAGE_JUDGE_REVIEW
    )
    assert (
        "tests/evidence_packs/test_receipt.py::test_receipt"
        in inventories[runner.SHARDS.index("core-evidence")]
    )
    assert not any("test_slow" in node for node in union)


def test_shared_config_traces_child_processes_with_relative_paths(tmp_path):
    source = tmp_path / "src/invarlock"
    source.mkdir(parents=True)
    child = source / "child.py"
    child.write_text("value = 1\nif value:\n    print('child')\n")
    parent = source / "parent.py"
    parent.write_text(
        "import subprocess, sys\nsubprocess.run([sys.executable, 'src/invarlock/child.py'], check=True)\n"
    )
    for directory in ("scripts", "examples", "src"):
        (tmp_path / directory).mkdir(exist_ok=True)
    env = isolated_env()
    data_path = tmp_path / "data"
    env["COVERAGE_FILE"] = str(data_path)
    for args in (["run", str(parent)], ["combine"]):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                args[0],
                f"--rcfile={runner.CONFIG}",
                *args[1:],
            ],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
    data = CoverageData(basename=str(data_path))
    data.read()
    assert "src/invarlock/child.py" in data.measured_files()
    assert (2, 3) in data.arcs("src/invarlock/child.py")


def test_run_collects_real_xdist_inventory_and_coverage(tmp_path, monkeypatch):
    pytest.importorskip("pytest_cov")
    pytest.importorskip("xdist")
    monkeypatch.setattr(runner, "EXAMPLE_TESTS", ("tests/examples",))
    project = tmp_path / "project"
    tests = project / "tests/examples"
    tests.mkdir(parents=True)
    source = project / "src/invarlock"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    (source / "probe.py").write_text(
        "def choose(value):\n    if value:\n        return 1\n    return 0\n"
    )
    (tests / "test_probe.py").write_text(
        "import pytest\nfrom invarlock.probe import choose\n"
        "@pytest.mark.parametrize('value', [False, True])\n"
        "def test_choose(value):\n    assert choose(value) == int(value)\n"
    )
    plugin = project / "scripts/ci/coverage_runner.py"
    plugin.parent.mkdir(parents=True)
    plugin.symlink_to(Path(runner.__file__))
    for directory in ("examples", "src"):
        (project / directory).mkdir(exist_ok=True)
    monkeypatch.setattr(runner, "ROOT", project)
    monkeypatch.setattr(runner, "source_identity", lambda *args: "source")
    artifacts = tmp_path / "artifacts"
    assert runner.run("examples", artifacts, 2) == 0
    record = json.loads((artifacts / "examples/manifest.json").read_text())
    assert record["status"] == "passed"
    assert len(record["inventory"]) == 2
    assert record["data_sha256"] == runner._data_digest(
        artifacts / "examples/.coverage"
    )
    assert (artifacts / "examples/junit.xml").is_file()


@pytest.mark.parametrize("shard", runner.MINIMUM_PYTHON_SHARDS)
def test_minimum_python_preserves_marker_and_runtime_exceptions(shard):
    selected = runner.test_selection(shard)
    if shard == "runtime":
        assert selected == list(runner.RUNTIME_TESTS)
    elif shard == "judge-offline":
        assert selected == list(runner.OFFLINE_JUDGE_TESTS)
    else:
        assert selected.count("-m") == 1
        assert selected[selected.index("-m") + 1] == runner.FAST_MARKERS
        if shard == "support":
            assert not any(
                path.startswith(root + "/")
                for path in selected
                for root in runner.RUNTIME_TESTS
            )


def test_supplement_selects_only_unmeasured_core_markers():
    selected = runner.test_selection("supplement")
    regular = runner.selection("core")
    marker_index = regular.index(runner.FAST_MARKERS)
    assert selected[marker_index] == "integration or slow or manual or gpu"
    selected[marker_index] = runner.FAST_MARKERS
    moved = {
        f"--ignore={path}"
        for paths in runner.CORE_PARTITIONS.values()
        for path in paths
    }
    assert selected == [argument for argument in regular if argument not in moved]


def test_real_capacity_collection_retains_slow_release_cases(tmp_path):
    files = {
        "tests/test_other.py": "def test_other(): pass\n",
        "tests/test_slow.py": "import pytest\n@pytest.mark.slow\ndef test_slow(): pass\n",
        "tests/evaluation_comparison/test_capacity.py": (
            "import pytest\n"
            "@pytest.mark.parametrize('size', [12000, pytest.param(50000, marks=pytest.mark.slow)])\n"
            "def test_capacity(size): pass\n"
        ),
        "tests/evaluation_comparison/test_default_resource_budget.py": (
            "def test_default_budget(): pass\n"
        ),
        "tests/docs/offline/test_replay.py": (
            "import pytest\ndef test_replay(): pass\n"
            "@pytest.mark.integration\ndef test_integration(): pass\n"
        ),
        "tests/evidence_packs/test_pack.py": "def test_pack(): pass\n",
        "tests/docs/offline/test_capture.py": "def test_capture(): pass\n",
        "tests/docs/test_receipt_examples.py": "def test_receipts(): pass\n",
        "tests/evidence_sets/test_set.py": (
            "import pytest\ndef test_set(): pass\n"
            "@pytest.mark.manual\ndef test_manual(): pass\n"
        ),
        "tests/reporting/test_receipt.py": "def test_receipt(): pass\n",
        "tests/docs/offline/test_handoff.py": "def test_handoff(): pass\n",
        "tests/docs/test_hosted_guide_commands.py": "def test_guide(): pass\n",
        "tests/docs/test_verification_failure_lab.py": "def test_lab(): pass\n",
        "tests/cli/test_captured_report_routing.py": "def test_routing(): pass\n",
        "tests/cli/test_evaluation_cli_experience.py": "def test_evaluate(): pass\n",
        "tests/cli/test_import_journey.py": "def test_import(): pass\n",
        "tests/cli/test_import_validation.py": "def test_import_validation(): pass\n",
        "tests/cli/test_import_scorer.py": "def test_import_scorer(): pass\n",
        "tests/cli/test_report_summary.py": "def test_summary(): pass\n",
        "tests/cli/test_verification_job_summary.py": "def test_job(): pass\n",
        "tests/core/test_captured_security_contracts.py": "def test_security(): pass\n",
        "tests/core/test_captured_receipt_contracts.py": "def test_captured_receipt_contracts(): pass\n",
        "tests/evaluation_records/test_evidence_and_adapters.py": "def test_adapters(): pass\n",
    }
    for name, contents in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n slow\n integration\n manual\n gpu\n"
    )
    inventories = {}
    for shard in (
        "core",
        "core-capacity",
        "core-reporting",
        "core-evidence",
        "supplement",
    ):
        path = tmp_path / f"{shard}.json"
        env = isolated_env()
        env.update(
            PYTHONPATH=str(runner.ROOT / "scripts/ci"),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            INVARLOCK_COVERAGE_INVENTORY=str(path),
        )
        arguments = (
            runner.test_selection(shard)
            if shard == "supplement"
            else runner.selection(shard)
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "coverage_runner",
                *arguments,
            ],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        inventories[shard] = set(json.loads(path.read_text()))
    assert inventories == {
        "core": {"tests/test_other.py::test_other"},
        "core-capacity": {
            "tests/evaluation_comparison/test_capacity.py::test_capacity[12000]",
            "tests/evaluation_comparison/test_default_resource_budget.py::test_default_budget",
        },
        "core-reporting": {
            "tests/cli/test_captured_report_routing.py::test_routing",
            "tests/cli/test_evaluation_cli_experience.py::test_evaluate",
            "tests/cli/test_report_summary.py::test_summary",
            "tests/cli/test_verification_job_summary.py::test_job",
            "tests/reporting/test_receipt.py::test_receipt",
            "tests/docs/test_hosted_guide_commands.py::test_guide",
            "tests/docs/test_verification_failure_lab.py::test_lab",
        },
        "core-evidence": {
            "tests/cli/test_import_journey.py::test_import",
            "tests/cli/test_import_validation.py::test_import_validation",
            "tests/cli/test_import_scorer.py::test_import_scorer",
            "tests/core/test_captured_security_contracts.py::test_security",
            "tests/core/test_captured_receipt_contracts.py::test_captured_receipt_contracts",
            "tests/evaluation_records/test_evidence_and_adapters.py::test_adapters",
            "tests/evidence_packs/test_pack.py::test_pack",
            "tests/evidence_sets/test_set.py::test_set",
            "tests/docs/offline/test_capture.py::test_capture",
            "tests/docs/test_receipt_examples.py::test_receipts",
            "tests/docs/offline/test_replay.py::test_replay",
            "tests/docs/offline/test_handoff.py::test_handoff",
        },
        "supplement": {
            "tests/test_slow.py::test_slow",
            "tests/evaluation_comparison/test_capacity.py::test_capacity[50000]",
            "tests/evidence_sets/test_set.py::test_manual",
            "tests/docs/offline/test_replay.py::test_integration",
        },
    }


def test_real_minimum_comparison_groups_retain_integration_marker_policy(tmp_path):
    import yaml

    files = {
        "tests/integration/test_evaluator_parity.py": "def test_parity(): pass\n",
        "tests/examples/test_priority_workflow_reference.py": "def test_priority(): pass\n",
        "tests/examples/test_captured_reference.py": "def test_captured(): pass\n",
        "tests/examples/test_ci_deployment_approval_example.py": "def test_approval(): pass\n",
        "tests/examples/test_evaluator_qualification_matrix.py": "def test_matrix(): pass\n",
        "tests/examples/test_harness_model_comparison.py": "def test_comparison(): pass\n",
        "tests/examples/test_hosted_service_reference.py": "def test_hosted(): pass\n",
        "tests/examples/test_judge_heldout_reference.py": "def test_heldout(): pass\n",
        "tests/examples/test_judge_measurements_reference.py": "def test_measurements(): pass\n",
        "tests/examples/test_judge_pilot_reference.py": "def test_pilot(): pass\n",
        "tests/examples/test_live_judge_reference.py": "def test_judge(): pass\n",
        "tests/examples/test_priority_judge_reference.py": "def test_priority_judge(): pass\n",
        "tests/examples/test_signed_transaction_costs.py": "def test_costs(): pass\n",
    }
    for name, contents in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    (tmp_path / "tests/integration/conftest.py").write_text(
        (runner.ROOT / "tests/integration/conftest.py").read_text()
    )
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n integration\n slow\n manual\n gpu\n"
    )
    workflow = yaml.safe_load((runner.ROOT / ".github/workflows/ci.yml").read_text())
    minimum = workflow["jobs"]["minimum-python-tests"]["strategy"]["matrix"]["shard"]
    selected = []
    groups = [
        name
        for name in minimum
        if name
        in {
            "examples-comparisons",
            "examples-judge",
            "examples-parity",
            "examples-judge-priority",
        }
    ]
    for name in [*groups, "coverage-parity"]:
        path = tmp_path / f"{name}.json"
        env = isolated_env()
        env.update(
            PYTHONPATH=str(runner.ROOT / "scripts/ci"),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            INVARLOCK_COVERAGE_INVENTORY=str(path),
        )
        arguments = (
            runner.selection("examples-parity")
            if name == "coverage-parity"
            else runner.test_selection(name)
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "coverage_runner",
                *arguments,
            ],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        inventory = json.loads(path.read_text())
        if name == "coverage-parity":
            assert inventory == [
                "tests/integration/test_evaluator_parity.py::test_parity"
            ]
        else:
            selected.extend(inventory)
    assert sorted(selected) == [
        "tests/examples/test_captured_reference.py::test_captured",
        "tests/examples/test_ci_deployment_approval_example.py::test_approval",
        "tests/examples/test_evaluator_qualification_matrix.py::test_matrix",
        "tests/examples/test_harness_model_comparison.py::test_comparison",
        "tests/examples/test_hosted_service_reference.py::test_hosted",
        "tests/examples/test_judge_heldout_reference.py::test_heldout",
        "tests/examples/test_judge_measurements_reference.py::test_measurements",
        "tests/examples/test_judge_pilot_reference.py::test_pilot",
        "tests/examples/test_live_judge_reference.py::test_judge",
        "tests/examples/test_priority_judge_reference.py::test_priority_judge",
        "tests/examples/test_priority_workflow_reference.py::test_priority",
        "tests/examples/test_signed_transaction_costs.py::test_costs",
    ]
    assert "tests/integration/test_evaluator_parity.py" in runner.test_selection(
        "examples-comparisons"
    )


def test_coverage_schedules_large_replays_once_per_file():
    assert set(runner.selection("examples-judge-priority")) == {
        "tests/examples/test_judge_pilot_reference.py",
        "tests/examples/test_live_judge_reference.py",
        "tests/examples/test_priority_judge_reference.py",
    }
    assert runner.worker_args("examples-judge-priority", 2) == [
        "-n",
        "2",
        "--dist=loadfile",
    ]
    assert runner.worker_args("examples-judge-priority", 0) == []
    assert runner.worker_args("core-capacity", 4) == ["-n", "4", "--dist=loadgroup"]
    assert runner.selection("core-capacity")[0].endswith(
        "test_default_resource_budget.py"
    )


def test_offline_replay_group_preserves_minimum_python_and_sdk_checks():
    replay = runner.selection("evidence-replay")
    assert runner.worker_args("evidence-replay", 4) == ["-n", "4", "--dist=loadgroup"]
    assert "evidence-replay" not in runner.MINIMUM_PYTHON_SHARDS
    public = "tests/scripts/test_release_reference_journey.py"
    assert public in replay
    assert public not in runner.selection("support")
    assert public in runner.test_selection("support")
    assert "tests/judge_measurements" in runner.test_selection("judge-offline")
    for judge in (
        "tests/judge_measurements/test_inspect_judge.py",
        "tests/judge_measurements/test_inspect_collection.py",
        "tests/judge_measurements/test_inspect_capacity.py",
        "tests/judge_measurements/test_inspect_checkpoints.py",
    ):
        assert replay.count(judge) == 1
        assert f"--ignore={judge}" in runner.selection("judge-offline")
        assert f"--ignore={judge}" not in runner.test_selection("judge-offline")
    assert "tests/judge_measurements/test_live_inspect_sdk.py" not in replay
    assert not any(target.startswith("-") for target in replay)


def test_ci_helpers_run_in_support_on_both_interpreters():
    for select in (runner.selection, runner.test_selection):
        support = select("support")
        for path in (
            "tests/ci/test_ci_dependency_installer.py",
            "tests/ci/test_combined_coverage_reports.py",
            "tests/ci/test_composite_action.py",
            "tests/ci/test_oci_isolation_workflow.py",
        ):
            assert path in support
            assert f"--ignore={path}" in select("core")


@pytest.mark.parametrize("select", [runner.selection, runner.test_selection])
def test_offline_judges_are_disjoint_from_runtime_and_keep_slow_cases(select):
    offline = select("judge-offline")
    runtime = select("runtime")
    group = "tests/judge_measurements"
    assert group in offline
    assert group not in runtime
    assert f"--ignore={group}" in select("core")
    assert "-m" not in offline
    for name in (
        "test_openai_compatible_collector",
        "test_openai_compatible_contract",
        "test_openai_compatible_replay",
        "test_openai_compatible_checkpoints",
        "test_openai_compatible_transport",
        "test_openai_compatible_workflows",
        "test_runner_diagnostics",
    ):
        path = f"{group}/{name}.py"
        assert path in runtime
        assert f"--ignore={path}" in offline


def test_judge_review_takes_the_inspect_tests_and_tutorial_only_for_coverage():
    docs = "tests/docs/offline/test_judge.py"
    moved = [
        "tests/judge_measurements/test_live_inspect_sdk.py",
        "tests/judge_measurements/test_configured.py",
        docs,
    ]
    review = "tests/examples/test_judge_measurements_review.py"
    assert runner.selection("examples-judge-review") == [review, *moved]
    assert runner.test_selection("examples-judge-review") == [
        review,
        "-m",
        runner.FAST_MARKERS,
    ]
    for path in moved:
        assert path not in runner.selection("runtime")
        assert runner.test_selection("runtime").count(path) == 1
    for select in (runner.selection, runner.test_selection):
        assert f"--ignore={docs}" in select("core")
        assert docs not in select("examples")
        assert docs not in select("support")
        for path in moved[:2]:
            assert f"--ignore={path}" in select("judge-offline")


def test_example_sdk_tests_stay_in_the_full_examples_job():
    examples = runner.selection("examples")
    assert "tests/evaluation_records/test_sdk_capture.py" in examples
    assert "tests/examples" in examples
    assert "--ignore=tests/examples/test_langfuse_export.py" not in examples


@pytest.mark.parametrize("workers", [0, 2])
def test_behavior_runner_propagates_failure_and_selection(monkeypatch, workers):
    def execute(command, *, cwd, env, check):
        assert command[:4] == [sys.executable, "-m", "pytest", "-q"]
        assert "--durations=20" in command
        assert all(arg in command for arg in runner.test_selection("core"))
        assert ("-n" in command) is bool(workers)
        assert ("--dist=worksteal" in command) is bool(workers)
        assert cwd == runner.ROOT and check is False
        assert str(runner.ROOT / "src") in env["PYTHONPATH"]
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(runner.subprocess, "run", execute)
    assert runner.test("core", workers) == 3
    with pytest.raises(ValueError, match="nonnegative"):
        runner.test("core", -1)


def test_behavior_cli_dispatches_both_modes(monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "test", lambda *args: calls.append(args) or 0)
    assert runner.main(["test", "core", "--workers", "0"]) == 0
    assert runner.main(["supplement"]) == 0
    assert calls == [("core", 0), ("supplement", 2)]

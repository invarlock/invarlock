"""Require actual OCI isolation execution and retained outcomes in CI."""

import json
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml

_AUTHENTICATED_BUILD = (
    "tests/scripts/test_authenticated_runtime_build.py"
    "::test_real_container_engine_builds_from_the_authenticated_tar_context"
)


def test_front_door_runs_isolation_cases_and_retains_failed_outcomes():
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (root / ".github/workflows/container-front-door-smoke.yml").read_text()
    )
    steps = workflow["jobs"]["engine-smoke"]["steps"]
    journey = next(
        step for step in steps if "signed canary journey" in step.get("name", "")
    )
    assert "tests/integration/test_oci_isolation.py" in journey["run"]
    assert "tests/integration/test_container_native_judge_journey.py" in journey["run"]
    assert "INVARLOCK_OCI_ISOLATION_RESULTS=" in journey["run"]
    upload = next(
        step for step in steps if step.get("name") == "Retain OCI isolation outcomes"
    )
    assert "always()" in upload["if"]
    assert upload["with"]["path"] == "artifacts/oci-isolation"


def test_front_door_requires_both_engines_without_skip_or_shortened_suite():
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (root / ".github/workflows/container-front-door-smoke.yml").read_text()
    )
    job = workflow["jobs"]["engine-smoke"]
    assert job["strategy"] == {
        "fail-fast": False,
        "matrix": {"engine": ["docker", "podman"]},
    }
    assert job["env"]["CONTAINER_ENGINE"] == "${{ matrix.engine }}"
    assert not job.get("continue-on-error", False)
    steps = job["steps"]
    prepare = next(
        step for step in steps if step.get("name") == "Prepare selected engine"
    )
    assert "sudo apt-get install --yes podman" in prepare["run"]
    assert '"$CONTAINER_ENGINE" version' in prepare["run"]
    assert '"$CONTAINER_ENGINE" info' in prepare["run"]
    journey = next(
        step for step in steps if "signed canary journey" in step.get("name", "")
    )
    assert 'INVARLOCK_CONTAINER_ENGINE="$CONTAINER_ENGINE"' in journey["run"]
    assert "tests/integration/test_container_front_door_journey.py" in journey["run"]
    assert "tests/integration/test_oci_isolation.py" in journey["run"]
    assert "tests/integration/test_container_native_judge_journey.py" in journey["run"]
    assert _AUTHENTICATED_BUILD in journey["run"]
    assert "PYTHONPATH=''" in journey["run"]
    assert not any(step.get("continue-on-error", False) for step in steps)
    upload = next(
        step for step in steps if step.get("name") == "Retain OCI isolation outcomes"
    )
    assert upload["with"]["name"] == "oci-isolation-outcomes-${{ matrix.engine }}"


def test_front_door_defines_exact_match_and_likelihood_canary_requests(tmp_path):
    from invarlock.core.evaluation_request import load_evaluation_request
    from tests.integration._support_container import _request

    for metric in ("exact_match", "normalized_nll_per_utf8_byte"):
        workspace = tmp_path / metric
        workspace.mkdir()
        (workspace / "models/tiny-hf").mkdir(parents=True)
        request = _request(
            workspace,
            checkpoint_digest="a" * 64,
            tokenizer_digest="b" * 64,
            output="evidence",
            metric=metric,
        )
        parsed = load_evaluation_request(request)
        assert parsed.comparison.metric == metric
        dataset = json.loads((workspace / "inputs/records.jsonl").read_bytes())
        if metric == "normalized_nll_per_utf8_byte":
            assert dataset["expected"] == " token-4 token-5"
            assert parsed.comparison.baseline.runtime.settings["max_output_tokens"] == 2
        policy = json.loads((workspace / "inputs/policy.json").read_bytes())
        expected = (
            {"delta_min_pp": -100.0} if metric == "exact_match" else {"ratio_max": 1.1}
        )
        assert policy["resolved_policy"]["metrics"] == {metric: expected}


@pytest.mark.parametrize("metric", ["exact_match", "normalized_nll_per_utf8_byte"])
def test_front_door_preflight_binds_local_inputs_without_publishing(tmp_path, metric):
    from invarlock.core.checkpoint_identity import checkpoint_tree_sha256
    from invarlock.evaluation_transaction import (
        EvaluationPreflightError,
        preflight_evaluation_request,
    )
    from tests._support_evidence_pack_signing import write_signing_key
    from tests.integration._support_container import _request

    # Preflight authenticates local bytes without loading a model or starting an engine.
    checkpoint = tmp_path / "models/tiny-hf"
    checkpoint.mkdir(parents=True)
    config = checkpoint / "config.json"
    config.write_bytes(b'{"model_type":"gpt2"}')
    request = _request(
        tmp_path,
        checkpoint_digest=checkpoint_tree_sha256(checkpoint),
        tokenizer_digest="b" * 64,
        output="evidence",
        metric=metric,
    )
    key, fingerprint = write_signing_key(tmp_path / "signer.pem")
    runtime = "sha256:" + "a" * 64
    images = {"baseline": runtime, "subject": runtime}

    def preflight():
        return preflight_evaluation_request(
            request, signing_key_path=key, runtime_image_digests=images
        )

    result = preflight()
    assert result.record_count == 1
    assert result.evidence_signer_fingerprint == fingerprint
    assert result.runtime_image_digests == images
    assert set(result.artifact_digests) == {"baseline", "subject"}
    assert result.artifact_digests["baseline"] == result.artifact_digests["subject"]
    assert result.schedule_digest.startswith("sha256:")
    assert not (tmp_path / "evidence").exists()

    dataset = tmp_path / "inputs/records.jsonl"
    original = dataset.read_bytes()
    dataset.write_bytes(original.replace(b"token-1", b"token-9"))
    with pytest.raises(EvaluationPreflightError, match="dataset sha256 mismatch"):
        preflight()
    dataset.write_bytes(original)
    config.write_bytes(b'{"model_type":"changed"}')
    with pytest.raises(EvaluationPreflightError, match="tree digest does not match"):
        preflight()
    assert not (tmp_path / "evidence").exists()


@pytest.fixture(scope="module")
def engine_cases(tmp_path_factory):
    # Collect the real parameter IDs once, without launching either engine.
    inventory = tmp_path_factory.mktemp("collection") / "cases.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-p",
            "scripts.ci.coverage_runner",
            "-m",
            "integration",
            "tests/integration/test_container_front_door_journey.py",
            "tests/integration/test_oci_isolation.py",
            "tests/integration/test_container_native_judge_journey.py",
            _AUTHENTICATED_BUILD,
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={
            **os.environ,
            "PYTEST_ADDOPTS": "",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "INVARLOCK_COVERAGE_INVENTORY": str(inventory),
        },
        check=True,
    )
    return json.loads(inventory.read_text())


@pytest.fixture
def engine_suite(engine_cases):
    suite = ElementTree.Element("testsuite")
    for nodeid in reversed(engine_cases):
        path, name = nodeid.split("::")
        module = path.removesuffix(".py").replace("/", ".")
        ElementTree.SubElement(suite, "testcase", classname=module, name=name)
    return suite


def _check_engine_report(tmp_path, suite, engine="docker"):
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (root / ".github/workflows/container-front-door-smoke.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["engine-smoke"]["steps"]
        if step.get("name") == "Require complete engine journey outcomes"
    )
    assert step["if"] == "${{ always() }}"
    destination = tmp_path / "artifacts/oci-isolation/results.xml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    suite.set("tests", str(len(suite)))
    ElementTree.ElementTree(suite).write(destination)
    return subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={**os.environ, "CONTAINER_ENGINE": engine},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("engine", ["docker", "podman"])
def test_each_engine_requires_every_isolation_case(tmp_path, engine_suite, engine):
    complete = _check_engine_report(tmp_path, engine_suite, engine)
    assert complete.returncode == 0, complete.stderr
    isolation = engine_suite.findall(
        "testcase[@classname='tests.integration.test_oci_isolation']"
    )
    assert isolation
    for case in isolation:
        engine_suite.remove(case)
        result = _check_engine_report(tmp_path, engine_suite, engine)
        assert result.returncode != 0, case.get("name")
        assert case.get("name") in result.stderr
        engine_suite.append(case)


@pytest.mark.parametrize(
    "outcome",
    [
        "complete",
        "skipped",
        "failure",
        "error",
        "missing-nll",
        "missing-judge",
        "missing-build",
        "empty",
        "duplicate",
        "duplicate-for-missing",
        "wrong-module",
        "wrong-metric-test",
    ],
)
def test_parity_completion_rejects_partial_or_unsuccessful_execution(
    tmp_path, engine_suite, outcome
):
    suite = engine_suite
    case = suite.find("testcase[@classname='tests.integration.test_oci_isolation']")
    if outcome == "empty":
        suite.clear()
    elif outcome in ("skipped", "failure", "error"):
        ElementTree.SubElement(case, outcome)
    elif outcome == "missing-nll":
        suite.remove(
            next(
                c
                for c in suite
                if c.get("name").endswith("[normalized_nll_per_utf8_byte]")
            )
        )
    elif outcome == "missing-judge":
        suite.remove(
            suite.find(
                "testcase[@classname='tests.integration.test_container_native_judge_journey']"
            )
        )
    elif outcome == "missing-build":
        suite.remove(
            suite.find(
                "testcase[@classname='tests.scripts.test_authenticated_runtime_build']"
            )
        )
    elif outcome == "duplicate":
        suite.append(case)
    elif outcome == "duplicate-for-missing":
        suite.remove(case)
        suite.append(suite[0])
    elif outcome == "wrong-module":
        case.set("classname", "tests.integration.unrelated")
    elif outcome == "wrong-metric-test":
        next(c for c in suite if c.get("name").endswith("[exact_match]")).set(
            "name", "unrelated[exact_match]"
        )
    result = _check_engine_report(tmp_path, suite)
    assert (result.returncode == 0) is (outcome == "complete"), result.stderr


def test_stable_smoke_status_requires_all_engine_lanes_to_succeed():
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (root / ".github/workflows/container-front-door-smoke.yml").read_text()
    )
    summary = workflow["jobs"]["smoke"]
    assert summary["if"] == "${{ always() }}"
    assert summary["needs"] == ["engine-smoke"]
    assert "strategy" not in summary
    assert summary["name"] == "smoke"
    step = summary["steps"][-1]
    assert step["env"]["ENGINE_RESULT"] == "${{ needs.engine-smoke.result }}"
    assert step["run"] == 'test "$ENGINE_RESULT" = success'


@pytest.mark.parametrize("device", [None, "cpu", "cuda", "cuda:0", "cuda:2"])
def test_container_journey_device_selection_is_explicit(monkeypatch, device):
    from tests.integration._support_container import _runtime_device

    monkeypatch.delenv("INVARLOCK_RUNTIME_DEVICE", raising=False)
    if device is not None:
        monkeypatch.setenv("INVARLOCK_RUNTIME_DEVICE", device)
    assert _runtime_device() == (device or "cpu")


@pytest.mark.parametrize("device", ["", "auto", "mps", "cuda:-1", "cuda:all"])
def test_container_journey_rejects_ambiguous_device_selection(monkeypatch, device):
    from tests.integration._support_container import _runtime_device

    monkeypatch.setenv("INVARLOCK_RUNTIME_DEVICE", device)
    with pytest.raises(ValueError, match="must be cpu, cuda, or cuda:index"):
        _runtime_device()


@pytest.mark.parametrize(
    "device,observed,capability,changed,accepted",
    [
        ("cpu", "cpu", None, False, True),
        ("cuda", "cuda", "9.0", False, True),
        ("cuda:0", "cuda", "9.0", False, True),
        ("cuda", "cpu", None, False, False),
        ("cpu", "cuda", "9.0", False, False),
        ("cuda", "cuda", None, False, False),
        ("cuda", "cuda", "9.0", True, False),
    ],
)
def test_container_journey_requires_bound_observed_device_facts(
    device, observed, capability, changed, accepted
):
    import hashlib

    from tests.integration._support_container import (
        _assert_runtime_device,
    )

    # Synthetic documents exercise assertion failures, not hardware qualification.
    receipt = json.dumps(
        {
            "plugin": {"name": "hf_transformers"},
            "device": {
                "device_kind": observed,
                "device_name": "CPU" if observed == "cpu" else "Test GPU",
                "compute_capability": capability,
            },
        }
    ).encode()
    image_digest = "sha256:" + "a" * 64
    manifest = json.dumps(
        {
            "execution_mode": "container",
            "outer_container": {"image_digest": image_digest},
            "runtime_provider": {
                "receipt": {"sha256": hashlib.sha256(receipt).hexdigest()}
            },
        }
    ).encode()
    if changed:
        receipt += b" "
    if accepted:
        assert (
            _assert_runtime_device(
                manifest, receipt, device=device, image_digest=image_digest
            )["device_kind"]
            == observed
        )
    else:
        with pytest.raises(AssertionError):
            _assert_runtime_device(
                manifest, receipt, device=device, image_digest=image_digest
            )

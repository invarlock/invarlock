from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml

from tests.examples._support_tensorrt_llm import _load
from tests.examples._support_tensorrt_llm import example as example
from tests.examples._support_tensorrt_llm import showcase as showcase


def test_prepared_launcher_finds_shared_helpers_outside_the_checkout(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    script = root / "examples/integrations/tensorrt-llm/run.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--runtime-image" in result.stdout
    assert "--trust-root" in result.stdout


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    root = tmp_path / "inputs"
    root.mkdir()
    for name in ("baseline-engine", "subject-engine"):
        (root / name).mkdir()
        (root / name / "config.json").write_text("{}\n", encoding="utf-8")
    (root / "tokenizer-contract.json").write_text("{}\n", encoding="utf-8")
    (root / "records.jsonl").write_text(
        '{"id":"1","prompt":"The sky is","expected":" blue"}\n',
        encoding="utf-8",
    )
    (root / "policy.json").write_text(
        '{"resolved_policy":{"metrics":{"exact_match":{"delta_min_pp":-1,"minimum_side_accuracy":0.40}}}}',
        encoding="utf-8",
    )
    return root


def _inspection() -> dict[str, object]:
    return {
        role: {
            "artifact_identity_sha256": "sha256:" + digit * 64,
            "model_id": f"tensorrt-llm-{role}",
            "settings": {"engine_bundle_tree_sha256": digit * 64},
        }
        for role, digit in (("baseline", "1"), ("subject", "2"))
    }


def test_image_requires_immutable_identity(example: Any) -> None:
    digest = "sha256:" + "a" * 64
    assert example._image(digest) == (digest, digest)
    reference = "registry.example/runtime@" + digest
    assert example._image(reference) == (reference, digest)
    with pytest.raises(ValueError, match="immutable"):
        example._image("runtime:latest")


def test_resource_root_is_closed_and_never_overwritten(
    example: Any, inputs: Path
) -> None:
    assert example._root(inputs) == inputs
    (inputs / "invarlock-tensorrt-example-request.yaml").write_text(
        "existing", encoding="utf-8"
    )
    with pytest.raises(FileExistsError, match="already exists"):
        example._root(inputs)


def test_resource_root_rejects_symlinked_artifacts(example: Any, inputs: Path) -> None:
    tokenizer = inputs / "tokenizer-contract.json"
    tokenizer.rename(inputs / "real-tokenizer.json")
    tokenizer.symlink_to("real-tokenizer.json")
    with pytest.raises(ValueError, match="missing or unsafe"):
        example._root(inputs)


def test_resource_root_rejects_a_symlinked_root(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    linked = tmp_path / "linked-inputs"
    linked.symlink_to(inputs, target_is_directory=True)

    with pytest.raises(ValueError, match="non-symlink directory"):
        example._root(linked)


def test_resource_root_rejects_oversized_and_unmountable_inputs(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    records = inputs / "records.jsonl"
    with records.open("r+b") as handle:
        handle.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="exceeds 64 MiB"):
        example._root(inputs)

    records.write_text("{}\n", encoding="utf-8")
    comma_root = tmp_path / "comma,root"
    inputs.rename(comma_root)
    with pytest.raises(ValueError, match="container mount"):
        example._root(comma_root)


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_inspect_runs_real_offline_gpu_probe_and_validates_output(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
) -> None:
    seen: list[str] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.extend(command)
        assert kwargs == {
            "check": False,
            "capture_output": True,
            "timeout_seconds": 1200,
            "label": "TensorRT-LLM engine inspection",
        }
        return subprocess.CompletedProcess(command, 0, json.dumps(_inspection()), "")

    monkeypatch.setattr(example, "run_bounded_command", run)
    digest = "sha256:" + "a" * 64
    assert (
        example._inspect(inputs, digest, digest, "cuda:1", container_engine)
        == _inspection()
    )
    assert seen[seen.index("--network") + 1] == "none"
    assert seen[0] == container_engine
    if container_engine == "docker":
        assert seen[seen.index("--gpus") + 1] == "device=1"
        assert "--device" not in seen
    else:
        assert seen[seen.index("--device") + 1] == "nvidia.com/gpu=1"
        assert "--gpus" not in seen
    assert "--cap-drop=ALL" in seen and "no-new-privileges" in seen
    assert "--read-only" in seen and "--pull=never" in seen
    assert "65532:65532" in seen
    assert f"INVARLOCK_RUNTIME_IMAGE_DIGEST={digest}" in seen
    assert f"type=bind,src={inputs},dst=/resources,readonly" in seen
    assert seen[-6:] == [
        "--context-length",
        "1024",
        "--max-output-tokens",
        "1",
        "--timeout-seconds",
        "300",
    ]


def test_inspect_surfaces_runtime_diagnostic(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        example,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 1, "", "unsupported tokenizer contract"
        ),
    )
    digest = "sha256:" + "a" * 64
    with pytest.raises(RuntimeError, match="unsupported tokenizer contract"):
        example._inspect(inputs, digest, digest, "cuda:0")


def test_inspect_rejects_same_engine_identity(
    example: Any, inputs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _inspection()
    payload["subject"]["artifact_identity_sha256"] = payload["baseline"][  # type: ignore[index]
        "artifact_identity_sha256"
    ]
    monkeypatch.setattr(
        example,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, json.dumps(payload), ""
        ),
    )
    digest = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match="must be distinct"):
        example._inspect(inputs, digest, digest, "cuda:0")


@pytest.mark.parametrize(
    "payload",
    (
        "not-json",
        "[]",
        '{"baseline":{},"subject":{}}',
    ),
)
def test_inspect_rejects_malformed_probe_output(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: str,
) -> None:
    monkeypatch.setattr(
        example,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, payload, ""),
    )
    digest = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match="inspection"):
        example._inspect(inputs, digest, digest, "cuda:0")


def test_prepare_closes_request_keys_and_independent_trust(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    digest = "sha256:" + "a" * 64
    paths = example._prepare(
        inputs,
        tmp_path / "output",
        _inspection(),
        digest,
        ("hf://owner/baseline@rev", "hf://owner/subject@rev"),
    )
    request = yaml.safe_load(paths["request"].read_text(encoding="utf-8"))
    assert request["comparison"]["baseline"]["runtime"]["provider"] == ("tensorrt_llm")
    assert request["comparison"]["subject"]["artifact"]["path"] == ("subject-engine")
    assert request["comparison"]["metric"] == "exact_match"
    trust = json.loads(paths["trust"].read_text(encoding="utf-8"))
    assert trust["anchors"]["baseline_artifact_digest"] == "sha256:" + "1" * 64
    assert trust["anchors"]["subject_runtime_digest"] == digest
    assert trust["anchors"]["schedule_digest"].startswith("sha256:")
    assert stat.S_IMODE(paths["signer"].stat().st_mode) == 0o600
    assert stat.S_IMODE(paths["verifier"].stat().st_mode) == 0o600


def test_prepare_uses_external_keys_and_copies_the_signed_policy(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    evidence_key = tmp_path / "evidence.pem"
    verifier_key = tmp_path / "verifier.pem"
    example._key(evidence_key)
    example._key(verifier_key)
    trust_root = tmp_path / "trust" / "tensorrt"
    trust_root.parent.mkdir()
    output = tmp_path / "output"
    policy = (inputs / "policy.json").read_bytes()

    paths = example._prepare(
        inputs,
        output,
        _inspection(),
        "sha256:" + "a" * 64,
        ("hf://owner/baseline@rev", "hf://owner/subject@rev"),
        evidence_signing_key=evidence_key,
        verifier_signing_key=verifier_key,
        trust_root=trust_root,
        ephemeral_trust_root=False,
    )

    assert paths["signer"] == evidence_key.resolve()
    assert paths["verifier"] == trust_root / "verifier.pem"
    assert paths["trust"] == trust_root / "trusted-inputs.json"
    assert (trust_root / "policy/acceptance.json").read_bytes() == policy
    assert not (output / "keys").exists()


def test_prepare_rejects_incoherent_or_shared_external_trust(
    example: Any,
    inputs: Path,
    tmp_path: Path,
) -> None:
    common = (
        inputs,
        _inspection(),
        "sha256:" + "a" * 64,
        ("hf://owner/baseline@rev", "hf://owner/subject@rev"),
    )
    key = tmp_path / "shared.pem"
    example._key(key)

    with pytest.raises(ValueError, match="must be supplied together"):
        example._prepare(
            common[0],
            tmp_path / "partial-output",
            *common[1:],
            evidence_signing_key=key,
        )
    with pytest.raises(ValueError, match="cannot use ephemeral mode"):
        example._prepare(
            common[0],
            tmp_path / "mixed-output",
            *common[1:],
            evidence_signing_key=key,
            verifier_signing_key=key,
            trust_root=tmp_path / "mixed-trust",
        )
    with pytest.raises(ValueError, match="caller-owned"):
        example._prepare(
            common[0],
            tmp_path / "missing-output",
            *common[1:],
            ephemeral_trust_root=False,
        )

    trust_root = tmp_path / "trust" / "shared"
    trust_root.parent.mkdir()
    with pytest.raises(ValueError, match="must be distinct"):
        example._prepare(
            common[0],
            tmp_path / "shared-output",
            *common[1:],
            evidence_signing_key=key,
            verifier_signing_key=key,
            trust_root=trust_root,
            ephemeral_trust_root=False,
        )


def test_prepare_refuses_existing_output_and_non_object_policy(
    example: Any, inputs: Path, tmp_path: Path
) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="output already exists"):
        example._prepare(
            inputs,
            existing,
            _inspection(),
            "sha256:" + "a" * 64,
            ("baseline", "subject"),
        )

    missing = tmp_path / "missing-output"
    linked = tmp_path / "linked-output"
    linked.symlink_to(missing, target_is_directory=True)
    with pytest.raises(FileExistsError, match="output already exists"):
        example._prepare(
            inputs,
            linked,
            _inspection(),
            "sha256:" + "a" * 64,
            ("baseline", "subject"),
        )
    assert not missing.exists()

    (inputs / "policy.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        example._prepare(
            inputs,
            tmp_path / "output",
            _inspection(),
            "sha256:" + "a" * 64,
            ("baseline", "subject"),
        )


@pytest.mark.parametrize(
    "policy",
    (
        '{"resolved_policy":{"metrics":{"exact_match":{}}}}',
        '{"resolved_policy":{"metrics":{"exact_match":{"minimum_side_accuracy":0.39}}}}',
    ),
)
def test_prepare_requires_signed_side_floor(
    example: Any, inputs: Path, tmp_path: Path, policy: str
) -> None:
    (inputs / "policy.json").write_text(policy, encoding="utf-8")
    with pytest.raises(ValueError, match="minimum_side_accuracy"):
        example._prepare(
            inputs,
            tmp_path / "output-floor",
            _inspection(),
            "sha256:" + "a" * 64,
            ("baseline", "subject"),
        )


def test_run_main_rejects_non_cuda_devices(example: Any, tmp_path: Path) -> None:
    assert (
        example.main(
            [
                "--runtime-image",
                "sha256:" + "a" * 64,
                "--resource-root",
                str(tmp_path / "unused"),
                "--baseline-locator",
                "baseline",
                "--subject-locator",
                "subject",
                "--baseline-device",
                "cpu",
            ]
        )
        == 2
    )


def test_run_main_rejects_incoherent_trust_modes(example: Any, tmp_path: Path) -> None:
    common = [
        "--runtime-image",
        "sha256:" + "a" * 64,
        "--resource-root",
        str(tmp_path / "unused"),
        "--baseline-locator",
        "baseline",
        "--subject-locator",
        "subject",
    ]
    key = tmp_path / "key.pem"

    assert example.main([*common, "--evidence-signing-key", str(key)]) == 2
    assert (
        example.main(
            [
                *common,
                "--evidence-signing-key",
                str(key),
                "--verifier-signing-key",
                str(key),
                "--trust-root",
                str(tmp_path / "trust"),
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    assert (
        example.main([*common, "--ephemeral-trust-root", "--baseline-device", "cpu"])
        == 2
    )


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_execute_runs_preflight_evaluate_verify_report_with_provider_resources(
    example: Any,
    inputs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
) -> None:
    paths = {
        name: tmp_path / name
        for name in ("request", "evidence", "signer", "trust", "receipt", "report")
    }
    report = paths["evidence"] / "reports/evaluation.report.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        '{"baseline":{"mean_score":0.5},'
        '"subject":{"mean_score":0.49},"verdict":"pass"}\n',
        encoding="utf-8",
    )
    paths["receipt"].write_text(
        '{"statement":{"verdict":{"ok":true,"integrity_ok":true,'
        '"policy_verdict":"pass"}}}\n',
        encoding="utf-8",
    )
    paths["report"].write_text("<html>comparison</html>\n", encoding="utf-8")
    calls: list[tuple[list[str], dict[str, str]]] = []

    def run(
        command: list[str], *, check: bool, environment: dict[str, str], **_options: Any
    ) -> subprocess.CompletedProcess[str]:
        assert check
        calls.append((command, environment))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(example, "run_bounded_command", run)
    digest = "sha256:" + "a" * 64
    example._execute(
        inputs, paths, digest, digest, ("cuda:0", "cuda:1"), container_engine
    )
    assert len(calls) == 4
    assert "--preflight" in calls[0][0] and calls[0][0][3] == "evaluate"
    assert "--preflight" not in calls[1][0] and calls[1][0][3] == "evaluate"
    assert calls[2][0][3] == "verify" and "--trust-profile" in calls[2][0]
    assert calls[3][0][3] == "report"
    for command, environment in calls[:2]:
        assert command[command.index("--container-engine") + 1] == container_engine
        assert command[command.index("--baseline-runtime-device") + 1] == "cuda:0"
        assert command[command.index("--subject-runtime-device") + 1] == "cuda:1"
        assert environment["INVARLOCK_TENSORRT_LLM_RESOURCE_ROOT"] == str(inputs)

    report.write_text(
        '{"baseline":{"mean_score":0.39},'
        '"subject":{"mean_score":0.49},"verdict":"pass"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="baseline engine solved fewer"):
        example._execute(
            inputs, paths, digest, digest, ("cuda:0", "cuda:1"), container_engine
        )

    paths["receipt"].unlink()
    with pytest.raises(ValueError, match="missing verified outputs"):
        example._execute(
            inputs, paths, digest, digest, ("cuda:0", "cuda:1"), container_engine
        )

    paths["receipt"].write_text("{}\n", encoding="utf-8")
    report.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid outputs"):
        example._execute(
            inputs, paths, digest, digest, ("cuda:0", "cuda:1"), container_engine
        )


@pytest.mark.parametrize(
    ("report", "receipt", "message"),
    (
        (
            {
                "baseline": {"mean_score": 0.5},
                "subject": {"mean_score": 0.5},
                "verdict": "fail",
            },
            {
                "statement": {
                    "verdict": {
                        "ok": True,
                        "integrity_ok": True,
                        "policy_verdict": "pass",
                    }
                }
            },
            "policy verdict",
        ),
        (
            {
                "baseline": {"mean_score": 0.5},
                "subject": {"mean_score": 0.5},
                "verdict": "pass",
            },
            {"statement": {"verdict": {"ok": False}}},
            "did not verify",
        ),
        (
            {
                "baseline": {"mean_score": 0.5},
                "subject": {"mean_score": 0.1},
                "verdict": "pass",
            },
            {
                "statement": {
                    "verdict": {
                        "ok": True,
                        "integrity_ok": True,
                        "policy_verdict": "pass",
                    }
                }
            },
            "subject engine solved fewer",
        ),
    ),
)
def test_execute_rejects_false_green_transaction_outputs(
    example: Any,
    inputs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report: dict[str, object],
    receipt: dict[str, object],
    message: str,
) -> None:
    paths = {
        name: tmp_path / name
        for name in ("request", "evidence", "signer", "trust", "receipt", "report")
    }
    report_path = paths["evidence"] / "reports/evaluation.report.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    paths["receipt"].write_text(json.dumps(receipt), encoding="utf-8")
    paths["report"].write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(example, "run_bounded_command", lambda *args, **kwargs: None)
    digest = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match=message):
        example._execute(inputs, paths, digest, digest, ("cuda:0", "cuda:1"))


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
@pytest.mark.parametrize("engine_source", ["cli", "environment"])
def test_main_is_one_inspect_prepare_execute_transaction(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
    engine_source: str,
) -> None:
    observed: list[str] = []
    selected: list[str] = []
    monkeypatch.setenv(
        "INVARLOCK_CONTAINER_ENGINE",
        container_engine if engine_source == "environment" else "invalid-ignored",
    )
    digest = "sha256:" + "a" * 64
    paths = {name: inputs / name for name in ("evidence", "receipt")}
    monkeypatch.setattr(
        example,
        "_inspect",
        lambda *args: (
            selected.append(args[-1]),
            observed.append("inspect"),
            _inspection(),
        )[-1],
    )
    monkeypatch.setattr(
        example,
        "_prepare",
        lambda *_args, **_kwargs: observed.append("prepare") or paths,
    )
    monkeypatch.setattr(
        example,
        "_execute",
        lambda *args: (selected.append(args[-1]), observed.append("execute")),
    )
    assert (
        example.main(
            [
                "--runtime-image",
                digest,
                "--resource-root",
                str(inputs),
                "--baseline-locator",
                "hf://baseline@rev",
                "--subject-locator",
                "hf://subject@rev",
                "--ephemeral-trust-root",
                *(
                    ["--container-engine", container_engine]
                    if engine_source == "cli"
                    else []
                ),
            ]
        )
        == 0
    )
    assert observed == ["inspect", "prepare", "execute"]
    assert selected == [container_engine, container_engine]


def test_image_probe_uses_core_provider_and_official_runner(
    monkeypatch: pytest.MonkeyPatch, inputs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    packages = {
        name: ModuleType(name)
        for name in (
            "invarlock.runtime_providers._tensorrt_llm_execution",
            "invarlock.runtime_providers.tensorrt_llm",
            "invarlock.runtime_providers.tensorrt_llm_session",
        )
    }

    class Bindings:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    class Provider:
        def inspect_runtime_spec(self, bindings: Any, **settings: Any) -> Any:
            role = bindings.engine_bundle_path.name.split("-", 1)[0]
            return SimpleNamespace(model_id=role, settings=settings)

        def identify_artifact(self, spec: Any) -> Any:
            return spec

    packages[
        "invarlock.runtime_providers._tensorrt_llm_execution"
    ].official_tensorrt_llm_runner_path = lambda: Path("/runner")  # type: ignore[attr-defined]
    packages["invarlock.runtime_providers.tensorrt_llm"].TensorRTLLMProvider = Provider  # type: ignore[attr-defined]
    packages[
        "invarlock.runtime_providers.tensorrt_llm_session"
    ].TensorRTLLMRuntimeBindings = Bindings  # type: ignore[attr-defined]
    for name, module in packages.items():
        monkeypatch.setitem(sys.modules, name, module)
    import invarlock.runtime_security_helpers as security

    monkeypatch.setattr(security, "strict_container_boundary_present", lambda: True)
    monkeypatch.setattr(
        "invarlock.core.runtime_provider.artifact_identity_sha256",
        lambda _value: "7" * 64,
    )
    digest = "sha256:" + "a" * 64
    monkeypatch.setenv("INVARLOCK_CONTAINER_EXECUTION", "1")
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE", digest)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE_DIGEST", digest)
    helper = _load(
        "tensorrt_integration_inspect",
        Path(__file__).resolve().parents[2]
        / "examples/integrations/tensorrt-llm/engine_inspect.py",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "engine_inspect.py",
            "--resource-root",
            str(inputs),
            "--context-length",
            "128",
            "--max-output-tokens",
            "2",
            "--timeout-seconds",
            "30",
        ],
    )
    helper.main()
    output = json.loads(capsys.readouterr().out)
    assert output["baseline"]["model_id"] == "baseline"
    assert output["subject"]["model_id"] == "subject"

    monkeypatch.setattr(helper, "strict_container_boundary_present", lambda: False)
    with pytest.raises(SystemExit, match="container boundary"):
        helper.main()
    monkeypatch.setattr(helper, "strict_container_boundary_present", lambda: True)
    monkeypatch.setenv("INVARLOCK_RUNTIME_IMAGE", "runtime:mutable")
    with pytest.raises(SystemExit, match="authenticated digest"):
        helper.main()


@pytest.mark.parametrize("module_name", ["example", "showcase"])
def test_tensorrt_rejects_invalid_engine_environment_before_work(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    inputs: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = request.getfixturevalue(module_name)
    monkeypatch.setenv("INVARLOCK_CONTAINER_ENGINE", "unsupported")
    monkeypatch.setattr(
        module,
        "run_bounded_command",
        lambda *_a, **_kw: pytest.fail("invalid engine reached subprocess"),
    )
    arguments = (
        []
        if module_name == "showcase"
        else [
            "--runtime-image",
            "sha256:" + "a" * 64,
            "--resource-root",
            str(inputs),
            "--baseline-locator",
            "baseline",
            "--subject-locator",
            "subject",
            "--ephemeral-trust-root",
        ]
    )
    assert module.main(arguments) == 2
    assert "container engine must be docker or podman" in capsys.readouterr().err


def test_tensorrt_helpers_reject_unknown_engine_before_launch(
    example: Any,
    showcase: Any,
    inputs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module in (example, showcase):
        monkeypatch.setattr(
            module,
            "run_bounded_command",
            lambda *_a, **_kw: pytest.fail("invalid engine reached subprocess"),
        )
    digest = "sha256:" + "a" * 64
    with pytest.raises(ValueError, match="container engine"):
        example._inspect(inputs, digest, digest, "cuda:0", "unknown")
    with pytest.raises(ValueError, match="container engine"):
        example._execute(inputs, {}, digest, digest, ("cuda:0", "cuda:1"), "unknown")
    paths = showcase._create_workspace(tmp_path / "invalid-engine")
    with pytest.raises(ValueError, match="container engine"):
        showcase._container_build(
            paths, role="baseline", device="0", image=digest, container_engine="unknown"
        )
    assert not (paths.work / "baseline").exists()


@pytest.mark.parametrize("failure", ["unavailable", "cdi", "timeout", "output_limit"])
def test_prepared_engine_failure_never_falls_back_or_publishes(
    example: Any,
    inputs: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    calls: list[list[str]] = []

    def run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if failure == "cdi":
            return subprocess.CompletedProcess(
                command, 1, "", "unresolvable CDI device nvidia.com/gpu=0"
            )
        raise RuntimeError(f"engine inspection {failure}")

    monkeypatch.setattr(example, "run_bounded_command", run)
    monkeypatch.setattr(
        example,
        "_prepare",
        lambda *_a, **_kw: pytest.fail("failed inspection published outputs"),
    )
    assert (
        example.main(
            [
                "--container-engine",
                "podman",
                "--runtime-image",
                "sha256:" + "a" * 64,
                "--resource-root",
                str(inputs),
                "--baseline-locator",
                "baseline",
                "--subject-locator",
                "subject",
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    assert len(calls) == 1 and calls[0][0] == "podman"
    assert "FAIL" in capsys.readouterr().err
    assert not (inputs / example._REQUEST).exists()
    assert not (inputs / example._EVIDENCE).exists()

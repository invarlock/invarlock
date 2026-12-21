from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import cast

import pytest
import yaml

import invarlock.evaluation_oci as evaluation_oci
from invarlock.cli.runtime_profile import resolve_runtime_profile
from invarlock.evaluation_oci import (
    OciEvaluationError,
    OciWorkerLimits,
    evaluation_request_execution_mode,
    launch_from_resolved_config,
    preflight_oci_launch,
)
from tests.runtime._support_oci import _BASELINE_DIGEST, _SUBJECT_DIGEST, _launch

_BASELINE_CONFIG_ID = "sha256:" + "c" * 64
_SUBJECT_CONFIG_ID = "sha256:" + "d" * 64


def _inspection(
    *, config_id: str, repo_digests: tuple[str, ...] = ()
) -> evaluation_oci._LocalImageInspection:  # noqa: SLF001
    return evaluation_oci._LocalImageInspection(  # noqa: SLF001
        config_id=config_id,
        repo_digests=repo_digests,
    )


def _tag_inspection(
    image: str, digest: str, *, config_id: str
) -> evaluation_oci._LocalImageInspection:  # noqa: SLF001
    repository = (
        image.rsplit("@", 1)[0]
        if "@" in image
        else evaluation_oci._tag_repository(image)  # noqa: SLF001
    )
    return _inspection(
        config_id=config_id,
        repo_digests=(f"{repository}@{digest}",),
    )


def _request_file(path: Path, *, mode: str = "run") -> Path:
    side = {
        "artifact": {
            "path": "models/model",
            "model_id": "local/model",
            "locator": "artifact:local-model",
        },
        "runtime": {"provider": "hf_transformers", "settings": {}},
    }
    dataset: object = {
        "path": "inputs/records.jsonl",
        "sha256": "a" * 64,
        "format": "jsonl",
        "name": "local-test",
        "split": "validation",
        "input_field": "prompt",
        "expected_output_field": "expected",
        "id_field": "id",
    }
    execution: dict[str, object] = {"mode": mode}
    if mode == "import":
        side["artifact"].pop("path")
        dataset = "inputs/schedule.json"
        imported = {
            "identity": "imports/identity.json",
            "receipt": "imports/receipt.json",
            "observation": "imports/observation.json",
            "run_report": "imports/report.json",
            "runtime_manifest": "imports/runtime.manifest.json",
            "runtime_config": "imports/runtime.json",
        }
        execution.update(
            {
                "records": "imports/records.json",
                "schedule": "inputs/schedule.json",
                "baseline": json.loads(json.dumps(imported)),
                "subject": json.loads(json.dumps(imported)),
            }
        )
    payload = {
        "format_version": "invarlock/evaluation-request-v1",
        "comparison": {
            "baseline": json.loads(json.dumps(side)),
            "subject": json.loads(json.dumps(side)),
            "dataset": dataset,
            "policy": "inputs/policy.json",
            "task": "text_causal",
            "metric": "exact_match",
        },
        "execution": execution,
        "output": {"evidence": "artifacts/evidence"},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_preflight_inspects_pinned_images_without_starting_containers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch = _launch()
    observed: list[str] = []

    def inspect_image(_engine: str, image: str) -> evaluation_oci._LocalImageInspection:  # noqa: SLF001
        observed.append(image)
        return _inspection(
            config_id=(_BASELINE_CONFIG_ID if "hf" in image else _SUBJECT_CONFIG_ID),
            repo_digests=(image,),
        )

    monkeypatch.setattr(evaluation_oci, "_inspect_local_image", inspect_image)
    monkeypatch.setattr(
        evaluation_oci.shutil, "which", lambda name, **_kwargs: f"/bin/{name}"
    )
    monkeypatch.setattr(
        evaluation_oci.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("container command must not run"),
    )

    assert preflight_oci_launch(launch) == {
        "baseline": _BASELINE_DIGEST,
        "subject": _SUBJECT_DIGEST,
    }
    assert observed == [launch.baseline.image_ref, launch.subject.image_ref]


def test_execution_mode_dispatch_uses_strict_bounded_yaml(tmp_path: Path) -> None:
    assert (
        evaluation_request_execution_mode(_request_file(tmp_path / "run.yaml")) == "run"
    )
    assert (
        evaluation_request_execution_mode(
            _request_file(tmp_path / "import.yaml", mode="import")
        )
        == "import"
    )
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text("execution:\n  mode: run\nexecution:\n  mode: import\n")
    assert evaluation_request_execution_mode(duplicate) is None


def test_launch_has_ergonomic_same_image_default_and_independent_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation_oci.shutil, "which", lambda name, **_kwargs: f"/bin/{name}"
    )
    monkeypatch.setattr(
        evaluation_oci,
        "_inspect_local_image",
        lambda _engine, image: _tag_inspection(
            image,
            _SUBJECT_DIGEST if "trt" in image else _BASELINE_DIGEST,
            config_id=(_SUBJECT_CONFIG_ID if "trt" in image else _BASELINE_CONFIG_ID),
        ),
    )
    common = launch_from_resolved_config(
        resolve_runtime_profile(
            None,
            explicit={
                "container_engine": "docker",
                "runtime_image": "registry.example/runtime:local",
                "runtime_image_digest": _BASELINE_DIGEST,
            },
            environment={},
        )
    )
    assert common.baseline.image_ref == common.subject.image_ref
    assert common.baseline.image_digest == common.subject.image_digest

    split = launch_from_resolved_config(
        resolve_runtime_profile(
            None,
            explicit={
                "container_engine": "podman",
                "runtime_image": "registry.example/hf:local",
                "runtime_image_digest": _BASELINE_DIGEST,
                "subject_runtime_image": "registry.example/trt:local",
                "subject_runtime_image_digest": _SUBJECT_DIGEST,
                "baseline_runtime_device": "cpu",
                "subject_runtime_device": "cuda:2",
            },
            environment={},
        )
    )
    assert split.baseline.image_digest == _BASELINE_DIGEST
    assert split.subject.image_digest == _SUBJECT_DIGEST
    assert split.baseline.image_ref == f"registry.example/hf@{_BASELINE_DIGEST}"
    assert split.subject.image_ref == f"registry.example/trt@{_SUBJECT_DIGEST}"
    assert split.subject.device == "cuda:2"

    bounded = launch_from_resolved_config(
        resolve_runtime_profile(
            None,
            explicit={
                "container_engine": "docker",
                "runtime_image": "registry.example/hf:local",
                "runtime_image_digest": _BASELINE_DIGEST,
                "runtime_cpus": "7.5",
                "runtime_memory_mib": "16384",
                "runtime_user": "12001:12001",
            },
            environment={},
        )
    )
    assert bounded.worker_limits == OciWorkerLimits(
        cpus="7.5", memory_mib=16384, user="12001:12001"
    )

    embedded_side = launch_from_resolved_config(
        resolve_runtime_profile(
            None,
            explicit={
                "container_engine": "docker",
                "runtime_image": "registry.example/hf:local",
                "runtime_image_digest": _BASELINE_DIGEST,
                "subject_runtime_image": f"registry.example/trt@{_SUBJECT_DIGEST}",
                "subject_runtime_image_digest": _SUBJECT_DIGEST,
            },
            environment={},
        )
    )
    assert embedded_side.subject.image_digest == _SUBJECT_DIGEST

    with pytest.raises(OciEvaluationError, match="digest"):
        launch_from_resolved_config(
            resolve_runtime_profile(
                None,
                explicit={
                    "container_engine": "docker",
                    "runtime_image": "registry.example/runtime:latest",
                },
                environment={},
            )
        )

    monkeypatch.setattr(
        evaluation_oci,
        "_inspect_local_image",
        lambda _engine, image: _tag_inspection(
            image, _SUBJECT_DIGEST, config_id=_SUBJECT_CONFIG_ID
        ),
    )
    with pytest.raises(OciEvaluationError, match="supplied repository manifest"):
        launch_from_resolved_config(
            resolve_runtime_profile(
                None,
                explicit={
                    "container_engine": "docker",
                    "runtime_image": "registry.example/runtime:local",
                    "runtime_image_digest": _BASELINE_DIGEST,
                },
                environment={},
            )
        )


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"runtime_cpus": ""}, "runtime CPU limit"),
        ({"runtime_memory_mib": ""}, "runtime memory limit"),
        ({"runtime_user": ""}, "runtime user"),
    ],
)
def test_launch_rejects_explicit_empty_worker_limit_overrides(
    monkeypatch: pytest.MonkeyPatch,
    override: dict[str, str],
    message: str,
) -> None:
    monkeypatch.setattr(
        evaluation_oci.shutil, "which", lambda name, **_kwargs: f"/bin/{name}"
    )
    monkeypatch.setattr(
        evaluation_oci,
        "_inspect_local_image",
        lambda _engine, image: _tag_inspection(
            image, _BASELINE_DIGEST, config_id=_BASELINE_CONFIG_ID
        ),
    )

    with pytest.raises(OciEvaluationError, match=message):
        launch_from_resolved_config(
            resolve_runtime_profile(
                None,
                explicit={
                    "container_engine": "docker",
                    "runtime_image": "registry.example/runtime:local",
                    "runtime_image_digest": _BASELINE_DIGEST,
                    **override,
                },
                environment={},
            )
        )


def test_launch_ignores_live_worker_limit_environment_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation_oci.shutil, "which", lambda name, **_kwargs: f"/bin/{name}"
    )
    monkeypatch.setattr(
        evaluation_oci,
        "_inspect_local_image",
        lambda _engine, image: _tag_inspection(
            image, _BASELINE_DIGEST, config_id=_BASELINE_CONFIG_ID
        ),
    )
    monkeypatch.setenv(evaluation_oci.RUNTIME_CPUS_ENV, "")
    monkeypatch.setenv(evaluation_oci.RUNTIME_MEMORY_MIB_ENV, "")
    monkeypatch.setenv(evaluation_oci.RUNTIME_USER_ENV, "")

    launch = launch_from_resolved_config(
        resolve_runtime_profile(
            None,
            explicit={
                "container_engine": "docker",
                "runtime_image": "registry.example/runtime:local",
                "runtime_image_digest": _BASELINE_DIGEST,
            },
            environment={},
        )
    )
    assert launch.worker_limits == OciWorkerLimits(
        cpus="4", memory_mib=65536, user="65532:65532"
    )


@pytest.mark.parametrize(
    ("payload", "expected_config_id"),
    [
        (
            [
                {
                    "Id": _BASELINE_CONFIG_ID,
                    "RepoDigests": [
                        f"registry.example/other@{_SUBJECT_DIGEST}",
                        f"registry.example/runtime@{_BASELINE_DIGEST}",
                    ],
                }
            ],
            _BASELINE_CONFIG_ID,
        ),
        (
            {
                "Id": _BASELINE_CONFIG_ID.removeprefix("sha256:"),
                "RepoDigests": [f"localhost/runtime@{_BASELINE_DIGEST}"],
            },
            _BASELINE_CONFIG_ID,
        ),
    ],
)
def test_image_inspection_parses_bounded_docker_and_podman_json_with_argv_only(
    monkeypatch: pytest.MonkeyPatch,
    payload: object,
    expected_config_id: str,
) -> None:
    observed: dict[str, object] = {}

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        observed["command"] = command
        observed["kwargs"] = kwargs
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(payload).encode("utf-8"),
            stderr=b"",
        )

    monkeypatch.setattr(evaluation_oci, "_run_bounded_command", run)
    image = "registry.example:5000/team/runtime:candidate"

    inspected = evaluation_oci._inspect_local_image(  # noqa: SLF001
        "/usr/bin/container-engine",
        image,
    )

    assert inspected.config_id == expected_config_id
    assert observed["command"] == [
        "/usr/bin/container-engine",
        "image",
        "inspect",
        image,
    ]
    keywords = cast(dict[str, object], observed["kwargs"])
    assert keywords["timeout_seconds"] == 30
    assert keywords["stdout_limit"] == evaluation_oci._MAX_IMAGE_INSPECT_BYTES


def test_tag_resolution_selects_matching_repository_manifest_not_first_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspection = _inspection(
        config_id=_BASELINE_CONFIG_ID,
        repo_digests=(
            f"registry.example/unrelated@{_BASELINE_DIGEST}",
            f"registry.example/runtime@{_SUBJECT_DIGEST}",
            f"registry.example/runtime@{_BASELINE_DIGEST}",
        ),
    )
    monkeypatch.setattr(
        evaluation_oci,
        "_inspect_local_image",
        lambda _engine, _image: inspection,
    )

    assert (
        evaluation_oci._portable_image_ref(  # noqa: SLF001
            "registry.example/runtime:candidate",
            _BASELINE_DIGEST,
            engine_path="/usr/bin/docker",
        )
        == f"registry.example/runtime@{_BASELINE_DIGEST}"
    )


def test_repository_manifest_resolution_rejects_wrong_repo_or_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspection = _inspection(
        config_id=_BASELINE_CONFIG_ID,
        repo_digests=(
            f"registry.example/unrelated@{_BASELINE_DIGEST}",
            f"registry.example/runtime@{_SUBJECT_DIGEST}",
        ),
    )
    monkeypatch.setattr(
        evaluation_oci,
        "_inspect_local_image",
        lambda _engine, _image: inspection,
    )

    with pytest.raises(OciEvaluationError, match="does not resolve"):
        evaluation_oci._portable_image_ref(  # noqa: SLF001
            "registry.example/runtime:candidate",
            _BASELINE_DIGEST,
            engine_path="/usr/bin/docker",
        )
    with pytest.raises(OciEvaluationError, match="manifest.*do not agree"):
        evaluation_oci._portable_image_ref(  # noqa: SLF001
            f"registry.example/runtime@{_BASELINE_DIGEST}",
            _BASELINE_DIGEST,
            engine_path="/usr/bin/docker",
        )


def test_local_config_id_mode_is_explicit_and_preflight_returns_declared_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation_oci,
        "_inspect_local_image",
        lambda _engine, _image: _inspection(config_id=_BASELINE_CONFIG_ID),
    )
    monkeypatch.setattr(
        evaluation_oci.shutil, "which", lambda name, **_kwargs: f"/bin/{name}"
    )

    launch = launch_from_resolved_config(
        resolve_runtime_profile(
            None,
            explicit={
                "container_engine": "docker",
                "runtime_image": _BASELINE_CONFIG_ID,
                "runtime_image_digest": _BASELINE_CONFIG_ID,
            },
            environment={},
        )
    )

    assert launch.baseline.image_ref == _BASELINE_CONFIG_ID
    assert preflight_oci_launch(launch) == {
        "baseline": _BASELINE_CONFIG_ID,
        "subject": _BASELINE_CONFIG_ID,
    }

    monkeypatch.setattr(
        evaluation_oci,
        "_inspect_local_image",
        lambda _engine, _image: _inspection(
            config_id=_BASELINE_CONFIG_ID,
            repo_digests=(),
        ),
    )
    with pytest.raises(OciEvaluationError, match="use the config ID as both"):
        evaluation_oci._portable_image_ref(  # noqa: SLF001
            "runtime:local",
            _BASELINE_CONFIG_ID,
            engine_path="/usr/bin/docker",
        )


def test_image_inspection_and_launch_inputs_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation_oci,
        "_run_bounded_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            evaluation_oci.OciEvaluationError("timed out")
        ),
    )
    with pytest.raises(OciEvaluationError, match="could not be inspected locally"):
        evaluation_oci._inspect_local_image(  # noqa: SLF001
            "/usr/bin/docker", "runtime:local"
        )

    monkeypatch.setattr(
        evaluation_oci,
        "_run_bounded_command",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            ["docker", "image", "inspect"],
            1,
            stdout=b"",
            stderr=b"image is missing",
        ),
    )
    with pytest.raises(OciEvaluationError, match="image is missing"):
        evaluation_oci._inspect_local_image(  # noqa: SLF001
            "/usr/bin/docker", "runtime:local"
        )

    monkeypatch.setattr(
        evaluation_oci,
        "_run_bounded_command",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            ["docker", "image", "inspect"],
            0,
            stdout=b"x" * (evaluation_oci._MAX_IMAGE_INSPECT_BYTES + 1),  # noqa: SLF001
            stderr=b"",
        ),
    )
    with pytest.raises(OciEvaluationError, match="bounded size limit"):
        evaluation_oci._inspect_local_image(  # noqa: SLF001
            "/usr/bin/docker", "runtime:local"
        )

    with pytest.raises(OciEvaluationError, match="lowercase sha256"):
        evaluation_oci._portable_image_ref(
            "runtime:local", "sha256:BAD", engine_path="/usr/bin/docker"
        )
    with pytest.raises(OciEvaluationError, match="portable OCI reference"):
        evaluation_oci._portable_image_ref(
            " runtime:local", _BASELINE_DIGEST, engine_path="/usr/bin/docker"
        )
    with pytest.raises(OciEvaluationError, match="do not agree"):
        evaluation_oci._portable_image_ref(
            _SUBJECT_DIGEST, _BASELINE_DIGEST, engine_path="/usr/bin/docker"
        )
    with pytest.raises(OciEvaluationError, match="do not agree"):
        evaluation_oci._portable_image_ref(
            f"registry.example/runtime@{_SUBJECT_DIGEST}",
            _BASELINE_DIGEST,
            engine_path="/usr/bin/docker",
        )

    with pytest.raises(OciEvaluationError, match="docker or podman"):
        evaluation_oci._engine_binary("containerd")
    monkeypatch.setattr(evaluation_oci.shutil, "which", lambda _name: None)
    with pytest.raises(OciEvaluationError, match="not available"):
        evaluation_oci._engine_binary("docker")
    with pytest.raises(OciEvaluationError, match="must be cpu, cuda"):
        evaluation_oci._device("metal", label="baseline runtime device")
    with pytest.raises(OciEvaluationError, match="auto, python, or nvidia"):
        evaluation_oci._entrypoint("shell", label="baseline entrypoint")

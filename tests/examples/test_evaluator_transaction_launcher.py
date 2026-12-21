from __future__ import annotations

import hashlib
import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519

from examples.integrations.evaluator_transaction.build_attestation import (
    make_evaluator_build_attestation,
    sign_evaluator_build_attestation,
    write_evaluator_build_attestation,
)
from tests.examples._support_evaluator_transaction import (
    ROOT,
    transaction_module,
)


def _launcher_module() -> ModuleType:
    return importlib.reload(
        importlib.import_module("examples.integrations.evaluator_transaction.launcher")
    )


def test_worker_module_resolves_siblings_without_the_checkout_on_pythonpath() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "evaluator_transaction.cli", "worker", "--help"],
        cwd=ROOT / "examples/integrations",
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--role" in result.stdout


@pytest.mark.parametrize("evaluator", ["inspect-ai", "openai-evals"])
def test_evaluator_transaction_worker_images_include_flat_script_dependencies(
    evaluator: str,
) -> None:
    dockerfile = (ROOT / "examples/integrations" / evaluator / "Dockerfile").read_text(
        encoding="utf-8"
    )

    for helper in (
        "bounded_command.py",
        "trust_material.py",
        "local_registry.py",
        "launch.py",
    ):
        assert f"COPY examples/integrations/{helper}" in dockerfile
        assert f"/opt/invarlock/examples/{helper}" in dockerfile
    assert "COPY examples/integrations/evaluator_transaction" in dockerfile
    assert "/opt/invarlock/examples/evaluator_transaction" in dockerfile


@pytest.mark.parametrize(
    "evaluator", ["lm-evaluation-harness", "inspect-ai", "openai-evals"]
)
def test_evaluator_image_copy_inputs_are_explicitly_allowlisted(evaluator: str) -> None:
    dockerfile = (ROOT / "examples/integrations" / evaluator / "Dockerfile").read_text(
        encoding="utf-8"
    )
    rules = set((ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines())
    sources = [
        source
        for line in dockerfile.replace("\\\n", " ").splitlines()
        if line.startswith("COPY ")
        for source in shlex.split(line)[1:-1]
    ]
    assert sources
    for source in sources:
        path = ROOT / source
        assert path.exists(), f"{evaluator} COPY input does not exist: {source}"
        rule = f"!{source}/**" if path.is_dir() else f"!{source}"
        assert rule in rules, f"{evaluator} COPY input is not allowlisted: {source}"


def test_child_image_config_rejects_uncontracted_runtime_changes() -> None:
    from examples.integrations.launch import (
        _require_child_image_config,
        _require_child_image_layers,
    )

    base = {
        "Cmd": ["python"],
        "Env": ["SAFE=1"],
        "Labels": {"base": "1"},
        "User": "65532:65532",
        "WorkingDir": "/opt/invarlock",
    }
    child = {
        **base,
        "User": "0:0",
        "Env": ["SAFE=1", "ALLOWED=1"],
        "Labels": {"base": "1", "allowed": "1"},
    }

    with pytest.raises(RuntimeError, match="'User'"):
        _require_child_image_config(
            base,
            child,
            allowed_environment={"ALLOWED"},
            allowed_labels={"allowed"},
        )
    _require_child_image_config(
        base,
        {**base, "WorkingDir": "/opt/invarlock/examples"},
        allowed_environment=set(),
        allowed_labels=set(),
        expected_working_directory="/opt/invarlock/examples",
    )
    with pytest.raises(RuntimeError, match="working directory"):
        _require_child_image_config(
            base,
            {**base, "WorkingDir": "/tmp"},
            allowed_environment=set(),
            allowed_labels=set(),
            expected_working_directory="/opt/invarlock/examples",
        )

    base_layers = ("sha256:" + "a" * 64, "sha256:" + "b" * 64)
    _require_child_image_layers(
        base_layers,
        (*base_layers, "sha256:" + "c" * 64, "sha256:" + "d" * 64),
    )
    with pytest.raises(RuntimeError, match="derive from the authenticated base"):
        _require_child_image_layers(base_layers, base_layers)
    with pytest.raises(RuntimeError, match="derive from the authenticated base"):
        _require_child_image_layers(
            base_layers,
            (base_layers[0], "sha256:" + "c" * 64, base_layers[1]),
        )


def test_runtime_image_inspection_requires_and_dispatches_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    image = "sha256:" + ("d" * 64)
    lock = "sha256:" + ("e" * 64)
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        module,
        "inspect_evaluator_image",
        lambda **kwargs: captured.update(kwargs),
    )

    module._inspect_runtime_image(
        "docker",
        image,
        "inspect-ai",
        lock,
        source_commit="c" * 40,
        base_image_id="sha256:" + "a" * 64,
        build_attestation=tmp_path / "attestation.json",
        builder_public_key=module.ed25519.Ed25519PrivateKey.generate().public_key(),
    )

    assert captured["image"] == image
    assert captured["lock_sha256"] == lock
    assert captured["expected_entrypoint"] == (
        "python",
        "-m",
        "evaluator_transaction.cli",
        "worker",
    )


@pytest.mark.parametrize("inspection_prefix", ["sha256:", ""])
def test_shared_image_inspection_rechecks_the_signed_oci_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inspection_prefix: str
) -> None:
    from examples.integrations import launch as shared_launch

    image = "sha256:" + "a" * 64
    base = "sha256:" + "b" * 64
    layer = "sha256:" + "c" * 64
    source = "sha256:" + "d" * 64
    lock = "sha256:" + "e" * 64
    commit = "f" * 40
    entrypoint = ("python", "-m", "evaluator_transaction.cli", "worker")
    config = {
        "Entrypoint": list(entrypoint),
        "Labels": {
            "org.invarlock.example.base-image-id": base,
            "org.invarlock.example.evaluator": "inspect-ai",
            "org.invarlock.example.evaluator-version": "0.3.263",
            "org.invarlock.example.evaluator-lock-sha256": lock,
            "org.invarlock.example.source-commit": commit,
            "org.invarlock.example.source-bundle-sha256": source,
        },
    }
    signing_key = ed25519.Ed25519PrivateKey.generate()
    attestation = make_evaluator_build_attestation(
        evaluator="inspect-ai",
        evaluator_version="0.3.263",
        runtime_image_id=image,
        base_image_id=base,
        source_commit=commit,
        source_bundle_sha256=source,
        lock_sha256=lock,
        entrypoint=entrypoint,
        base_layers=[base],
        image_layers=[base, layer],
        config=config,
    )
    attestation_path = tmp_path / "attestation.json"
    write_evaluator_build_attestation(
        attestation_path, sign_evaluator_build_attestation(attestation, signing_key)
    )

    def fake_run(
        command: list[str], *, cwd: Path, capture_output: bool = False
    ) -> subprocess.CompletedProcess[str]:
        del cwd, capture_output
        template = command[4]
        if template == "{{.Id}}":
            stdout = inspection_prefix + image.removeprefix("sha256:")
        elif "RootFS.Layers" in template:
            stdout = json.dumps([base, layer] if command[-1] == image else [base])
        elif template == "{{json .Config}}":
            stdout = json.dumps(config)
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(shared_launch, "_run", fake_run)
    observed = shared_launch.inspect_evaluator_image(
        engine="docker",
        image=image,
        repository=tmp_path,
        attestation_path=attestation_path,
        evaluator="inspect-ai",
        evaluator_version="0.3.263",
        lock_sha256=lock,
        expected_entrypoint=entrypoint,
        source_commit=commit,
        base_image_id=base,
        builder_public_key=signing_key.public_key(),
    )

    assert observed["statement"] == attestation


def test_evaluator_transaction_image_validation_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = transaction_module()
    key = ed25519.Ed25519PrivateKey.generate().public_key()
    kwargs = {
        "image": "sha256:" + "a" * 64,
        "selected": "inspect-ai",
        "lock_digest": "sha256:" + "b" * 64,
        "source_commit": "c" * 40,
        "base_image_id": "sha256:" + "d" * 64,
        "build_attestation": tmp_path / "attestation.json",
        "builder_public_key": key,
    }
    for field, value, message in (
        ("engine", "containerd", "docker or podman"),
        ("source_commit", "bad", "full lowercase"),
        ("base_image_id", "latest", "immutable"),
    ):
        with pytest.raises(module.BridgeError, match=message):
            call = {**kwargs, field: value} if field != "engine" else kwargs
            module._inspect_runtime_image(
                value if field == "engine" else "docker", **call
            )
    monkeypatch.setattr(
        module,
        "inspect_evaluator_image",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("bad image")),
    )
    with pytest.raises(module.BridgeError, match="did not authenticate"):
        module._inspect_runtime_image("docker", **kwargs)


@pytest.mark.parametrize("inspection_prefix", ["sha256:", ""])
def test_launcher_returns_the_verified_child_image_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inspection_prefix: str
) -> None:
    launcher = _launcher_module()
    from examples.integrations import launch as shared_launch

    base_id = "sha256:" + "a" * 64
    child_id = "sha256:" + "b" * 64
    commit = "c" * 40
    base_layers = ["sha256:" + "1" * 64]
    child_layers = base_layers + ["sha256:" + digit * 64 for digit in "23456789"]
    base_config = {
        "ArgsEscaped": False,
        "Cmd": ["/bin/sh"],
        "Entrypoint": None,
        "Env": ["BASE_SETTING=preserved"],
        "Labels": {"base-setting": "preserved"},
        "OnBuild": None,
        "Shell": ["/bin/sh"],
        "StopSignal": "SIGTERM",
        "User": "",
        "WorkingDir": "/",
    }
    child_config = {
        **base_config,
        "WorkingDir": "/opt/invarlock/examples",
        "Entrypoint": [
            "python",
            "-m",
            "evaluator_transaction.cli",
            "worker",
        ],
        "Env": [
            "BASE_SETTING=preserved",
            "INVARLOCK_EVALUATOR=inspect-ai",
            "INVARLOCK_EVALUATOR_LOCK_SHA256=" + "sha256:" + "f" * 64,
        ],
        "Labels": {
            "base-setting": "preserved",
            "org.invarlock.example.base-image-id": base_id,
            "org.invarlock.example.evaluator": "inspect-ai",
            "org.invarlock.example.evaluator-version": "0.3.263",
            "org.invarlock.example.evaluator-lock-sha256": "sha256:" + "f" * 64,
            "org.invarlock.example.evaluator-runtime": "cpu",
            "org.invarlock.example.source-commit": commit,
            "org.invarlock.example.source-bundle-sha256": "sha256:"
            + hashlib.sha256(b"test-source").hexdigest(),
        },
    }
    lock_digest = (
        "sha256:"
        + hashlib.sha256((ROOT / launcher.LOCKS["inspect-ai"]).read_bytes()).hexdigest()
    )
    child_config["Env"][2] = "INVARLOCK_EVALUATOR_LOCK_SHA256=" + lock_digest
    child_config["Labels"]["org.invarlock.example.evaluator-lock-sha256"] = lock_digest
    calls: list[list[str]] = []
    monkeypatch.setattr(shared_launch, "_require_committed_checkout", lambda _r: commit)
    monkeypatch.setattr(
        shared_launch, "_runtime_image", lambda **_kwargs: (base_id, base_id)
    )

    def fake_run(
        command: list[str], *, cwd: Path, stdin_path: Path | None = None
    ) -> str:
        calls.append(command)
        if command[:2] == ["git", "archive"]:
            output = next(
                Path(value.removeprefix("--output="))
                for value in command
                if value.startswith("--output=")
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"test-source")
            return ""
        if command[:3] == ["docker", "image", "inspect"]:
            template = command[4]
            if "RootFS.Layers" in template:
                return json.dumps(
                    base_layers if command[-1] == base_id else child_layers
                )
            if template == "{{json .Config}}":
                return json.dumps(
                    base_config if command[-1] == base_id else child_config
                )
            if template == "{{.Id}}":
                return inspection_prefix + (
                    base_id if "example-runtime" in command[-1] else child_id
                ).removeprefix("sha256:")
            if "base-image-id" in template:
                return base_id
            if "evaluator-lock-sha256" in template:
                return lock_digest
            if "org.invarlock.example.evaluator" in template:
                return "inspect-ai"
        if command[:2] == ["docker", "build"]:
            Path(command[command.index("--iidfile") + 1]).write_text(
                child_id + "\n", encoding="ascii"
            )
        return ""

    result = launcher._build_image(
        "inspect-ai",
        launcher.REPOSITORY,
        tmp_path / "build",
        "docker",
        builder_signing_key=launcher.ed25519.Ed25519PrivateKey.generate(),
        cleanup_tags=[],
        runner=fake_run,
    )

    build = next(command for command in calls if command[:2] == ["docker", "build"])
    assert "--pull=false" in build
    assert "--iidfile" in build
    assert result == (child_id, commit, base_id)
    build_tag = build[build.index("--tag") + 1]
    assert build_tag.startswith("invarlock-inspect-ai-evaluator:" + commit[:12])
    assert any(
        command[-1] == build_tag
        for command in calls
        if command[:3] == ["docker", "image", "inspect"]
    )


def test_launcher_cleanup_removes_only_tags_that_still_name_owned_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = _launcher_module()
    calls: list[list[str]] = []

    def fake_run(
        command: list[str], *, cwd: Path, stdin_path: Path | None = None
    ) -> str:
        calls.append(command)
        if command[:3] == ["docker", "image", "inspect"]:
            return {
                "invarlock-base:owned": "sha256:" + "a" * 64,
                "invarlock-child:owned": "sha256:" + "b" * 64,
            }[command[-1]]
        return ""

    monkeypatch.setattr(launcher, "run", fake_run)
    launcher.remove_owned_image_tags(
        launcher.run,
        "docker",
        ROOT,
        [
            launcher.OwnedImageTag("invarlock-base:owned", "sha256:" + "a" * 64),
            launcher.OwnedImageTag("invarlock-base:owned", "sha256:" + "a" * 64),
            launcher.OwnedImageTag("invarlock-child:owned", "sha256:" + "b" * 64),
        ],
    )

    assert calls == [
        ["docker", "image", "inspect", "--format", "{{.Id}}", "invarlock-base:owned"],
        ["docker", "image", "rm", "invarlock-base:owned"],
        ["docker", "image", "inspect", "--format", "{{.Id}}", "invarlock-child:owned"],
        ["docker", "image", "rm", "invarlock-child:owned"],
    ]


def test_launcher_cleanup_refuses_a_reassigned_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = _launcher_module()
    calls: list[list[str]] = []

    def fake_run(
        command: list[str], *, cwd: Path, stdin_path: Path | None = None
    ) -> str:
        calls.append(command)
        return "sha256:" + "b" * 64

    with pytest.raises(RuntimeError, match="ownership changed"):
        launcher.remove_owned_image_tags(
            fake_run,
            "docker",
            ROOT,
            [launcher.OwnedImageTag("invarlock-base:owned", "sha256:" + "a" * 64)],
        )

    assert not any(command[:3] == ["docker", "image", "rm"] for command in calls)


def test_launcher_cleanup_refuses_conflicting_ownership_records() -> None:
    launcher = _launcher_module()
    calls: list[list[str]] = []

    def fake_run(command: list[str], *, cwd: Path) -> str:
        calls.append(command)
        return ""

    with pytest.raises(RuntimeError, match="conflicting owned image identities"):
        launcher.remove_owned_image_tags(
            fake_run,
            "docker",
            ROOT,
            [
                launcher.OwnedImageTag("shared", "sha256:" + "a" * 64),
                launcher.OwnedImageTag("shared", "sha256:" + "b" * 64),
            ],
        )

    assert calls == []


def test_launcher_records_only_a_tag_created_for_the_built_image() -> None:
    launcher = _launcher_module()

    def missing_tag(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("No such image")

    with pytest.raises(RuntimeError, match="temporary image tag was not created"):
        launcher.record_owned_image_tag(
            missing_tag,
            "docker",
            "invarlock-base:owned",
            "sha256:" + "a" * 64,
            ROOT,
        )

    with pytest.raises(RuntimeError, match="does not name the image built"):
        launcher.record_owned_image_tag(
            lambda *_args, **_kwargs: "sha256:" + "b" * 64,
            "docker",
            "invarlock-base:owned",
            "sha256:" + "a" * 64,
            ROOT,
        )


def test_launcher_cleanup_ignores_absent_tags_and_reports_engine_failures() -> None:
    launcher = _launcher_module()
    calls: list[list[str]] = []
    image_id = "sha256:" + "a" * 64

    def fake_run(command: list[str], *, cwd: Path) -> str:
        calls.append(command)
        tag = command[-1]
        if command[:3] == ["docker", "image", "inspect"]:
            if tag == "absent":
                raise RuntimeError("No such object")
            if tag == "inspect-failed":
                raise RuntimeError("daemon unavailable")
            return image_id
        if tag == "remove-failed":
            raise RuntimeError("permission denied")
        return ""

    with pytest.raises(RuntimeError) as raised:
        launcher.remove_owned_image_tags(
            fake_run,
            "docker",
            ROOT,
            [
                launcher.OwnedImageTag("absent", image_id),
                launcher.OwnedImageTag("inspect-failed", image_id),
                launcher.OwnedImageTag("remove-failed", image_id),
            ],
        )

    diagnostic = str(raised.value)
    assert "inspect-failed: daemon unavailable" in diagnostic
    assert "remove-failed: permission denied" in diagnostic
    assert ["docker", "image", "rm", "absent"] not in calls
    assert ["docker", "image", "rm", "inspect-failed"] not in calls


def test_evaluator_transaction_launcher_bounds_child_output_and_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _launcher_module()
    monkeypatch.setattr(launcher, "_COMMAND_STDOUT_LIMIT", 16)
    with pytest.raises(RuntimeError, match="stdout limit exceeded"):
        launcher.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.write('x' * 100)",
            ],
            cwd=tmp_path,
        )

    monkeypatch.setattr(launcher, "_COMMAND_TIMEOUT_SECONDS", 1)
    with pytest.raises(RuntimeError, match="timed out"):
        launcher.run(
            [sys.executable, "-c", "import time; time.sleep(2)"],
            cwd=tmp_path,
        )


def _launcher_args(tmp_path: Path, workspace: Path) -> list[str]:
    return [
        "--workspace",
        str(workspace),
        "--evidence-signing-key",
        str(tmp_path / "evidence.pem"),
        "--verifier-signing-key",
        str(tmp_path / "verifier.pem"),
        "--trust-root",
        str(tmp_path / "trust-root"),
        "--builder-signing-key",
        str(tmp_path / "builder.pem"),
        "--builder-public-key",
        str(tmp_path / "builder-public.pem"),
    ]


def _stub_builder_keys(launcher: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    key = ed25519.Ed25519PrivateKey.generate()
    monkeypatch.setattr(launcher, "load_builder_signing_key", lambda _path: key)
    monkeypatch.setattr(
        launcher, "load_builder_public_key", lambda _path: key.public_key()
    )
    monkeypatch.setattr(launcher, "require_builder_key_pair", lambda *_args: None)


def test_evaluator_transaction_launcher_entrypoint_covers_success_and_cleanup_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    launcher = _launcher_module()
    args = _launcher_args(tmp_path, tmp_path / "workspace")
    existing = tmp_path / "existing"
    existing.mkdir()
    existing_args = _launcher_args(tmp_path, existing)
    assert launcher.main("inspect-ai", existing_args) == 2

    linked = tmp_path / "linked"
    linked.symlink_to(tmp_path / "missing-workspace", target_is_directory=True)
    linked_args = _launcher_args(tmp_path, linked)
    assert launcher.main("inspect-ai", linked_args) == 2

    cleanup: list[list[str]] = []
    commands: list[list[str]] = []
    _stub_builder_keys(launcher, monkeypatch)
    monkeypatch.setattr(
        launcher,
        "_build_image",
        lambda _evaluator, _repository, _build, _engine, **kwargs: (
            kwargs["cleanup_tags"].append(
                launcher.OwnedImageTag("owned-tag", "sha256:" + "a" * 64)
            )
            or ("sha256:" + "a" * 64, "c" * 40, "sha256:" + "b" * 64)
        ),
    )
    monkeypatch.setattr(
        launcher,
        "run",
        lambda command, **_kwargs: (
            commands.append(command)
            or (
                "Evidence: complete"
                if "examples.integrations.evaluator_transaction.cli"
                in " ".join(command)
                else ""
            )
        ),
    )
    monkeypatch.setattr(
        launcher,
        "remove_owned_image_tags",
        lambda _run, _engine, _repo, tags: cleanup.append(list(tags)),
    )
    result = launcher.main(
        "inspect-ai",
        [
            "--container-engine",
            "podman",
            "--corpus-profile",
            "deployment",
            "--allow-policy-fail",
            *args,
        ],
    )
    assert result == 0
    assert cleanup == [[launcher.OwnedImageTag("owned-tag", "sha256:" + "a" * 64)]]
    assert any("model_inputs.py" in " ".join(command) for command in commands)
    completion = next(
        command
        for command in commands
        if "examples.integrations.evaluator_transaction.cli" in " ".join(command)
    )
    assert completion[completion.index("--device") + 1] == "cuda"
    assert completion[completion.index("--evaluator") + 1] == "inspect-ai"
    assert completion[completion.index("--runtime-image") + 1] == "sha256:" + "a" * 64
    assert "--builder-signing-key" not in completion
    assert "--allow-policy-fail" in completion
    assert "Complete integration workspace" in capsys.readouterr().out


def test_evaluator_transaction_launcher_reports_build_and_cleanup_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    launcher = _launcher_module()
    common = _launcher_args(tmp_path, tmp_path / "workspace")
    _stub_builder_keys(launcher, monkeypatch)
    monkeypatch.setattr(
        launcher,
        "_build_image",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("build failed")),
    )
    monkeypatch.setattr(launcher, "remove_owned_image_tags", lambda *_args: None)
    assert launcher.main("inspect-ai", common) == 2

    workspace = tmp_path / "cleanup-workspace"
    monkeypatch.setattr(
        launcher,
        "_build_image",
        lambda *_args, **_kwargs: (
            "sha256:" + "a" * 64,
            "c" * 40,
            "sha256:" + "b" * 64,
        ),
    )
    monkeypatch.setattr(
        launcher,
        "run",
        lambda command, **_kwargs: (
            "done"
            if "examples.integrations.evaluator_transaction.cli" in " ".join(command)
            else ""
        ),
    )
    monkeypatch.setattr(
        launcher,
        "remove_owned_image_tags",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("cleanup failed")),
    )
    cleanup_args = _launcher_args(tmp_path, workspace)
    assert launcher.main("inspect-ai", cleanup_args) == 2
    captured = capsys.readouterr()
    assert "build failed" in captured.err
    assert "cleanup failed" in captured.err
    assert "Complete integration workspace" not in captured.out
    assert "done" not in captured.out


def test_evaluator_transaction_launcher_command_and_inspection_helpers_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _launcher_module()
    assert launcher.run([sys.executable, "-c", "print('ok')"], cwd=tmp_path) == "ok"
    source = tmp_path / "source"
    source.write_bytes(b"input")
    assert (
        launcher.run(
            [
                sys.executable,
                "-c",
                "import sys; print(sys.stdin.buffer.read().decode())",
            ],
            cwd=tmp_path,
            stdin_path=source,
        )
        == "input"
    )
    with pytest.raises(RuntimeError, match="could not start"):
        launcher.run([str(tmp_path / "missing")], cwd=tmp_path)
    with pytest.raises(RuntimeError, match="status 3"):
        launcher.run([sys.executable, "-c", "import sys; sys.exit(3)"], cwd=tmp_path)

    monkeypatch.setattr(launcher, "run", lambda *_args, **_kwargs: "not-json")
    with pytest.raises(RuntimeError, match="not JSON"):
        launcher.inspect_image_layers(launcher.run, "docker", "image", tmp_path)
    monkeypatch.setattr(launcher, "run", lambda *_args, **_kwargs: "{}")
    with pytest.raises(RuntimeError, match="inspection is invalid"):
        launcher.inspect_image_layers(launcher.run, "docker", "image", tmp_path)

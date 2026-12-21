from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from tests._support_scripts import load_script
from tests.examples._support_lm_evaluation_harness import (
    EXAMPLE,
    ROOT,
)

DOCKERFILE = EXAMPLE.with_name("Dockerfile")
LAUNCHER = EXAMPLE.with_name("launch.py")


def _launcher_module() -> ModuleType:
    return load_script("lm_eval_launcher", LAUNCHER)


def _launcher_args(tmp_path: Path) -> list[str]:
    values: list[str] = []
    for name in ("evidence", "verifier", "builder"):
        path = tmp_path / f"launcher-{name}.pem"
        key = ed25519.Ed25519PrivateKey.generate()
        path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        values.extend((f"--{name}-signing-key", str(path)))
        if name == "builder":
            public = path.with_name("launcher-builder-public.pem")
            public.write_bytes(
                key.public_key().public_bytes(
                    serialization.Encoding.PEM,
                    serialization.PublicFormat.SubjectPublicKeyInfo,
                )
            )
            values.extend(("--builder-public-key", str(public)))
    trust_root = tmp_path / "launcher-trust-root"
    values.extend(("--trust-root", str(trust_root)))
    return values


def _stub_images(
    module: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    inspection_prefix: str = "sha256:",
    failure: str | None = None,
) -> list[list[str]]:
    from examples.integrations import launch as shared_launch

    base_id = "sha256:" + ("a" * 64)
    final_id = "sha256:" + ("b" * 64)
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
        "Entrypoint": [
            "python",
            "/opt/invarlock/examples/lm-evaluation-harness-example.py",
            "worker",
        ],
        "Labels": {
            "base-setting": "preserved",
            "org.invarlock.example.base-image-id": base_id,
            "org.invarlock.example.source-commit": "c" * 40,
            "org.invarlock.example.source-bundle-sha256": "sha256:"
            + hashlib.sha256(b"test-source").hexdigest(),
            "org.invarlock.example.evaluator": "lm-evaluation-harness",
            "org.invarlock.example.evaluator-version": "0.4.12+invarlock.exactmatch.1",
            "org.invarlock.example.evaluator-lock-sha256": "sha256:"
            + hashlib.sha256(
                (
                    ROOT / "requirements/workflows/lm-evaluation-harness-py312.txt"
                ).read_bytes()
            ).hexdigest(),
            "org.invarlock.example.evaluator-runtime": "cpu",
        },
    }
    changes = {
        "wrong-entrypoint": {
            "Entrypoint": ["python", "-m", "evaluator_transaction.cli", "worker"]
        },
        "extra-environment": {
            "Env": [
                "BASE_SETTING=preserved",
                "INVARLOCK_EVALUATOR=lm-evaluation-harness",
            ]
        },
        "changed-working-directory": {"WorkingDir": "/opt/invarlock/examples"},
    }
    child_config.update(changes.get(failure or "", {}))
    commands: list[list[str]] = []
    monkeypatch.setattr(
        shared_launch, "_require_committed_checkout", lambda _root: "c" * 40
    )
    monkeypatch.setattr(
        shared_launch,
        "_runtime_image",
        lambda **_kwargs: (base_id, base_id),
    )

    def fake_run(
        command: list[str], *, cwd: Path, stdin_path: Path | None = None
    ) -> str:
        commands.append(command)
        if "archive" in command:
            output = next(
                Path(value.removeprefix("--output="))
                for value in command
                if value.startswith("--output=")
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"test-source")
        if command[:3] == ["docker", "image", "inspect"]:
            if "RootFS.Layers" in command[4]:
                layers = ["sha256:" + digit * 64 for digit in "123456789ab"]
                if command[-1] == base_id or failure == "no-child-layer":
                    return json.dumps(layers[:1])
                if failure == "wrong-base-layers":
                    layers[0] = "sha256:" + "d" * 64
                return json.dumps(layers)
            if command[4] == "{{json .Config}}":
                return json.dumps(
                    base_config if command[-1] == base_id else child_config
                )
            if command[4] == "{{.Id}}" and not command[-1].startswith("sha256:"):
                return inspection_prefix + (
                    base_id if "example-runtime" in command[-1] else final_id
                ).removeprefix("sha256:")
            if "org.invarlock.example.base-image-id" in " ".join(command):
                return (
                    "sha256:" + "d" * 64 if failure == "wrong-base-label" else base_id
                )
            if failure == "wrong-inspected-id":
                return base_id
            return inspection_prefix + final_id.removeprefix("sha256:")
        if "model_inputs.py" in " ".join(command):
            prepared = tmp_path / "journey/prepared"
            for role in ("baseline", "subject"):
                (prepared / f"evaluation/models/{role}").mkdir(parents=True)
            (prepared / "evaluation/inputs").mkdir(parents=True)
            (prepared / "evaluation/inputs/records.jsonl").write_text("{}\n")
        if "example.py" in " ".join(command):
            return "transaction complete"
        if command[:2] == ["docker", "build"]:
            assert stdin_path == tmp_path / "journey/build/harness-source.tar"
            assert command[-1] == "-"
            Path(command[command.index("--iidfile") + 1]).write_text(
                "mutable-tag" if failure == "mutable-image" else final_id + "\n",
                encoding="ascii",
            )
        return ""

    monkeypatch.setattr(module, "run", fake_run)
    return commands


@pytest.mark.parametrize("inspection_prefix", ["sha256:", ""])
def test_launcher_runs_workers_in_restricted_inspected_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inspection_prefix: str
) -> None:
    module = _launcher_module()
    commands = _stub_images(
        module, tmp_path, monkeypatch, inspection_prefix=inspection_prefix
    )
    base_id = "sha256:" + "a" * 64
    final_id = "sha256:" + "b" * 64
    assert (
        module.main(
            [
                "--workspace",
                str(tmp_path / "journey"),
                "--allow-policy-fail",
                *_launcher_args(tmp_path),
            ]
        )
        == 0
    )
    workers = [
        command for command in commands if command[:3] == ["docker", "run", "--rm"]
    ]
    assert workers == []
    completion = next(
        command for command in commands if "example.py" in " ".join(command)
    )
    assert completion[completion.index("--runtime-image") + 1] == final_id
    assert "--evaluator" not in completion
    assert "--builder-signing-key" not in completion
    assert "--source-commit" in completion
    assert "--base-image-id" in completion
    assert "--allow-policy-fail" in completion
    build = next(command for command in commands if command[:2] == ["docker", "build"])
    base_argument = next(
        argument for argument in build if argument.startswith("BASE_IMAGE=")
    )
    assert base_argument.startswith(
        "BASE_IMAGE=invarlock-example-runtime:cccccccccccc-"
    )
    assert "--iidfile" in build
    assert any(
        command[-1].startswith("invarlock-lm-eval-example:cccccccccccc-")
        for command in commands
        if command[:3] == ["docker", "image", "inspect"]
    )
    assert f"BASE_IMAGE_ID={base_id}" in build
    assert f"BASE_IMAGE={base_id}" not in build
    base_layer_inspections = [
        command
        for command in commands
        if command[:3] == ["docker", "image", "inspect"]
        and command[-1] == base_id
        and "RootFS.Layers" in command[4]
    ]
    assert len(base_layer_inspections) == 1
    assert any(
        "org.invarlock.example.base-image-id" in " ".join(command)
        for command in commands
    )
    preparation = next(
        command for command in commands if "model_inputs.py" in " ".join(command)
    )
    assert preparation[preparation.index("--runtime-image") + 1] == final_id


def test_lm_launcher_bounds_command_output_and_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _launcher_module()
    monkeypatch.setattr(module.launcher, "_COMMAND_STDOUT_LIMIT", 8)
    with pytest.raises(RuntimeError, match="stdout limit exceeded"):
        module.run(
            [sys.executable, "-c", "print('x' * 100)"],
            cwd=tmp_path,
        )
    monkeypatch.setattr(module.launcher, "_COMMAND_TIMEOUT_SECONDS", 1)
    with pytest.raises(RuntimeError, match="timed out"):
        module.run(
            [sys.executable, "-c", "import time; time.sleep(2)"],
            cwd=tmp_path,
        )


def test_launcher_command_runner_and_existing_workspace_fail_closed(
    tmp_path: Path,
) -> None:
    module = _launcher_module()

    assert module.run([sys.executable, "-c", "print('ok')"], cwd=tmp_path) == "ok"
    input_file = tmp_path / "stdin.bin"
    input_file.write_bytes(b"exact source bytes")
    assert (
        module.run(
            [
                sys.executable,
                "-c",
                "import sys; print(len(sys.stdin.buffer.read()))",
            ],
            cwd=tmp_path,
            stdin_path=input_file,
        )
        == "18"
    )
    with pytest.raises(RuntimeError, match="failed"):
        module.run(
            [sys.executable, "-c", "import sys; print('failed'); sys.exit(3)"],
            cwd=tmp_path,
        )
    existing = tmp_path / "existing"
    existing.mkdir()
    assert module.main(["--workspace", str(existing), *_launcher_args(tmp_path)]) == 2
    linked = tmp_path / "linked"
    linked.symlink_to(tmp_path / "missing-workspace", target_is_directory=True)
    assert module.main(["--workspace", str(linked), *_launcher_args(tmp_path)]) == 2


def test_launcher_checks_builder_pair_before_creating_workspace(tmp_path: Path) -> None:
    module = _launcher_module()
    workspace = tmp_path / "workspace"
    args = _launcher_args(tmp_path)
    args[args.index("--builder-signing-key") + 1] = str(
        tmp_path / "launcher-evidence.pem"
    )
    with pytest.raises(
        RuntimeError, match="builder signing and public keys do not match"
    ):
        module.main(["--workspace", str(workspace), *args])
    assert not workspace.exists()


def test_launcher_rejects_unsupported_profile_and_incompatible_device(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _launcher_module()
    workspace = tmp_path / "workspace"
    args = ["--workspace", str(workspace), *_launcher_args(tmp_path)]
    with pytest.raises(SystemExit) as failure:
        module.main([*args, "--corpus-profile", "deployment"])
    assert failure.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert not workspace.exists()
    assert module.main([*args, "--device", "cuda"]) == 2
    assert "require different runtimes" in capsys.readouterr().err
    assert not (workspace / "build").exists()


def test_launcher_canonicalizes_default_workspace_before_source_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _launcher_module()
    from examples.integrations import launch as shared_launch

    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    observed: list[Path] = []
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **_kwargs: str(alias))
    monkeypatch.setattr(
        shared_launch, "_require_committed_checkout", lambda _root: "c" * 40
    )

    def stop(**arguments: object) -> tuple[str, str]:
        observed.append(Path(arguments["build_root"]))
        raise RuntimeError("stop after canonical workspace check")

    monkeypatch.setattr(shared_launch, "_runtime_image", stop)
    assert module.main(_launcher_args(tmp_path)) == 2
    assert observed == [real.resolve() / "build"]


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("mutable-image", "did not publish an immutable image ID"),
        ("wrong-base-label", "does not bind the inspected base image ID"),
        ("wrong-base-layers", "does not derive from the authenticated base"),
        ("no-child-layer", "does not derive from the authenticated base"),
        ("wrong-entrypoint", "entrypoint does not match its contract"),
        ("extra-environment", "environment does not preserve the authenticated base"),
        ("changed-working-directory", "field 'WorkingDir' does not match"),
        ("wrong-inspected-id", "identity file disagrees with inspection"),
    ],
)
def test_launcher_rejects_image_identity_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _launcher_module()
    commands = _stub_images(module, tmp_path, monkeypatch, failure=failure)
    workspace = tmp_path / "journey"
    assert module.main(["--workspace", str(workspace), *_launcher_args(tmp_path)]) == 2
    assert message in capsys.readouterr().err
    assert not (workspace / "build/evaluator-build-attestation.json").exists()
    assert not any(command[0] == sys.executable for command in commands)


def test_container_recipe_pins_the_harness_and_real_worker() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")

    lock = ROOT / "requirements/workflows/lm-evaluation-harness-py312.txt"
    upstream = ROOT / "requirements/workflows/lm-evaluation-harness-upstream-wheel.txt"

    assert "lm-evaluation-harness-py312.txt" in dockerfile
    assert "lm-evaluation-harness-upstream-wheel.txt" in dockerfile
    assert "build_cache_free_lm_eval_wheel.py" in dockerfile
    assert "--require-hashes" in dockerfile
    assert "python -m pip check" in dockerfile
    assert "download.pytorch.org/whl/cu" not in dockerfile
    assert 'pip install --no-compile "lm_eval' not in dockerfile
    assert "lm-eval==" not in lock.read_text(encoding="utf-8")
    assert "sqlitedict==" not in lock.read_text(encoding="utf-8")
    assert "lm-eval==0.4.12" in upstream.read_text(encoding="utf-8")
    assert "--hash=sha256:" in lock.read_text(encoding="utf-8")
    assert "org.invarlock.example.base-image-id" in dockerfile
    assert "lm-evaluation-harness-example.py" in dockerfile
    for source in (
        "!requirements/workflows/lm-evaluation-harness-py312.txt",
        "!requirements/workflows/lm-evaluation-harness-upstream-wheel.txt",
        "!scripts/security/build_cache_free_lm_eval_wheel.py",
        "!examples/integrations/lm-evaluation-harness/example.py",
    ):
        assert source in dockerignore

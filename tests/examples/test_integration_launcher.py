from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.integrations import launch, local_registry
from examples.integrations import run as integration
from tests._support_compact_model import install_tiny_compact_profile

ZERO_DIGEST = "sha256:" + ("0" * 64)


def test_execute_invokes_public_commands_and_checks_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = integration._paths(tmp_path)
    report = paths.evidence / "reports/evaluation.report.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps({"comparison": {"value": 0.75}, "verdict": "pass"}),
        encoding="utf-8",
    )
    commands: list[list[str]] = []
    monkeypatch.setattr(integration, "_run", lambda command: commands.append(command))

    integration._execute(
        paths,
        container_engine="docker",
        runtime_image="example:current",
        runtime_image_digest=ZERO_DIGEST,
        runtime_device="cpu",
    )

    assert [command[3] for command in commands] == ["evaluate", "verify", "report"]
    assert "--trust-profile" in commands[1]
    assert "--html" in commands[2]

    report.write_text(
        json.dumps({"comparison": {"value": "bad"}, "verdict": "pass"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="did not produce a passing ratio"):
        integration._execute(
            paths,
            container_engine="docker",
            runtime_image="example:current",
            runtime_image_digest=ZERO_DIGEST,
            runtime_device="cpu",
        )


def test_command_runner_surfaces_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        integration,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 3, stdout="out\n", stderr="bad\n"
        ),
    )
    with pytest.raises(RuntimeError, match="status 3"):
        integration._run(["false"])


def test_command_runner_accepts_success_and_handles_empty_diagnostic(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        integration,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout="done\n", stderr=""
        ),
    )
    integration._run(["true"])
    assert "done" in capsys.readouterr().out

    monkeypatch.setattr(
        integration,
        "run_bounded_command",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 3, stdout="", stderr=""
        ),
    )
    with pytest.raises(RuntimeError, match="status 3"):
        integration._run(["false"])


def test_run_main_prepare_only_and_input_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_tiny_compact_profile(integration, monkeypatch)
    prepared = integration.main(
        [
            "hf-transformers",
            "--workspace",
            str(tmp_path / "prepared"),
            "--runtime-image-digest",
            ZERO_DIGEST,
            "--prepare-only",
            "--ephemeral-trust-root",
        ]
    )
    assert prepared == 0

    existing = tmp_path / "existing"
    existing.mkdir()
    assert (
        integration.main(
            [
                "hf-transformers",
                "--workspace",
                str(existing),
                "--runtime-image-digest",
                ZERO_DIGEST,
                "--prepare-only",
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    missing = tmp_path / "missing-prepared"
    linked = tmp_path / "linked-prepared"
    linked.symlink_to(missing, target_is_directory=True)
    assert (
        integration.main(
            [
                "hf-transformers",
                "--workspace",
                str(linked),
                "--runtime-image-digest",
                ZERO_DIGEST,
                "--prepare-only",
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    assert not missing.exists()
    with pytest.raises(SystemExit, match="full execution requires"):
        integration.main(
            [
                "hf-transformers",
                "--workspace",
                str(tmp_path / "missing-image"),
                "--runtime-image-digest",
                ZERO_DIGEST,
                "--ephemeral-trust-root",
            ]
        )


def test_run_main_rejects_incoherent_trust_arguments(tmp_path: Path) -> None:
    common = [
        "hf-transformers",
        "--workspace",
        str(tmp_path / "workspace"),
        "--runtime-image-digest",
        ZERO_DIGEST,
        "--prepare-only",
    ]
    key = tmp_path / "key.pem"
    trust_root = tmp_path / "trust"

    with pytest.raises(SystemExit, match="must be supplied together"):
        integration.main([*common, "--evidence-signing-key", str(key)])
    with pytest.raises(SystemExit, match="caller-owned"):
        integration.main(common)
    with pytest.raises(SystemExit, match="cannot be combined"):
        integration.main(
            [
                *common,
                "--evidence-signing-key",
                str(key),
                "--verifier-signing-key",
                str(key),
                "--trust-root",
                str(trust_root),
                "--ephemeral-trust-root",
            ]
        )


def test_run_main_executes_the_prepared_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_tiny_compact_profile(integration, monkeypatch)
    observed: list[Path] = []
    monkeypatch.setattr(
        integration,
        "_execute",
        lambda paths, **_kwargs: observed.append(paths.root),
    )
    workspace = tmp_path / "executed"
    assert (
        integration.main(
            [
                "hf-transformers",
                "--workspace",
                str(workspace),
                "--runtime-image",
                "runtime@" + ZERO_DIGEST,
                "--runtime-image-digest",
                ZERO_DIGEST,
                "--ephemeral-trust-root",
            ]
        )
        == 0
    )
    assert observed == [workspace]


def test_launch_helpers_require_committed_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = iter(("a" * 40, ""))
    monkeypatch.setattr(launch, "_git", lambda *args: next(replies))
    assert launch._require_committed_checkout(tmp_path) == "a" * 40

    replies = iter(("b" * 40, " M tracked.py"))
    monkeypatch.setattr(launch, "_git", lambda *args: next(replies))
    with pytest.raises(RuntimeError, match="commit or stash"):
        launch._require_committed_checkout(tmp_path)


def _stub_runtime_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    image_prefix: str = "invarlock-example-runtime",
    base_image: str | None = None,
    runtime_image_id: str = "sha256:" + "d" * 64,
    inspected_commit: str = "c" * 40,
) -> tuple[Path, Path, list[list[str]]]:
    """Keep the builder statement independent from the inspected image labels."""
    repository = tmp_path / "repo"
    repository.mkdir()
    build = tmp_path / "build"
    build.mkdir()
    commands: list[list[str]] = []
    monkeypatch.setattr(launch, "_require_committed_checkout", lambda _repo: "c" * 40)
    monkeypatch.setattr(launch, "_git", lambda *args: "1234567890")

    def fake_run(
        command: list[str], *, cwd: Path, capture_output: bool = False
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if "qualification_source.py" in " ".join(command):
            output = json.dumps({"source_bundle_sha256": ZERO_DIGEST})
        elif "authenticated_runtime_build.py" in " ".join(command):
            statement = Path(command[command.index("--statement") + 1])
            statement.write_text(
                json.dumps(
                    {
                        "base_image": base_image,
                        "build_arguments": {},
                        "dockerfile": {
                            "path": "runtime/Dockerfile",
                            "sha256": ZERO_DIGEST,
                        },
                        "format_version": "invarlock/runtime-image-build-v1",
                        "image": f"{image_prefix}:" + "c" * 12,
                        "ok": True,
                        "platform": None,
                        "runtime_image_id": runtime_image_id,
                        "source_bundle_sha256": ZERO_DIGEST,
                        "source_commit": "c" * 40,
                    }
                ),
                encoding="utf-8",
            )
            output = ""
        elif command[1:4] == ["image", "inspect", "--format"]:
            assert command[-1] == runtime_image_id
            output = f"{runtime_image_id}\t{inspected_commit}\t{ZERO_DIGEST}"
        else:
            pytest.fail(f"Unexpected runtime build command {command!r}")
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(launch, "_run", fake_run)
    return repository, build, commands


def test_runtime_image_builds_from_authenticated_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, build, commands = _stub_runtime_build(
        tmp_path, monkeypatch, image_prefix="custom-example"
    )
    image, digest = launch._runtime_image(
        repository=repository,
        build_root=build,
        container_engine="docker",
        dockerfile="runtime/Dockerfile",
        image_prefix="custom-example",
    )
    assert image == "sha256:" + ("d" * 64)
    assert digest == "sha256:" + ("d" * 64)
    assert any("authenticated_runtime_build.py" in " ".join(item) for item in commands)
    build_command = next(
        item for item in commands if "authenticated_runtime_build.py" in " ".join(item)
    )
    assert "runtime/Dockerfile" in build_command
    assert "custom-example:" + "c" * 12 in build_command
    assert build_command[build_command.index("--statement") + 1] == str(
        build / "runtime-build.json"
    )
    assert not any(
        command[:4] == ["docker", "image", "inspect", "--format"]
        and command[-1] == "custom-example:" + "c" * 12
        for command in commands
    )


def test_runtime_image_rejects_source_label_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, build, _ = _stub_runtime_build(
        tmp_path, monkeypatch, inspected_commit="e" * 40
    )
    with pytest.raises(RuntimeError, match="not bound to the source"):
        launch._runtime_image(
            repository=repository,
            build_root=build,
            container_engine="docker",
        )


def test_runtime_image_authenticates_a_layered_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = "registry.example/runtime@sha256:" + ("a" * 64)
    repository, build, commands = _stub_runtime_build(
        tmp_path, monkeypatch, base_image=base
    )
    launch._runtime_image(
        repository=repository,
        build_root=build,
        container_engine="docker",
        dockerfile="runtime/Dockerfile",
        authenticated_base_image=base,
    )
    command = next(
        item for item in commands if "authenticated_runtime_build.py" in " ".join(item)
    )
    assert command[command.index("--require-base-source-labels") + 1] == base
    assert f"RUNTIME_BASE_IMAGE={base}" in command


@pytest.mark.parametrize("inspection_prefix", ["sha256:", ""])
def test_local_image_publication_is_digest_bound_and_disposable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inspection_prefix: str
) -> None:
    commands: list[list[str]] = []
    digest = "sha256:" + ("a" * 64)
    endpoint = "127.0.0.1:49152"
    volume = "invarlock-example-registry-fixed"
    container = volume
    published = f"{endpoint}/example-runtime:{'a' * 12}"
    canonical = f"{endpoint}/example-runtime@{digest}"
    monkeypatch.setattr(local_registry.secrets, "token_hex", lambda _length: "fixed")

    def fake_run(
        command: list[str], *, cwd: Path, capture_output: bool = False
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[1:3] == ["volume", "create"]:
            output = volume
        elif command[1] == "run":
            output = "b" * 64
        elif command[1] == "port":
            output = endpoint
        elif command[1:3] == ["image", "inspect"]:
            output = (
                f'{inspection_prefix}{digest.removeprefix("sha256:")} ["{canonical}"]'
            )
        else:
            output = ""
        if command[1:3] == ["image", "inspect"] and command[4] == "{{.Id}}":
            output = output.split(" ", 1)[0]
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(local_registry, "_run", fake_run)
    with local_registry.published_local_image(
        repository=tmp_path,
        container_engine="docker",
        image=digest,
        image_digest=digest,
        repository_name="example-runtime",
    ) as reference:
        assert reference == canonical
        assert commands[-1][1] == "image"
    run = next(command for command in commands if command[1] == "run")
    assert local_registry.REGISTRY_IMAGE in run
    assert "--read-only" in run
    assert "--cap-drop=ALL" in run
    assert "127.0.0.1::5000" in run
    assert ["docker", "push", published] in commands
    assert commands[-3:] == [
        ["docker", "image", "rm", published],
        ["docker", "container", "rm", "--force", container],
        ["docker", "volume", "rm", "--force", volume],
    ]


def test_local_registry_command_runner_reports_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del monkeypatch
    success = [sys.executable, "-c", "print('ready', end='')"]
    stderr = [
        sys.executable,
        "-c",
        "import sys; print('denied', file=sys.stderr); sys.exit(9)",
    ]
    silent = [sys.executable, "-c", "import sys; sys.exit(7)"]
    assert (
        local_registry._run(success, cwd=tmp_path, capture_output=True).stdout
        == "ready"
    )
    with pytest.raises(RuntimeError, match=r"status 9: .*denied"):
        local_registry._run(stderr, cwd=tmp_path)
    with pytest.raises(RuntimeError, match=r"status 7:"):
        local_registry._run(silent, cwd=tmp_path)
    with pytest.raises(RuntimeError, match="could not start"):
        local_registry._run([str(tmp_path / "missing-command")], cwd=tmp_path)


def test_local_image_publication_cleans_nothing_when_volume_creation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []
    digest = "sha256:" + ("a" * 64)
    monkeypatch.setattr(local_registry.secrets, "token_hex", lambda _length: "fixed")

    def fail_first_command(
        command: list[str], *, cwd: Path, capture_output: bool = False
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        raise OSError("volume creation failed")

    monkeypatch.setattr(local_registry, "_run", fail_first_command)
    with pytest.raises(OSError, match="volume creation failed"):
        with local_registry.published_local_image(
            repository=tmp_path,
            container_engine="docker",
            image=digest,
            image_digest=digest,
            repository_name="example-runtime",
        ):
            raise AssertionError("publication must fail before yielding")
    assert commands == [
        ["docker", "volume", "create", "invarlock-example-registry-fixed"]
    ]


@pytest.mark.parametrize(
    ("failure", "message"),
    (
        ("volume", "unexpected registry volume"),
        ("container", "invalid registry identity"),
        ("endpoint", "invalid registry endpoint"),
        ("large-port", "invalid registry endpoint"),
        ("identity", "changed identity"),
        ("json", "digests are unreadable"),
        ("json-object", "invalid shape"),
        ("digest", "lacks one canonical digest"),
    ),
)
@pytest.mark.parametrize("inspection_prefix", ["sha256:", ""])
def test_local_image_publication_fails_closed_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    message: str,
    inspection_prefix: str,
) -> None:
    commands: list[list[str]] = []
    digest = "sha256:" + ("a" * 64)
    volume = "invarlock-example-registry-fixed"
    endpoint = "127.0.0.1:49152"
    monkeypatch.setattr(local_registry.secrets, "token_hex", lambda _length: "fixed")

    def fake_run(
        command: list[str], *, cwd: Path, capture_output: bool = False
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[1:3] == ["volume", "create"]:
            output = "wrong" if failure == "volume" else volume
        elif command[1] == "run":
            output = "invalid" if failure == "container" else "b" * 64
        elif command[1] == "port":
            if failure == "endpoint":
                output = "0.0.0.0:49152"
            elif failure == "large-port":
                output = "127.0.0.1:99999"
            else:
                output = endpoint
        elif command[1:3] == ["image", "inspect"]:
            observed = "sha256:" + ("b" * 64) if failure == "identity" else digest
            if failure == "json":
                details = "not-json"
            elif failure == "json-object":
                details = "{}"
            elif failure == "digest":
                details = "[]"
            else:
                details = json.dumps([f"{endpoint}/example-runtime@{digest}"])
            output = f"{inspection_prefix}{observed.removeprefix('sha256:')} {details}"
        else:
            output = ""
        if command[1:3] == ["image", "inspect"] and command[4] == "{{.Id}}":
            output = output.split(" ", 1)[0]
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(local_registry, "_run", fake_run)
    with pytest.raises(RuntimeError, match=message):
        with local_registry.published_local_image(
            repository=tmp_path,
            container_engine="docker",
            image=digest,
            image_digest=digest,
            repository_name="example-runtime",
        ):
            raise AssertionError("publication must fail before yielding")
    assert commands[-1] == ["docker", "volume", "rm", "--force", volume]


def test_local_image_publication_supports_podman_and_cleanup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []
    digest = "sha256:" + ("a" * 64)
    endpoint = "127.0.0.1:49152"
    canonical = f"{endpoint}/example-runtime@{digest}"
    monkeypatch.setattr(local_registry.secrets, "token_hex", lambda _length: "fixed")

    def fake_run(
        command: list[str], *, cwd: Path, capture_output: bool = False
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if "remove" in command or "rm" in command:
            raise RuntimeError("cleanup failed")
        if command[1:3] == ["volume", "create"]:
            output = "invarlock-example-registry-fixed"
        elif command[1] == "run":
            output = "b" * 64
        elif command[1] == "port":
            output = endpoint
        elif command[1:3] == ["image", "inspect"]:
            output = f'{digest} ["{canonical}"]'
        else:
            output = ""
        if command[1:3] == ["image", "inspect"] and command[4] == "{{.Id}}":
            output = output.split(" ", 1)[0]
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(local_registry, "_run", fake_run)
    with local_registry.published_local_image(
        repository=tmp_path,
        container_engine="podman",
        image=digest,
        image_digest=digest,
        repository_name="example-runtime",
    ) as reference:
        assert reference == canonical
    assert [
        "podman",
        "push",
        "--tls-verify=false",
        f"{endpoint}/example-runtime:aaaaaaaaaaaa",
    ] in commands
    local_registry._cleanup_command(["podman", "rm", "missing"], cwd=tmp_path)


def test_local_image_publication_rejects_invalid_input_digest(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="sha256 image digest"):
        with local_registry.published_local_image(
            repository=tmp_path,
            container_engine="docker",
            image="not-an-image",
            image_digest="not-a-digest",
            repository_name="example-runtime",
        ):
            raise AssertionError("invalid digest must fail before yielding")


def test_runtime_image_rejects_non_digest_engine_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, build, commands = _stub_runtime_build(
        tmp_path, monkeypatch, runtime_image_id="not-a-digest"
    )
    with pytest.raises(RuntimeError, match="runtime build statement does not bind"):
        launch._runtime_image(
            repository=repository,
            build_root=build,
            container_engine="docker",
        )
    assert not any(command[1:3] == ["image", "inspect"] for command in commands)


def test_launch_main_dispatches_prepare_and_full_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(
        command: list[str], *, cwd: Path, capture_output: bool = False
    ) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(launch, "_run", fake_run)
    assert (
        launch.main(
            [
                "hf-transformers",
                "--prepare-only",
                "--workspace",
                str(tmp_path / "prepare"),
                "--ephemeral-trust-root",
            ]
        )
        == 0
    )
    assert "--prepare-only" in commands[-1]

    disposable = tmp_path / "generated"
    disposable.mkdir()
    monkeypatch.setattr(
        launch.tempfile,
        "mkdtemp",
        lambda *, prefix: str(disposable),
    )
    assert (
        launch.main(["hf-transformers", "--prepare-only", "--ephemeral-trust-root"])
        == 0
    )
    assert commands[-1][commands[-1].index("--workspace") + 1] == str(
        disposable / "transaction"
    )

    runtime_calls: list[dict[str, object]] = []

    def fake_runtime(**kwargs: object) -> tuple[str, str]:
        runtime_calls.append(kwargs)
        return "example:current", "sha256:" + ("e" * 64)

    monkeypatch.setattr(launch, "_runtime_image", fake_runtime)
    assert (
        launch.main(
            [
                "peft-lora",
                "--workspace",
                str(tmp_path / "full"),
                "--runtime-device",
                "cuda:1",
                "--ephemeral-trust-root",
            ]
        )
        == 0
    )
    assert "example:current" in commands[-1]
    assert runtime_calls[0]["dockerfile"] == "runtime/Dockerfile.cuda"
    assert runtime_calls[0]["image_prefix"] == "invarlock-example-runtime-cuda"
    assert commands[-1][commands[-1].index("--runtime-device") + 1] == "cuda:1"

    with pytest.raises(SystemExit):
        launch._parser().parse_args(["hf-transformers", "--runtime-device", "gpu:1"])

    existing = tmp_path / "existing"
    existing.mkdir()
    assert (
        launch.main(
            [
                "hf-transformers",
                "--prepare-only",
                "--workspace",
                str(existing),
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    missing = tmp_path / "missing-workspace"
    linked = tmp_path / "linked-workspace"
    linked.symlink_to(missing, target_is_directory=True)
    assert (
        launch.main(
            [
                "hf-transformers",
                "--prepare-only",
                "--workspace",
                str(linked),
                "--ephemeral-trust-root",
            ]
        )
        == 2
    )
    assert not missing.exists()


def test_launch_runner_reports_subprocess_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del monkeypatch
    failing = [
        sys.executable,
        "-c",
        "import sys; print('failed', file=sys.stderr); sys.exit(7)",
    ]
    with pytest.raises(RuntimeError, match="status 7"):
        launch._run(failing, cwd=tmp_path)

    silent = [sys.executable, "-c", "import sys; sys.exit(9)"]
    with pytest.raises(RuntimeError, match="status 9:"):
        launch._run(silent, cwd=tmp_path)


def test_shared_and_registry_runners_bound_output_and_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launch, "_COMMAND_STDOUT_LIMIT", 8)
    with pytest.raises(RuntimeError, match="stdout limit exceeded"):
        launch._run(
            [sys.executable, "-c", "print('x' * 100)"],
            cwd=tmp_path,
            capture_output=True,
        )
    monkeypatch.setattr(launch, "_COMMAND_TIMEOUT_SECONDS", 1)
    with pytest.raises(RuntimeError, match="timed out"):
        launch._run([sys.executable, "-c", "import time; time.sleep(2)"], cwd=tmp_path)

    monkeypatch.setattr(local_registry, "_COMMAND_OUTPUT_LIMIT", 8)
    with pytest.raises(RuntimeError, match="stdout limit exceeded"):
        local_registry._run(
            [sys.executable, "-c", "print('x' * 100)"],
            cwd=tmp_path,
            capture_output=True,
        )
    monkeypatch.setattr(local_registry, "_COMMAND_TIMEOUT_SECONDS", 1)
    with pytest.raises(RuntimeError, match="timed out"):
        local_registry._run(
            [sys.executable, "-c", "import time; time.sleep(2)"], cwd=tmp_path
        )


def test_shared_runner_success_capture_modes_and_start_failure(tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-c",
        "import sys; print('out'); print('err', file=sys.stderr)",
    ]
    uncaptured = launch._run(command, cwd=tmp_path)
    assert uncaptured.returncode == 0
    assert uncaptured.stdout is None
    captured = launch._run(command, cwd=tmp_path, capture_output=True)
    assert captured.stdout == "out\n"
    assert captured.stderr == "err\n"
    with pytest.raises(RuntimeError, match="could not start"):
        launch._run([str(tmp_path / "missing-command")], cwd=tmp_path)


def test_runtime_image_requires_source_bundle_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    build = tmp_path / "build"
    build.mkdir()
    monkeypatch.setattr(launch, "_require_committed_checkout", lambda _repo: "c" * 40)
    monkeypatch.setattr(
        launch,
        "_run",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 0, stdout="{}", stderr=""
        ),
    )

    with pytest.raises(RuntimeError, match="did not return its digest"):
        launch._runtime_image(
            repository=repository,
            build_root=build,
            container_engine="docker",
        )

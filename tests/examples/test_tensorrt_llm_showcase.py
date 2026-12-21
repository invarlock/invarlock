from __future__ import annotations

import json
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.examples._support_tensorrt_llm import example as example
from tests.examples._support_tensorrt_llm import showcase as showcase


@pytest.fixture
def showcase_trust(example: Any, tmp_path: Path) -> list[str]:
    evidence = tmp_path / "evidence.pem"
    verifier = tmp_path / "verifier.pem"
    example._key(evidence)
    example._key(verifier)
    return [
        "--evidence-signing-key",
        str(evidence),
        "--verifier-signing-key",
        str(verifier),
        "--trust-root",
        str(tmp_path / "trust"),
    ]


def test_showcase_uses_one_pinned_qwen3_family(showcase: Any) -> None:
    assert showcase._MODEL == (
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
    )
    assert showcase._VARIANTS == {"baseline": "none", "subject": "fp8"}


def test_showcase_workspace_download_and_input_materialization(
    showcase: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase")
    assert paths.workspace == tmp_path / "showcase"
    with pytest.raises(FileExistsError, match="already exists"):
        showcase._create_workspace(paths.workspace)

    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    alias_parent = tmp_path / "alias-parent"
    alias_parent.symlink_to(real_parent, target_is_directory=True)
    canonical = showcase._create_workspace(alias_parent / "canonical-showcase")
    assert canonical.workspace == real_parent / "canonical-showcase"

    def download(**arguments: Any) -> str:
        destination = Path(arguments["local_dir"])
        destination.mkdir()
        (destination / "model.safetensors").write_bytes(b"weights")
        return str(destination)

    monkeypatch.setattr(showcase, "snapshot_download", download)
    model = showcase._download(paths)
    assert model == paths.models / "qwen3-0.6b"
    assert (model / "model.safetensors").stat().st_mode & 0o777 == 0o644

    monkeypatch.setattr(
        showcase,
        "snapshot_download",
        lambda **_arguments: str(tmp_path),
    )
    with pytest.raises(RuntimeError, match="unexpected destination"):
        showcase._download(paths)

    class Tokenizer:
        expected = ""

        def __call__(self, value: str, **_kwargs: Any) -> dict[str, list[int]]:
            self.expected = value
            return {"input_ids": [1]}

        def decode(self, _ids: list[int], **_kwargs: Any) -> str:
            return self.expected

    tokenizer = Tokenizer()
    for role in showcase._VARIANTS:
        directory = paths.work / role
        directory.mkdir()
        (directory / f"{role}.tokenizer-contract.json").write_bytes(b"same")
    showcase._prepare_inputs(paths, tokenizer=tokenizer)
    records = (
        (paths.resources / "records.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(records) == 102
    parsed_records = [json.loads(record) for record in records]
    assert len({record["id"] for record in parsed_records}) == 102
    assert len({record["prompt"] for record in parsed_records}) == 102
    assert all(record["expected"].startswith(" ") for record in parsed_records)
    policy = json.loads((paths.resources / "policy.json").read_text())
    assert (
        policy["resolved_policy"]["metrics"]["exact_match"]["minimum_record_count"]
        == 102
    )
    assert policy["resolved_policy"]["metrics"]["exact_match"] == {
        "delta_min_pp": -10.0,
        "maximum_interval_width_pp": 20.0,
        "minimum_record_count": 102,
        "minimum_side_accuracy": 0.40,
    }
    (paths.work / "subject/subject.tokenizer-contract.json").write_bytes(b"other")
    with pytest.raises(RuntimeError, match="share one tokenizer"):
        showcase._prepare_inputs(paths, tokenizer=tokenizer)


def test_showcase_default_workspace_and_record_shape_fail_closed(
    showcase: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generated = tmp_path / "generated"
    generated.mkdir()
    monkeypatch.setattr(showcase.tempfile, "mkdtemp", lambda **_kwargs: str(generated))
    paths = showcase._create_workspace(None)
    assert paths.workspace == generated

    for role in showcase._VARIANTS:
        directory = paths.work / role
        directory.mkdir()
        (directory / f"{role}.tokenizer-contract.json").write_bytes(b"same")

    monkeypatch.setattr(showcase.json, "loads", lambda _payload: [])
    with pytest.raises(RuntimeError, match="must contain 102 records"):
        showcase._prepare_inputs(paths, tokenizer=object())

    monkeypatch.setattr(showcase.json, "loads", lambda _payload: [{}] * 102)
    with pytest.raises(RuntimeError, match="preserve its leading space"):
        showcase._prepare_inputs(paths, tokenizer=object())


def test_showcase_rejects_non_lossless_exact_match_targets(
    showcase: Any, tmp_path: Path
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase")
    for role in showcase._VARIANTS:
        directory = paths.work / role
        directory.mkdir()
        (directory / f"{role}.tokenizer-contract.json").write_bytes(b"same")

    class Tokenizer:
        def __call__(self, _value: str, **_kwargs: Any) -> dict[str, list[int]]:
            return {"input_ids": [1, 2]}

        def decode(self, _ids: list[int], **_kwargs: Any) -> str:
            return " other"

    with pytest.raises(RuntimeError, match="losslessly decoded token"):
        showcase._prepare_inputs(paths, tokenizer=Tokenizer())


def test_showcase_policy_accepts_moderate_discordance_at_102_records() -> None:
    from invarlock.paired_exact_match import paired_exact_match_statistics

    baseline = [True] * 40 + [True] * 10 + [False] * 12 + [False] * 40
    subject = [True] * 40 + [False] * 10 + [True] * 12 + [False] * 40
    statistics = paired_exact_match_statistics(baseline, subject)

    interval = statistics.effect_size_confidence_interval
    assert interval.lower_pp >= -10.0
    assert interval.upper_pp - interval.lower_pp <= 20.0


def test_showcase_policy_rejects_high_discordance_at_102_records() -> None:
    from invarlock.paired_exact_match import paired_exact_match_statistics

    baseline = [True] * 26 + [True] * 25 + [False] * 25 + [False] * 26
    subject = [True] * 26 + [False] * 25 + [True] * 25 + [False] * 26
    interval = paired_exact_match_statistics(
        baseline, subject
    ).effect_size_confidence_interval

    assert interval.upper_pp - interval.lower_pp > 20.0


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_showcase_container_build_and_transaction_commands(
    showcase: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase")
    (paths.models / "qwen3-0.6b").mkdir()
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        calls.append((command, options))
        if "--engine" in command:
            mount = next(value for value in command if ",dst=/work" in value)
            engine = (
                Path(mount.removeprefix("type=bind,src=").split(",dst=/work", 1)[0])
                / "engine"
            )
            engine.mkdir()
            (engine / "config.json").write_text("{}\n", encoding="utf-8")
            (engine / "rank0.engine").write_bytes(b"engine")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(showcase, "run_bounded_command", run)
    monkeypatch.setattr(showcase.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(showcase.os, "getegid", lambda: 1000)
    digest = "sha256:" + "a" * 64
    showcase._container_build(
        paths,
        role="baseline",
        device="1",
        image=digest,
        container_engine=container_engine,
    )
    command = calls[-1][0]
    assert stat.S_IMODE((paths.work / "baseline").stat().st_mode) == 0o700
    assert command[command.index("--user") + 1] == "1000:1000"
    assert command[0] == container_engine
    if container_engine == "docker":
        assert command[command.index("--gpus") + 1] == "device=1"
        assert "--device" not in command and "--userns=keep-id" not in command
    else:
        assert command[command.index("--device") + 1] == "nvidia.com/gpu=1"
        assert "--gpus" not in command and "--userns=keep-id" in command
    assert "--cap-drop=ALL" in command and "no-new-privileges" in command
    assert "--pull=never" in command
    work_mount = f"type=bind,src={paths.work / 'baseline'},dst=/work"
    if container_engine == "podman":
        assert work_mount + ",relabel=shared" in command
    else:
        assert work_mount in command
    assert all(
        "relabel=" not in value or value == work_mount + ",relabel=shared"
        for value in command
    )
    assert "label=disable" not in command
    assert not any("relabel=private" in value for value in command)
    assert "--network" in command and "none" in command
    assert "LD_LIBRARY_PATH=/usr/local/tensorrt/lib" in command
    assert command[command.index("--engine") + 1] == "/work/engine"
    assert all("dst=/resources" not in value for value in command)
    assert (paths.resources / "baseline-engine/rank0.engine").read_bytes() == b"engine"
    assert not (paths.work / "baseline/engine").exists()
    assert command[command.index("--quantization") + 1] == "none"

    showcase._container_build(
        paths,
        role="subject",
        device="2",
        image=digest,
        container_engine=container_engine,
    )
    subject = calls[-1][0]
    assert subject[subject.index("--quantization") + 1] == "fp8"
    assert subject[subject.index("--calibration-records") + 1] == (
        "/example/records.json"
    )
    with pytest.raises(ValueError, match="nonnegative"):
        showcase._container_build(
            paths,
            role="subject",
            device="cuda:1",
            image=digest,
            container_engine=container_engine,
        )

    showcase._run_transaction(
        paths,
        image=digest,
        devices=("0", "1"),
        container_engine=container_engine,
        evidence_signing_key=tmp_path / "evidence.pem",
        verifier_signing_key=tmp_path / "verifier.pem",
        trust_root=tmp_path / "trust",
    )
    transaction, options = calls[-1]
    assert transaction[1].endswith("tensorrt-llm/run.py")
    assert transaction[transaction.index("--baseline-device") + 1] == "cuda:0"
    assert transaction[transaction.index("--subject-device") + 1] == "cuda:1"
    assert options["environment"]["INVARLOCK_CONTAINER_ENGINE"] == container_engine
    assert transaction[transaction.index("--container-engine") + 1] == container_engine
    for flag, path in (
        ("--evidence-signing-key", tmp_path / "evidence.pem"),
        ("--verifier-signing-key", tmp_path / "verifier.pem"),
        ("--trust-root", tmp_path / "trust"),
    ):
        assert transaction[transaction.index(flag) + 1] == str(path)
        assert all(str(path) not in str(command) for command, _ in calls[:-1])
    assert "--ephemeral-trust-root" not in transaction


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_showcase_container_build_uses_unprivileged_identity_when_host_is_root(
    showcase: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    container_engine: str,
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase-root")
    (paths.models / "qwen3-0.6b").mkdir()
    ownership: list[tuple[Path, int, int]] = []
    commands: list[list[str]] = []
    monkeypatch.setattr(showcase.os, "geteuid", lambda: 0)
    monkeypatch.setattr(showcase.os, "getegid", lambda: 0)
    monkeypatch.setattr(
        showcase.os,
        "chown",
        lambda path, uid, gid: ownership.append((Path(path), uid, gid)),
    )

    def run(command: list[str], **_options: Any) -> None:
        commands.append(command)
        assert command[command.index("--engine") + 1] == "/work/engine"
        assert all("dst=/resources" not in value for value in command)
        assert stat.S_IMODE(paths.resources.stat().st_mode) == 0o755
        assert not (paths.resources / "baseline-engine").exists()
        engine = paths.work / "baseline/engine"
        assert not engine.exists()
        engine.mkdir()
        (engine / "config.json").write_text("{}\n", encoding="utf-8")
        (engine / "rank0.engine").write_bytes(b"engine")

    monkeypatch.setattr(showcase, "run_bounded_command", run)

    showcase._container_build(
        paths,
        role="baseline",
        device="0",
        image="sha256:" + "a" * 64,
        container_engine=container_engine,
    )

    assert commands[0][0] == container_engine
    work_mount = f"type=bind,src={paths.work / 'baseline'},dst=/work"
    assert (
        work_mount + (",relabel=shared" if container_engine == "podman" else "")
    ) in commands[0]
    assert "--userns=keep-id" not in commands[0]
    assert commands[0][commands[0].index("--user") + 1] == "65532:65532"
    assert ownership == [
        (paths.work, 65532, 65532),
        (paths.work / "baseline", 65532, 65532),
    ]
    assert (paths.resources / "baseline-engine/rank0.engine").read_bytes() == b"engine"
    assert not (paths.work / "baseline/engine").exists()


@pytest.mark.parametrize("existing", ["directory", "dangling_symlink"])
def test_showcase_container_build_preserves_existing_destination(
    showcase: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: str
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase-existing")
    destination = paths.resources / "baseline-engine"
    if existing == "directory":
        destination.mkdir()
    else:
        destination.symlink_to(tmp_path / "missing")
    monkeypatch.setattr(
        showcase,
        "run_bounded_command",
        lambda *_args, **_kwargs: pytest.fail("existing output must prevent the build"),
    )

    with pytest.raises(FileExistsError, match="engine output already exists"):
        showcase._container_build(
            paths,
            role="baseline",
            device="0",
            image="sha256:" + "a" * 64,
            container_engine="docker",
        )
    assert not (paths.work / "baseline").exists()
    assert showcase.os.path.lexists(destination)


@pytest.mark.parametrize(
    "invalid",
    ["failed", "missing", "symlink", "incomplete", "linked_file", "collision"],
)
def test_showcase_container_build_does_not_publish_invalid_output(
    showcase: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    paths = showcase._create_workspace(tmp_path / "showcase-invalid")
    monkeypatch.setattr(showcase.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(showcase.os, "getegid", lambda: 1000)
    destination = paths.resources / "baseline-engine"

    def run(command: list[str], **_options: Any) -> None:
        engine = paths.work / "baseline/engine"
        if invalid == "missing":
            return
        if invalid == "symlink":
            engine.symlink_to(paths.resources, target_is_directory=True)
            return
        engine.mkdir()
        (engine / "config.json").write_text("{}\n", encoding="utf-8")
        if invalid == "failed":
            raise subprocess.CalledProcessError(1, command)
        if invalid == "incomplete":
            return
        if invalid == "linked_file":
            (engine / "rank0.engine").symlink_to(engine / "config.json")
            return
        (engine / "rank0.engine").write_bytes(b"engine")
        destination.mkdir()
        (destination / "preserve").write_bytes(b"existing")

    monkeypatch.setattr(showcase, "run_bounded_command", run)
    expected_error = (
        subprocess.CalledProcessError
        if invalid == "failed"
        else FileExistsError
        if invalid == "collision"
        else RuntimeError
    )
    with pytest.raises(expected_error):
        showcase._container_build(
            paths,
            role="baseline",
            device="0",
            image="sha256:" + "a" * 64,
            container_engine="docker",
        )
    if invalid == "collision":
        assert [path.name for path in destination.iterdir()] == ["preserve"]
        assert (destination / "preserve").read_bytes() == b"existing"
    else:
        assert not showcase.os.path.lexists(destination)


@pytest.mark.parametrize("container_engine", ["docker", "podman"])
def test_showcase_main_runs_two_downloads_and_builds(
    showcase: Any,
    showcase_trust: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    container_engine: str,
) -> None:
    monkeypatch.setenv("INVARLOCK_CONTAINER_ENGINE", container_engine)
    paths = showcase._create_workspace(tmp_path / "prepared")
    events: list[str] = []
    transaction_values: dict[str, Any] = {}
    monkeypatch.setattr(showcase, "_require_committed_checkout", lambda _root: "c" * 40)
    monkeypatch.setattr(showcase, "_create_workspace", lambda _value: paths)
    monkeypatch.setattr(
        showcase,
        "_download",
        lambda _paths: events.append("download"),
    )
    monkeypatch.setattr(
        showcase,
        "_runtime_image",
        lambda **_arguments: ("sha256:" + "a" * 64,) * 2,
    )
    monkeypatch.setattr(
        showcase,
        "_container_build",
        lambda _paths, **values: events.append(f"build-{values['role']}"),
    )
    monkeypatch.setattr(
        showcase, "_prepare_inputs", lambda _paths: events.append("inputs")
    )
    monkeypatch.setattr(
        showcase,
        "_run_transaction",
        lambda _paths, **values: (
            transaction_values.update(values),
            events.append("transaction"),
        ),
    )
    assert (
        showcase.main(["--workspace", str(tmp_path / "ignored"), *showcase_trust]) == 0
    )
    assert transaction_values["container_engine"] == container_engine
    assert transaction_values["evidence_signing_key"] == Path(showcase_trust[1])
    assert transaction_values["verifier_signing_key"] == Path(showcase_trust[3])
    assert transaction_values["trust_root"] == Path(showcase_trust[5])
    assert events[0] == "download"
    assert set(events[1:3]) == {"build-baseline", "build-subject"}
    assert events[-2:] == ["inputs", "transaction"]
    assert "Complete TensorRT-LLM" in capsys.readouterr().out

    assert showcase.main(["--baseline-device", "0", "--subject-device", "0"]) == 2
    assert "distinct GPU" in capsys.readouterr().err
    monkeypatch.setattr(
        showcase,
        "_runtime_image",
        lambda **_arguments: ("sha256:" + "a" * 64, "sha256:" + "b" * 64),
    )
    (paths.workspace / "runtime-build").rmdir()
    assert showcase.main(showcase_trust) == 2
    assert "not immutable" in capsys.readouterr().err


@pytest.mark.parametrize(
    "invalid",
    [
        "missing",
        "incomplete",
        "malformed",
        "same_key",
        "symlink",
        "existing_trust",
        "inside_workspace",
    ],
)
def test_showcase_authenticates_caller_trust_before_download_or_gpu_build(
    showcase: Any,
    showcase_trust: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: str,
) -> None:
    paths = showcase._create_workspace(tmp_path / "workspace")
    monkeypatch.setattr(showcase, "_require_committed_checkout", lambda _root: "c" * 40)
    monkeypatch.setattr(showcase, "_create_workspace", lambda _value: paths)
    monkeypatch.setattr(
        showcase,
        "_download",
        lambda _paths: pytest.fail("invalid trust reached download"),
    )
    monkeypatch.setattr(
        showcase,
        "_runtime_image",
        lambda **_kwargs: pytest.fail("invalid trust reached image build"),
    )
    args = list(showcase_trust)
    if invalid == "missing":
        args = []
    elif invalid == "incomplete":
        args = args[:2]
    elif invalid == "malformed":
        Path(args[1]).write_text("invalid private key")
    elif invalid == "same_key":
        Path(args[3]).write_bytes(Path(args[1]).read_bytes())
    elif invalid == "symlink":
        alias = tmp_path / "alias.pem"
        alias.symlink_to(args[1])
        args[1] = str(alias)
    elif invalid == "existing_trust":
        Path(args[5]).mkdir()
    else:
        local = paths.workspace / "evidence.pem"
        local.write_bytes(Path(args[1]).read_bytes())
        args[1] = str(local)
    assert showcase.main(args) == 2


def test_showcase_rejects_dirty_source_before_downloads(
    showcase: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    downloads: list[str] = []
    monkeypatch.setattr(
        showcase,
        "_require_committed_checkout",
        lambda _root: (_ for _ in ()).throw(RuntimeError("tracked source is dirty")),
    )
    monkeypatch.setattr(
        showcase,
        "_download",
        lambda _paths: downloads.append("download"),
    )

    assert showcase.main([]) == 2
    assert downloads == []
    assert "tracked source is dirty" in capsys.readouterr().err

"""Create immutable candidate artifacts and stage isolated qualification commands."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "scripts" / "runtime_qualification.py"
RUNTIME_DIGEST = "sha256:" + "d" * 64
SOURCE_COMMIT = subprocess.run(
    ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
    check=True,
    capture_output=True,
    text=True,
).stdout.strip()


class _Candidate(NamedTuple):
    source: Path
    wheel: Path
    manifest: Path
    source_digest: str


def build_candidate(tmp_path_factory: pytest.TempPathFactory) -> _Candidate:
    root = tmp_path_factory.mktemp("qualification-candidate")
    source = root / "source.tar"
    with source.open("xb") as archive:
        subprocess.run(
            ["git", "-C", str(ROOT), "archive", "--format=tar", SOURCE_COMMIT],
            check=True,
            stdout=archive,
        )
    wheel, manifest = _candidate_wheel(root, source)
    for path in (source, wheel, manifest):
        path.chmod(0o444)
    with source.open("rb") as handle:
        digest = "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
    return _Candidate(source, wheel, manifest, digest)


def _fake_python(tmp_path: Path) -> tuple[Path, Path]:
    executable = tmp_path / "qualification-python"
    log = tmp_path / "qualification-log.jsonl"
    script = (
        Path(__file__).with_name("_qualification_python.py").read_text(encoding="utf-8")
    )
    executable.write_text(f"#!{sys.executable}\n{script}", encoding="utf-8")
    executable.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    container_engine = tmp_path / "docker"
    container_engine.write_text(
        f"""#!{sys.executable}
import json
from pathlib import Path
control = json.loads(Path(__file__).with_name("qualification-control.json").read_text())
if control.get("failure_stage") == "runtime_source":
    raise SystemExit("runtime_source sentinel")
print(json.dumps([{{"Config": {{"Labels": {{
    "dev.invarlock.source-bundle-sha256": control["source_bundle_digest"],
    "org.opencontainers.image.revision": control["runtime_source_commit"],
}}}}}}]))
""",
        encoding="utf-8",
    )
    container_engine.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    return executable, log


def _candidate_wheel(tmp_path: Path, source_bundle: Path) -> tuple[Path, Path]:
    wheel = tmp_path / "invarlock-0.12.1-py3-none-any.whl"
    with (
        tarfile.open(source_bundle, "r:*") as source,
        zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as destination,
    ):
        for member in source.getmembers():
            if not member.isfile() or not member.name.startswith("src/invarlock/"):
                continue
            extracted = source.extractfile(member)
            assert extracted is not None
            destination.writestr(member.name.removeprefix("src/"), extracted.read())
        destination.writestr(
            "invarlock-0.12.1.dist-info/METADATA",
            "Metadata-Version: 2.4\nName: invarlock\nVersion: 0.12.1\n",
        )
    manifest = tmp_path / "candidate-wheels.json"
    manifest.write_text(
        json.dumps(
            {
                "format_version": "invarlock/qualification-candidate-wheels-v1",
                "wheels": [
                    {
                        "path": str(wheel),
                        "sha256": "sha256:"
                        + hashlib.sha256(wheel.read_bytes()).hexdigest(),
                    }
                ],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return wheel, manifest


def _inputs(tmp_path: Path, candidate: _Candidate) -> dict[str, Path]:
    request = tmp_path / "request.yaml"
    request.write_text(
        "format_version: invarlock/evaluation-request-v1\n", encoding="utf-8"
    )
    signing_key = tmp_path / "evidence-signer.pem"
    signing_key.write_text("private fixture\n", encoding="utf-8")
    trust_profile = tmp_path / "trusted-inputs.json"
    trust_profile.write_text("{}\n", encoding="utf-8")
    canary_evidence = tmp_path / "canary-evidence"
    canary_evidence.mkdir()
    canary_receipt = tmp_path / "canary-receipt.json"
    canary_receipt.write_text("signed canary receipt\n", encoding="utf-8")
    canary_trust_profile = tmp_path / "canary-trust-inputs.json"
    canary_trust_profile.write_text("{}\n", encoding="utf-8")
    return {
        "request": request,
        "signing_key": signing_key,
        "trust_profile": trust_profile,
        "source_bundle": candidate.source,
        "candidate_manifest": candidate.manifest,
        "evidence": tmp_path / "evidence",
        "receipt": tmp_path / "verification-receipt.json",
        "canary_evidence": canary_evidence,
        "canary_receipt": canary_receipt,
        "canary_trust_profile": canary_trust_profile,
        "report": tmp_path / "report.html",
        "summary": tmp_path / "qualification-summary.json",
    }


def _write_control(
    tmp_path: Path,
    paths: dict[str, Path],
    *,
    source_bundle_digest: str,
    failure_stage: str | None = None,
    verified_trust: str | None = None,
    binding_mutation: str | None = None,
    runtime_source_commit: str = SOURCE_COMMIT,
    preflight_output: str | None = None,
    canary_runtime_digest: str | None = None,
) -> None:
    tmp_path.joinpath("qualification-control.json").write_text(
        json.dumps(
            {
                "binding_mutation": binding_mutation,
                "canary_runtime_digest": canary_runtime_digest,
                "evidence": str(paths["evidence"].absolute()),
                "failure_stage": failure_stage,
                "preflight_output": preflight_output,
                "receipt": str(paths["receipt"]),
                "summary": str(paths["summary"]),
                "runtime_source_commit": runtime_source_commit,
                "source_bundle_digest": source_bundle_digest,
                "verified_trust": verified_trust,
            }
        ),
        encoding="utf-8",
    )


def _run_driver(
    tmp_path: Path,
    python: Path,
    paths: dict[str, Path],
    *,
    mode: str,
    source_bundle_digest: str,
    report: bool = False,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(DRIVER),
        mode,
        "--python",
        str(python),
        "--request",
        str(paths["request"]),
        "--signing-key",
        str(paths["signing_key"]),
        "--runtime-image",
        RUNTIME_DIGEST,
        "--runtime-image-digest",
        RUNTIME_DIGEST,
        "--evidence",
        str(paths["evidence"]),
        "--trust-profile",
        str(paths["trust_profile"]),
        "--receipt",
        str(paths["receipt"]),
        "--source-commit",
        SOURCE_COMMIT,
        "--source-bundle",
        str(paths["source_bundle"]),
        "--source-bundle-sha256",
        source_bundle_digest,
        "--candidate-wheel-manifest",
        str(paths["candidate_manifest"]),
        "--runtime-device",
        "cuda:0",
        "--runtime-cpus",
        "4",
        "--runtime-memory-mib",
        "8192",
        "--runtime-user",
        "65532:65532",
    ]
    if mode != "canary":
        command.extend(
            (
                "--canary-evidence",
                str(paths["canary_evidence"]),
                "--canary-receipt",
                str(paths["canary_receipt"]),
                "--canary-trust-profile",
                str(paths["canary_trust_profile"]),
            )
        )
    if mode in {"run", "canary"}:
        command.extend(("--summary", str(paths["summary"])))
    if report:
        command.extend(("--report", str(paths["report"])))
    return subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )


def _execute(
    tmp_path: Path,
    candidate: _Candidate,
    *,
    mode: str = "run",
    failure_stage: str | None = None,
    verified_trust: str | None = None,
    binding_mutation: str | None = None,
    report: bool = False,
    runtime_source_commit: str = SOURCE_COMMIT,
    preflight_output: str = "bound",
    canary_runtime_digest: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Path], Path]:
    python, log = _fake_python(tmp_path)
    paths = _inputs(tmp_path, candidate)
    if preflight_output == "bound":
        controlled_preflight_output = None
    elif preflight_output == "relative":
        controlled_preflight_output = paths["evidence"].name
    elif preflight_output == "mismatched":
        controlled_preflight_output = str(tmp_path / "other-evidence")
    else:
        raise ValueError(f"unknown preflight output mode: {preflight_output}")
    _write_control(
        tmp_path,
        paths,
        source_bundle_digest=candidate.source_digest,
        failure_stage=failure_stage,
        verified_trust=verified_trust,
        binding_mutation=binding_mutation,
        runtime_source_commit=runtime_source_commit,
        preflight_output=controlled_preflight_output,
        canary_runtime_digest=canary_runtime_digest,
    )
    completed = _run_driver(
        tmp_path,
        python,
        paths,
        mode=mode,
        source_bundle_digest=candidate.source_digest,
        report=report,
    )
    return completed, paths, log

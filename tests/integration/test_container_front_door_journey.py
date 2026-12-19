"""Tiny-model OCI hardware plumbing; separate real-model runs qualify quality.

INVARLOCK_RUNTIME_DEVICE explicitly selects cpu (default), cuda, or cuda:index.
The checkpoint is authored on CPU; production provider execution moves its
actual tensors to the requested device and retains independently checked facts.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from invarlock.core.checkpoint_identity import checkpoint_tree_sha256
from invarlock.evaluation_oci import _normalized_config_id
from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.evidence_pack_support import EvidencePackStatus

pytestmark = pytest.mark.skipif(
    os.environ.get("INVARLOCK_RUN_CONTAINER_SMOKE") != "1",
    reason="set INVARLOCK_RUN_CONTAINER_SMOKE=1 to run the container front-door journey",
)


def _module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:  # pragma: no cover - exercised by the opt-in target
        pytest.fail(f"container smoke fixture requires {name}: {exc}")


def _runtime_device() -> str:
    device = os.environ.get("INVARLOCK_RUNTIME_DEVICE", "cpu")
    if re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
        raise ValueError("INVARLOCK_RUNTIME_DEVICE must be cpu, cuda, or cuda:index")
    return device


def _assert_runtime_device(
    manifest_bytes: bytes, receipt_bytes: bytes, *, device: str, image_digest: str
) -> dict[str, object]:
    """Check original provider observations, bound by the runtime manifest."""
    manifest = json.loads(manifest_bytes)
    receipt = json.loads(receipt_bytes)
    assert manifest["execution_mode"] == "container"
    assert manifest["outer_container"]["image_digest"] == image_digest
    assert manifest["runtime_provider"]["receipt"]["sha256"] == (
        hashlib.sha256(receipt_bytes).hexdigest()
    )
    assert receipt["plugin"]["name"] == "hf_transformers"
    facts = receipt["device"]
    assert facts["device_kind"] == device.split(":", 1)[0]
    assert facts["device_name"]
    if device.startswith("cuda"):
        assert re.fullmatch(r"[0-9]+\.[0-9]+", facts["compute_capability"] or "")
        assert "CPU" not in facts["device_name"]
    return facts


def _private_key(path: Path) -> tuple[Path, str]:
    key = ed25519.Ed25519PrivateKey.generate()
    path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    path.chmod(0o600)
    return path, public_key_fingerprint(key.public_key())


def _run_child(
    engine: str,
    image: str,
    workspace: Path,
    arguments: list[str],
    *,
    image_digest: str | None,
) -> subprocess.CompletedProcess[str]:
    command = [
        engine,
        "run",
        "--rm",
        "--network",
        "none",
        "--mount",
        f"type=bind,source={workspace},target=/work",
        "-e",
        "INVARLOCK_CONTAINER_EXECUTION=1",
        "-e",
        f"INVARLOCK_RUNTIME_DEVICE={_runtime_device()}",
    ]
    if image_digest is not None:
        command.extend(
            [
                "-e",
                f"INVARLOCK_RUNTIME_IMAGE={image_digest}",
                "-e",
                f"INVARLOCK_RUNTIME_IMAGE_DIGEST={image_digest}",
            ]
        )
    command.extend([image, *arguments])
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _run_host(
    arguments: list[str],
    *,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    for variable in (
        "INVARLOCK_CONTAINER_EXECUTION",
        "INVARLOCK_RUNTIME_IMAGE_DIGEST",
        "INVARLOCK_ALLOW_NETWORK",
        "INVARLOCK_ALLOW_REMOTE_CODE",
        "INVARLOCK_ALLOW_THIRD_PARTY_PLUGINS",
    ):
        environment.pop(variable, None)
    if os.environ.get("INVARLOCK_CONTAINER_SMOKE_INSTALLED_WHEEL") == "1":
        environment.pop("PYTHONPATH", None)
    else:
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    return subprocess.run(
        [sys.executable, "-m", "invarlock", *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=environment,
    )


def _tiny_checkpoint(
    workspace: Path, *, metric: str = "exact_match"
) -> tuple[Path, str, str]:
    torch = _module("torch")
    tokenizers = _module("tokenizers")
    transformers = _module("transformers")
    from invarlock.runtime_providers.hf_transformers import (
        hf_tokenizer_contract_sha256,
    )

    torch.manual_seed(19)
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=32,
            n_positions=16,
            n_embd=8,
            n_layer=1,
            n_head=1,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    model.eval()
    checkpoint = workspace / "models" / "tiny-hf"
    checkpoint.mkdir(parents=True)
    model.save_pretrained(checkpoint, safe_serialization=True)
    # safetensors >= 0.8.0 writes checkpoints mode 0600, which the non-root
    # container worker cannot read through the read-only artifact mount.
    for artifact_file in checkpoint.iterdir():
        artifact_file.chmod(0o644)
    vocabulary = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        **{f"token-{index}": index + 4 for index in range(28)},
    }
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocabulary, unk_token="<unk>")
    )
    backend.pre_tokenizer = (
        tokenizers.pre_tokenizers.WhitespaceSplit()
        if metric == "normalized_nll_per_utf8_byte"
        else tokenizers.pre_tokenizers.Whitespace()
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(checkpoint)
    return (
        checkpoint,
        checkpoint_tree_sha256(checkpoint),
        hf_tokenizer_contract_sha256(tokenizer),
    )


def _request(
    workspace: Path,
    *,
    checkpoint_digest: str,
    tokenizer_digest: str,
    output: str,
    provider: str = "hf_transformers",
    metric: str = "exact_match",
) -> Path:
    inputs = workspace / "inputs"
    inputs.mkdir(exist_ok=True)
    expected = (
        " token-4 token-5"
        if metric == "normalized_nll_per_utf8_byte"
        else "not-the-random-model-output"
    )
    dataset_bytes = (
        json.dumps(
            {"id": "tiny-1", "prompt": "token-1 token-2 token-3", "expected": expected},
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    inputs.joinpath("records.jsonl").write_bytes(dataset_bytes)
    inputs.joinpath("policy.json").write_bytes(
        canonical_json_bytes(
            {
                "resolved_policy": {
                    # This one-record fixture qualifies transaction plumbing,
                    # not an effect-size claim. Real published qualification
                    # uses the authenticated 400-record suites.
                    "metrics": {
                        metric: (
                            {"delta_min_pp": -100.0}
                            if metric == "exact_match"
                            else {"ratio_max": 1.1}
                        )
                    }
                }
            }
        )
    )

    def side() -> dict[str, object]:
        return {
            "artifact": {
                "path": "models/tiny-hf",
                "model_id": "tiny/reference",
                "locator": f"hf://tiny/reference@{'b' * 40}",
            },
            "runtime": {
                "provider": provider,
                "settings": {
                    "batch_size": 1,
                    "checkpoint_tree_sha256": checkpoint_digest,
                    "context_length": 12,
                    "max_output_tokens": 2
                    if metric == "normalized_nll_per_utf8_byte"
                    else 1,
                    "offline": True,
                    "seed": 19,
                    "timeout_seconds": 30,
                    "tokenizer_metadata_sha256": tokenizer_digest,
                },
            },
        }

    payload = {
        "format_version": "invarlock/evaluation-request-v1",
        "comparison": {
            "baseline": side(),
            "subject": side(),
            "dataset": {
                "path": "inputs/records.jsonl",
                "sha256": hashlib.sha256(dataset_bytes).hexdigest(),
                "format": "jsonl",
                "name": "container-front-door-smoke",
                "split": "validation",
                "input_field": "prompt",
                "expected_output_field": "expected",
                "id_field": "id",
            },
            "policy": "inputs/policy.json",
            "task": "text_causal",
            "metric": metric,
        },
        "execution": {"mode": "run"},
        "output": {"evidence": output},
    }
    request = workspace / f"request-{output.replace('/', '-')}.yaml"
    request.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return request


def _assert_ok(result: subprocess.CompletedProcess[str]) -> dict[str, object]:
    assert result.returncode == 0, (
        f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
    )
    payload = cast(dict[str, object], json.loads(result.stdout))
    assert payload["ok"] is True
    return payload


@pytest.mark.parametrize("metric", ["exact_match", "normalized_nll_per_utf8_byte"])
def test_runtime_image_host_front_door_evaluate_verify_report_and_fail_closed(
    tmp_path: Path,
    metric: str,
) -> None:
    if os.environ.get("INVARLOCK_CONTAINER_SMOKE_INSTALLED_WHEEL") == "1":
        package = _module("invarlock")
        module_path = Path(str(package.__file__)).resolve()
        assert not module_path.is_relative_to(Path(__file__).resolve().parents[2])
    engine = os.environ.get("INVARLOCK_CONTAINER_ENGINE", "docker")
    image = os.environ.get("INVARLOCK_RUNTIME_IMAGE", "invarlock-runtime:local")
    inspected = subprocess.run(
        [engine, "image", "inspect", "--format", "{{.Id}}", image],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    image_digest = _normalized_config_id(inspected.stdout.strip())
    device = _runtime_device()

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    key_root = tmp_path / "keys"
    key_root.mkdir()

    help_result = _run_child(
        engine, image, workspace, ["--help"], image_digest=image_digest
    )
    assert help_result.returncode == 0, help_result.stderr
    for command in ("evaluate", "verify", "report"):
        assert command in help_result.stdout
    for retired in ("audit", "catalog", "doctor", "evidence-pack"):
        assert retired not in help_result.stdout

    _checkpoint, checkpoint_digest, tokenizer_digest = _tiny_checkpoint(
        workspace, metric=metric
    )
    evidence_signer_key, evidence_signer_fingerprint = _private_key(
        key_root / "evidence-signer.pem"
    )
    verifier_key, _verifier_fingerprint = _private_key(key_root / "verifier.pem")
    request = _request(
        workspace,
        checkpoint_digest=checkpoint_digest,
        tokenizer_digest=tokenizer_digest,
        output="evidence",
        metric=metric,
    )
    arguments = [
        "evaluate",
        str(request),
        "--signing-key",
        str(evidence_signer_key),
        "--container-engine",
        engine,
        "--runtime-image",
        image_digest,
        "--runtime-device",
        device,
        "--json",
    ]
    # Pin the verifier's inputs before the worker can publish any evidence.
    evidence = workspace / "evidence"
    preflight = _assert_ok(_run_host([*arguments, "--preflight"]))
    assert not evidence.exists()
    assert preflight["evidence_signer_fingerprint"] == evidence_signer_fingerprint
    assert preflight["runtime_image_digests"] == {
        "baseline": image_digest,
        "subject": image_digest,
    }
    artifacts = preflight["artifact_digests"]
    assert isinstance(artifacts, dict)
    schedule = preflight["schedule_digest"]
    assert isinstance(schedule, str)
    trust_root = tmp_path / "canary-trust"
    trust_root.mkdir()
    shutil.copy2(workspace / "inputs/policy.json", trust_root / "policy.json")
    shutil.copy2(verifier_key, trust_root / "verifier.pem")
    canary_profile = trust_root / "profile.json"
    canary_profile.write_text(
        json.dumps(
            {
                "format": "invarlock/trust-inputs-v1",
                "policy": {"path": "policy.json"},
                "anchors": {
                    "baseline_artifact_digest": artifacts["baseline"],
                    "subject_artifact_digest": artifacts["subject"],
                    "schedule_digest": schedule,
                    "baseline_runtime_digest": image_digest,
                    "subject_runtime_digest": image_digest,
                    "evidence_signer_fingerprint": evidence_signer_fingerprint,
                },
                "verifier": {
                    "identity": "container-smoke-canary-verifier",
                    "signing_key_path": "verifier.pem",
                },
                "allow_installed_scorers": False,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    evaluated_payload = _assert_ok(_run_host(arguments))
    assert evaluated_payload["evidence"] == str(evidence)
    assert evidence.is_dir()
    for role in ("baseline", "subject"):
        _assert_runtime_device(
            (evidence / "providers" / role / "runtime.manifest.json").read_bytes(),
            (
                evidence / "providers" / role / "runtime-provider.receipt.json"
            ).read_bytes(),
            device=device,
            image_digest=image_digest,
        )
    recorded = json.loads((evidence / "reports/evaluation.report.json").read_bytes())
    assert recorded["metric"] == metric
    assert recorded["verdict"] == "pass"

    canary_receipt = tmp_path / "canary-verification-receipt.json"
    canary_verified = _run_host(
        [
            "verify",
            str(evidence),
            "--trust-profile",
            str(canary_profile),
            "--receipt",
            str(canary_receipt),
            "--json",
        ]
    )
    verified = _assert_ok(canary_verified)
    assert verified["format_version"] == "invarlock/evidence-pack-verify-v1"
    assert verified["integrity_ok"] is True
    assert verified["policy_verdict"] == "pass"
    assert canary_receipt.is_file()

    if os.environ.get("INVARLOCK_CONTAINER_SMOKE_INSTALLED_WHEEL") == "1":
        candidate_wheel = next(
            (Path(__file__).resolve().parents[2] / "wheelhouse").glob("invarlock-*.whl")
        )
        candidate_manifest = tmp_path / "qualification-candidate-wheels.json"
        candidate_manifest.write_text(
            json.dumps(
                {
                    "format_version": ("invarlock/qualification-candidate-wheels-v1"),
                    "wheels": [
                        {
                            "path": str(candidate_wheel),
                            "sha256": "sha256:"
                            + hashlib.sha256(candidate_wheel.read_bytes()).hexdigest(),
                        }
                    ],
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        lane_request = _request(
            workspace,
            checkpoint_digest=checkpoint_digest,
            tokenizer_digest=tokenizer_digest,
            output="qualification-lane-evidence",
            metric=metric,
        )
        lane_evidence = workspace / "qualification-lane-evidence"
        lane_receipt = tmp_path / "qualification-lane-receipt.json"
        lane_summary = tmp_path / "qualification-lane-summary.json"
        shadow_site = tmp_path / "qualification-pythonpath-shadow"
        shadow_package = shadow_site / "invarlock"
        shadow_package.mkdir(parents=True)
        shadow_package.joinpath("__init__.py").write_text(
            'raise RuntimeError("qualification child imported caller PYTHONPATH")\n',
            encoding="utf-8",
        )
        lane_environment = dict(os.environ)
        lane_environment["PYTHONPATH"] = str(shadow_site)
        lane_run = subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parents[2]
                    / "scripts/runtime_qualification.py"
                ),
                "run",
                "--python",
                sys.executable,
                "--request",
                str(lane_request),
                "--signing-key",
                str(evidence_signer_key),
                "--runtime-image",
                image_digest,
                "--runtime-image-digest",
                image_digest,
                "--evidence",
                str(lane_evidence),
                "--trust-profile",
                str(canary_profile),
                "--receipt",
                str(lane_receipt),
                "--canary-evidence",
                str(evidence),
                "--canary-receipt",
                str(canary_receipt),
                "--canary-trust-profile",
                str(canary_profile),
                "--source-commit",
                os.environ["RUNTIME_SOURCE_COMMIT"],
                "--source-bundle",
                os.environ["RUNTIME_SOURCE_BUNDLE"],
                "--source-bundle-sha256",
                os.environ["RUNTIME_SOURCE_BUNDLE_SHA256"],
                "--candidate-wheel-manifest",
                str(candidate_manifest),
                "--container-engine",
                engine,
                "--runtime-device",
                device,
                "--runtime-cpus",
                "2",
                "--runtime-memory-mib",
                "4096",
                "--summary",
                str(lane_summary),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
            env=lane_environment,
        )
        lane_payload = _assert_ok(lane_run)
        assert lane_payload["stage"] == "complete"
        assert lane_payload["canary"]["compatibility"] == {
            "acceptance": {
                "kind": "builtin_metric",
                "metric": metric,
            },
            "device_classes": {
                "baseline": device.split(":", 1)[0],
                "subject": device.split(":", 1)[0],
            },
            "providers": {
                "baseline": "hf_transformers",
                "subject": "hf_transformers",
            },
            "task": "text_causal",
        }

    report_path = tmp_path / "report.html"
    report = _run_host(
        ["report", str(evidence), "--html", str(report_path)],
    )
    assert report.returncode == 0, report.stderr or report.stdout
    # Console output is rendered Markdown; assert the meaning rather than its
    # former raw heading syntax or terminal-dependent wrapping.
    report_text = " ".join(report.stdout.split())
    assert "InvarLock comparison report" in report_text
    assert "Recorded policy result: Policy satisfied" in report_text
    assert "Not performed by report" in report_text
    assert report_path.is_file()
    report_html = report_path.read_text(encoding="utf-8")
    assert "<html" in report_html.lower()
    assert "Recorded policy result" in report_html
    assert '<h2 id="decision">Policy satisfied</h2>' in report_html
    assert "Independent recipient acceptance" in report_html
    assert "Not performed by report" in report_html

    missing_digest_request = _request(
        workspace,
        checkpoint_digest=checkpoint_digest,
        tokenizer_digest=tokenizer_digest,
        output="missing-digest-evidence",
        metric=metric,
    )
    missing_digest = _run_host(
        [
            "evaluate",
            str(missing_digest_request),
            "--signing-key",
            str(evidence_signer_key),
            "--container-engine",
            engine,
            "--runtime-image",
            "invarlock-runtime:missing-digest-negative",
            "--json",
        ],
    )
    assert missing_digest.returncode != 0
    missing_digest_payload = json.loads(missing_digest.stdout)
    assert missing_digest_payload["ok"] is False
    assert any(
        "runtime image digest is required" in error
        for error in missing_digest_payload["errors"]
    )
    assert not workspace.joinpath("missing-digest-evidence").exists()

    wrong_receipt = tmp_path / "wrong-runtime-receipt.json"
    wrong_runtime = _run_host(
        [
            "verify",
            str(evidence),
            "--policy",
            str(workspace / "inputs/policy.json"),
            "--expected-baseline-artifact",
            artifacts["baseline"],
            "--expected-subject-artifact",
            artifacts["subject"],
            "--expected-schedule",
            schedule,
            "--expected-baseline-runtime",
            "sha256:" + "0" * 64,
            "--expected-subject-runtime",
            image_digest,
            "--expected-signer",
            evidence_signer_fingerprint,
            "--receipt",
            str(wrong_receipt),
            "--verifier-signing-key",
            str(verifier_key),
            "--verifier-identity",
            "container-smoke-verifier",
            "--json",
        ],
    )
    assert wrong_runtime.returncode == int(EvidencePackStatus.INTEGRITY)
    wrong_payload = json.loads(wrong_runtime.stdout)
    assert wrong_payload["ok"] is False
    assert wrong_payload["integrity_ok"] is False
    assert wrong_payload["policy_verdict"] is None
    assert any(
        "baseline runtime identity" in error for error in wrong_payload["errors"]
    )
    assert wrong_receipt.is_file()

    unavailable_request = _request(
        workspace,
        checkpoint_digest=hashlib.sha256(b"unavailable").hexdigest(),
        tokenizer_digest=tokenizer_digest,
        output="unavailable-provider-evidence",
        provider="unavailable_provider",
        metric=metric,
    )
    unavailable = _run_host(
        [
            "evaluate",
            str(unavailable_request),
            "--signing-key",
            str(evidence_signer_key),
            "--container-engine",
            engine,
            "--runtime-image",
            image_digest,
            "--runtime-device",
            device,
            "--json",
        ],
    )
    assert unavailable.returncode != 0
    assert "unavailable_provider" in unavailable.stdout
    assert not workspace.joinpath("unavailable-provider-evidence").exists()

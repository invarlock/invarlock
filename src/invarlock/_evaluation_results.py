"""Results and error diagnostics for evaluation preflight and publication."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from invarlock.evidence_pack_contract import normalize_digest


def _result_json(payload: dict[str, object]) -> str:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


class EvaluationTransactionError(ValueError):
    """Raised when a request cannot produce authenticated evidence."""

    captured = False

    def __init__(self, message: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code

    def as_json(self) -> str:
        return _result_json(
            {
                "format_version": "invarlock/evaluation-result-v2"
                if self.captured
                else "invarlock/evaluation-result-v1",
                **({"kind": "captured"} if self.captured else {}),
                "ok": False,
                "errors": [str(self)[:1024] if self.captured else str(self)],
            }
        )


class EvaluationPreflightError(ValueError):
    """Raised when execution-free evaluation qualification fails."""

    exit_code = 2
    captured = False
    unsigned = False

    def as_json(self) -> str:
        return _result_json(
            {
                "format_version": "invarlock/evaluation-preflight-v3"
                if self.captured
                else "invarlock/evaluation-preflight-v2",
                **(
                    {
                        "kind": "captured",
                        "execution_mode": "captured",
                        "requested_authentication": "unsigned_local"
                        if self.unsigned
                        else "signed",
                    }
                    if self.captured
                    else {}
                ),
                "ok": False,
                "errors": [str(self)[:1024] if self.captured else str(self)],
            }
        )


@dataclass(frozen=True)
class EvaluationTransactionResult:
    """Successful publication of one immutable evidence pack."""

    evidence_path: Path
    comparison_id: str
    pack_manifest_digest: str
    policy_verdict: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "pack_manifest_digest",
            normalize_digest(
                self.pack_manifest_digest,
                label="published evidence manifest digest",
            ),
        )

    def as_json(self) -> str:
        return _result_json(
            {
                "format_version": "invarlock/evaluation-result-v1",
                "ok": True,
                "comparison_id": self.comparison_id,
                "evidence": str(self.evidence_path),
                "pack_manifest_digest": self.pack_manifest_digest,
            }
        )


@dataclass(frozen=True)
class EvaluationPreflightResult:
    """Successful execution-free qualification of one evaluation request."""

    execution_mode: str
    output: str
    schedule_digest: str
    policy_digest: str
    artifact_digests: dict[str, str]
    evidence_signer_fingerprint: str
    request_digest: str
    record_count: int
    providers: dict[str, str]
    checks: tuple[str, ...]
    runtime_image_digests: dict[str, str] | None = None
    sample_qualification: dict[str, object] | None = None
    format_version: str = "invarlock/evaluation-preflight-v2"
    judge: dict[str, Any] | None = None

    def as_json(self) -> str:
        payload: dict[str, object] = {
            "format_version": self.format_version,
            "ok": True,
            "execution_mode": self.execution_mode,
            "output": self.output,
            "schedule_digest": self.schedule_digest,
            "policy_digest": self.policy_digest,
            "artifact_digests": self.artifact_digests,
            "evidence_signer_fingerprint": self.evidence_signer_fingerprint,
            "request_digest": self.request_digest,
            "record_count": self.record_count,
            "providers": self.providers,
            "checks": list(self.checks),
        }
        if self.runtime_image_digests is not None:
            payload["runtime_image_digests"] = self.runtime_image_digests
        if self.sample_qualification is not None:
            payload["sample_qualification"] = self.sample_qualification
        if self.judge is not None:
            payload["judge"] = self.judge
        return _result_json(payload)

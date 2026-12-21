"""Public report results and structured failures shared by evidence families."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.report_presentation import ReportView
from invarlock.report_publication import ReportPublicationError

_REPORT_FORMAT = "invarlock/evidence-report-v2"


class EvidenceReportError(ValueError):
    """Raised when canonical evidence cannot be rendered safely."""

    def __init__(
        self, message: str, *, exit_code: int = 2, payload: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.payload = payload
        self.written_outputs = (
            dict(payload.get("written_outputs", {})) if payload else {}
        )
        self.failed_output = payload.get("failed_output") if payload else None

    @classmethod
    def _from_render_failure(
        cls,
        cause: Exception,
        *,
        format_version: str,
        kind: str,
        requested: dict[str, str],
        manifest_digest: str | None = None,
    ) -> EvidenceReportError:
        """Report partial writes only when the publisher reached the write step."""
        publication = cause if isinstance(cause, ReportPublicationError) else None
        outputs = {
            "requested_outputs": requested,
            "written_outputs": dict(publication.written_outputs) if publication else {},
            "failed_output": publication.failed_output if publication else None,
        }
        payload: dict[str, Any] = {
            "format_version": format_version,
            "kind": kind,
            "ok": False,
        }
        errors = [str(cause)[:1024]]
        if format_version == _REPORT_FORMAT:
            payload.update(
                pack_manifest_digest=manifest_digest, **outputs, errors=errors
            )
        else:
            payload.update(errors=errors, **outputs)
        return cls(str(cause), payload=payload)


@dataclass(frozen=True)
class EvidenceReportV2:
    text: str
    kind: str
    pack_manifest_digest: str
    requested_outputs: dict[str, str]
    written_outputs: dict[str, str]
    failed_output: str | None = None
    errors: tuple[str, ...] = ()

    _terminal_view: ReportView | None = dataclass_field(
        default=None, kw_only=True, repr=False, compare=False
    )

    @property
    def insights(self) -> dict[str, Any]:
        """Read local diagnostic findings and retest references without parsing a report."""
        from invarlock.report_data import insights

        return insights(self._terminal_view) if self._terminal_view else {}

    def as_json(self) -> str:
        return canonical_json_bytes(
            {
                "format_version": _REPORT_FORMAT,
                "kind": self.kind,
                "ok": not self.errors,
                "pack_manifest_digest": self.pack_manifest_digest,
                "requested_outputs": self.requested_outputs,
                "written_outputs": self.written_outputs,
                "failed_output": self.failed_output,
                "errors": list(self.errors),
            }
        ).decode("utf-8")

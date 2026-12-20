"""Descriptive case paths across two authenticated evidence snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Literal, cast

from invarlock.core.runtime_provider.behavioral_schedule import (
    load_runtime_behavioral_schedule,
)
from invarlock.core.runtime_provider.types import (
    HFSnapshotArtifactIdentity,
    ModelArtifactIdentity,
)
from invarlock.evidence_pack_contract import (
    EVIDENCE_INPUT_IDENTITY_FORMAT,
    EVIDENCE_PATHS,
    MAX_EVIDENCE_BYTES,
    MAX_IDENTITY_BYTES,
    canonical_json_bytes,
    dataset_preparation_binding_errors,
    derive_paired_records,
    evaluation_request_errors,
    normalize_digest,
    parse_json_object,
    request_metric,
    sha256_digest,
)
from invarlock.evidence_pack_json import read_regular_file_bytes
from invarlock.evidence_pack_verification import _runtime_side_from_loaded
from invarlock.report_presentation import ReportView
from invarlock.runtime_provider_evidence import decode_runtime_provider_receipt


@dataclass(frozen=True)
class _Side:
    artifact: ModelArtifactIdentity
    runtime: str
    observations: tuple[str, ...]
    matches: str


@dataclass(frozen=True)
class Trace:
    """Case identities, bound observation digests and exact-match bits in schedule order."""

    schedule: str
    records: tuple[tuple[str, str], ...]
    baseline: _Side
    subject: _Side


@dataclass(frozen=True)
class Trajectory:
    kind: Literal["linked", "repeated"]
    runtime_changed: bool
    revision_changed: bool
    paths: dict[str, tuple[str, ...]]
    record_count: int


def native_trace(root: Path, view: ReportView) -> Trace:
    """Use fixed members of the same materialized snapshot as the native view."""
    report = view.technical
    if report.get("metric") != "exact_match" or len(view.metrics) != 1:
        raise ValueError("Comparison requires complete native exact-match reports.")
    metric = view.metrics[0]
    cases = metric.cases
    if (
        cases is None
        or metric.match_changes is None
        or cases.total != report.get("record_count")
        or cases.total != len(cases.population)
    ):
        raise ValueError("Comparison requires complete, reconciled case records.")
    try:
        trace = _bound_trace(root)
    except (ValueError, OSError):
        # Provider schema errors can include raw outputs and other local details.
        raise ValueError(
            "The schedule, identity or observation bindings are invalid."
        ) from None
    if cases.total != len(trace.records) or {c.key for c in cases.population} != {
        record_id for record_id, _ in trace.records
    }:
        raise ValueError("The report does not cover the complete schedule.")
    return trace


def _bound_trace(root: Path) -> Trace:
    def digest(role: str) -> str:
        raw = read_regular_file_bytes(
            root / "inputs" / f"{role}.json", label=role, max_bytes=MAX_IDENTITY_BYTES
        )
        identity = parse_json_object(raw, label=role)
        if (
            identity.get("role") != role
            or identity.get("format") != EVIDENCE_INPUT_IDENTITY_FORMAT
        ):
            raise ValueError("Invalid input identity.")
        return normalize_digest(identity.get("digest", ""), label=role)

    schedule = load_runtime_behavioral_schedule(root / EVIDENCE_PATHS["schedule"])
    if digest("dataset") != f"sha256:{schedule.schedule_sha256}":
        raise ValueError("The dataset identity does not match the schedule.")
    loaded = {
        member: read_regular_file_bytes(
            root / path, label=member, max_bytes=MAX_EVIDENCE_BYTES
        )
        for member, path in EVIDENCE_PATHS.items()
        if member.startswith(("baseline_", "subject_"))
    }
    # Reconstruct the ledger from the provider receipts and observations. Equal
    # scores alone would also join two different wrong answers.
    paired = derive_paired_records(
        schedule=schedule,
        metric="exact_match",
        baseline=_runtime_side_from_loaded("baseline", loaded),
        subject=_runtime_side_from_loaded("subject", loaded),
        baseline_identity_digest=digest("baseline"),
        subject_identity_digest=digest("subject"),
        baseline_runtime_digest=digest("baseline_runtime"),
        subject_runtime_digest=digest("subject_runtime"),
    )
    ledger = read_regular_file_bytes(
        root / "records/paired-records.json",
        label="paired records",
        max_bytes=MAX_EVIDENCE_BYTES,
    )
    if canonical_json_bytes(paired) != ledger:
        raise ValueError("Paired records do not match the bound observations.")
    rows = cast(list[dict[str, Any]], paired["records"])

    request = parse_json_object(
        read_regular_file_bytes(
            root / EVIDENCE_PATHS["request"],
            label="request",
            max_bytes=MAX_EVIDENCE_BYTES,
        ),
        label="request",
    )
    if (
        evaluation_request_errors(request)
        or request_metric(request) != "exact_match"
        or dataset_preparation_binding_errors(request, schedule)
    ):
        raise ValueError("Invalid comparison request.")

    def side(role: str) -> _Side:
        receipt = decode_runtime_provider_receipt(loaded[f"{role}_provider_receipt"])
        runtime = asdict(receipt)
        del runtime["artifact_identity"], runtime["scoring_observation_sha256"]
        # Provider receipts omit some declared settings, including GGUF
        # threads and prompt batch sizes. Qualify revision differences separately.
        declared = request["comparison"][role]["runtime"]["settings"]
        runtime["requested"] = {
            k: v for k, v in declared.items() if k != "immutable_revision"
        }
        return _Side(
            artifact=receipt.artifact_identity,
            runtime=sha256_digest(canonical_json_bytes(runtime)),
            observations=tuple(row[role]["observation_record_digest"] for row in rows),
            matches="".join("1" if row[role]["score"] else "0" for row in rows),
        )

    return Trace(
        schedule.schedule_sha256,
        tuple((r.record_id, r.input_sha256) for r in schedule.records),
        side("baseline"),
        side("subject"),
    )


def _aligned(left: _Side, right: _Side) -> bool:
    if left.observations != right.observations or left.matches != right.matches:
        return False
    a, b = left.artifact, right.artifact
    # A recorded revision may differ only when the checkpoint tree and every
    # other artifact field, including the tokenizer and model ID, are identical.
    return a == b or (
        isinstance(a, HFSnapshotArtifactIdentity)
        and isinstance(b, HFSnapshotArtifactIdentity)
        and a.checkpoint_tree_sha256 is not None
        and replace(a, immutable_revision=b.immutable_revision) == b
    )


def compare_traces(previous: Trace, current: Trace) -> Trajectory:
    """Group repeated pairs or linked observations without inferring causality."""
    if previous.schedule != current.schedule:
        raise ValueError("Comparison requires the same evaluation schedule.")
    if not previous.records or previous.records != current.records:
        raise ValueError("Comparison requires identical ordered record IDs and inputs.")

    pairs = [(previous.baseline, current.baseline), (previous.subject, current.subject)]
    repeated = all(_aligned(a, b) for a, b in pairs)
    scores = [current.baseline.matches, current.subject.matches]
    if not repeated:
        if not _aligned(previous.subject, current.baseline):
            raise ValueError(
                "The reports lack matching intermediate artifact and case observations."
            )
        pairs = [(previous.subject, current.baseline)]
        scores.insert(0, previous.baseline.matches)

    return Trajectory(
        kind="repeated" if repeated else "linked",
        runtime_changed=any(a.runtime != b.runtime for a, b in pairs),
        revision_changed=any(a.artifact != b.artifact for a, b in pairs),
        paths=_paths([k for k, _ in current.records], scores),
        record_count=len(current.records),
    )


def _paths(ids: list[str], scores: list[str]) -> dict[str, tuple[str, ...]]:
    paths: dict[str, list[str]] = {
        "".join(bits): [] for bits in product("01", repeat=len(scores))
    }
    for record_id, bits in zip(ids, zip(*scores, strict=True), strict=True):
        paths["".join(bits)].append(record_id)
    return {key: tuple(members) for key, members in paths.items()}


def compare_captured(
    previous: ReportView,
    current: ReportView,
    previous_data: dict[str, dict[str, Any]],
    current_data: dict[str, dict[str, Any]],
) -> Trajectory:
    """Require identical recorded runs and planned cases before linking captures."""
    if (
        previous.unsigned
        or current.unsigned
        or not previous.captured_runs
        or not current.captured_runs
    ):
        raise ValueError("Comparison requires two signed captured reports.")

    from invarlock.evaluator_capture import verify_input_pair

    def cases(data: dict[str, dict[str, Any]], side: str) -> dict[str, dict[str, Any]]:
        records = data[side]["records"]
        indexed = {row["id"]: row for row in records}
        if not indexed or len(indexed) != len(records):
            raise ValueError("Comparison requires unique captured case IDs.")
        return indexed

    # Context can include the upstream answer. Compare planned case fields and
    # the original input projection under the same rules as captured evaluation.
    plan = cases(current_data, "baseline")
    for data, role in (
        (current_data, "subject"),
        (previous_data, "baseline"),
        (previous_data, "subject"),
    ):
        other = cases(data, role)
        if other.keys() != plan.keys():
            raise ValueError("Comparison requires the same captured case IDs.")
        for key, left in plan.items():
            right = other[key]
            verify_input_pair(left, right)
            if any(
                canonical_json_bytes(left[field]) != canonical_json_bytes(right[field])
                for field in ("input", "expected", "metadata")
            ):
                raise ValueError(
                    "Comparison requires the same cases, inputs, references and metadata."
                )
    if previous.captured_runs == current.captured_runs:
        return Trajectory("repeated", False, False, {}, len(plan))
    if previous.captured_runs[1] != current.captured_runs[0]:
        raise ValueError("Comparison requires the same intermediate captured run.")

    def literal(view: ReportView) -> dict[str, str]:
        for metric in view.metrics:
            if metric.match_changes and metric.cases:
                outcomes = {row.key: row.outcome for row in metric.cases.population}
                if outcomes.keys() == plan.keys():
                    return outcomes
        raise ValueError(
            "Linked captures require complete literal exact-match results."
        )

    left, right = literal(previous), literal(current)
    ids = sorted(plan)
    first = "".join("1" if left[i] in {"Both matched", "Lost"} else "0" for i in ids)
    middle = "".join("1" if left[i] in {"Both matched", "Gained"} else "0" for i in ids)
    last = "".join("1" if right[i] in {"Both matched", "Gained"} else "0" for i in ids)
    return Trajectory(
        "linked", False, False, _paths(ids, [first, middle, last]), len(ids)
    )

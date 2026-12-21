"""Read descriptive context and artifact labels from a signed native snapshot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from invarlock._native_report.bindings import load_object_with_bytes


def read_subjects(
    evidence: Path,
) -> tuple[tuple[tuple[str, str], ...], dict[str, dict[str, Any]]]:
    subjects = []
    identities = {}
    for role, label in (
        ("baseline", "Baseline artifact"),
        ("subject", "Candidate artifact"),
    ):
        identity, _ = load_object_with_bytes(
            evidence / "inputs" / f"{role}.json",
            label=f"{role} identity",
        )
        identities[role] = identity
        locator = identity.get("locator")
        display = (
            locator if isinstance(locator, str) and locator else str(identity["digest"])
        )
        subjects.append((label, display))
    return tuple(subjects), identities


def read_context(
    evidence: Path,
    report: dict[str, Any],
    identities: dict[str, dict[str, Any]],
) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    """Project descriptive facts only after the materialized pack is authenticated."""

    def mapping(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    def text(value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            return "Unavailable in evidence"
        return value[:256] + ("… (preview)" if len(value) > 256 else "")

    request_path = evidence / "request.json"
    request = (
        load_object_with_bytes(request_path, label="normalized request")[0]
        if request_path.exists()
        else {}
    )
    comparison = mapping(request.get("comparison"))
    mode = mapping(request.get("execution")).get("mode")
    context = [
        (
            "Workflow",
            {"run": "Runtime execution", "import": "Imported runtime evidence"}.get(
                mode, "Unavailable in evidence"
            )
            if isinstance(mode, str)
            else "Unavailable in evidence",
        ),
        ("Task", text(comparison.get("task"))),
        ("Paired records", f"{report['record_count']:,}"),
    ]
    for side, label in (("baseline", "Baseline"), ("subject", "Candidate")):
        selected = mapping(comparison.get(side))
        context.extend(
            (
                (
                    label + " model ID",
                    text(mapping(selected.get("artifact")).get("model_id")),
                ),
                (
                    label + " provider",
                    text(mapping(selected.get("runtime")).get("provider")),
                ),
            )
        )
    dataset, _ = load_object_with_bytes(
        evidence / "inputs" / "dataset.json",
        label="dataset identity",
    )
    context.append(("Schedule digest", text(dataset.get("digest"))))
    preparation = mapping(comparison.get("dataset"))
    context.extend(
        (
            ("Dataset", text(preparation.get("name") or dataset.get("locator"))),
            ("Dataset split", text(preparation.get("split"))),
        )
    )
    if mode == "run" and preparation:
        context.extend(
            (
                ("Dataset source SHA-256", text(preparation.get("source_sha256"))),
                ("Dataset source format", text(preparation.get("source_format"))),
            )
        )
        for key, label in (
            ("selected_record_count", "Selected records"),
            ("limit", "Selection limit"),
        ):
            value = preparation.get(key)
            context.append(
                (
                    label,
                    f"{value:,}"
                    if type(value) is int and value >= 0
                    else "Not specified",
                )
            )
    baseline = identities["baseline"].get("digest")
    subject = identities["subject"].get("digest")
    changes = (
        "Baseline and candidate have the same authenticated artifact digest."
        if baseline == subject
        else "Baseline and candidate have different authenticated artifact digests. These digests alone do not establish how the candidate was produced.",
    )
    return tuple(context), changes

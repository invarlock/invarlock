from __future__ import annotations

import copy
import errno
import json
import math
import os
from pathlib import Path

import pytest

from invarlock import captured_contracts
from invarlock._native_report import bindings, checks
from invarlock._native_report.validation import validate_comparison_report
from invarlock._native_report.view import _report_view
from invarlock.evidence_pack_contract import (
    build_comparison_report,
    canonical_json_bytes,
)
from invarlock.evidence_reporting import EvidenceReportError, render_evidence
from invarlock.filesystem import atomic_file
from invarlock.report_presentation import render_html, render_markdown
from tests.evidence_packs._support_reports import _evidence, _report


def _nll_report(*, subject: float = 1.05, maximum: float = 1.1) -> dict[str, object]:
    return build_comparison_report(
        comparison_id="model-comparison",
        paired_records={
            "format": "invarlock/paired-records-v1",
            "metric": "normalized_nll_per_utf8_byte",
            "schedule_sha256": "0" * 64,
            "records": [
                {
                    "record_id": "one",
                    "baseline": {"score": 1.0},
                    "subject": {"score": subject},
                },
                {
                    "record_id": "two",
                    "baseline": {"score": 1.0},
                    "subject": {"score": subject},
                },
            ],
            "derived_measurements": {
                "perplexity_ratio": {
                    "status": "unavailable",
                    "basis": "authenticated_target_likelihood",
                    "method": "target_token_weighted_perplexity_ratio_v1",
                    "reason": "target_token_counts_unavailable",
                }
            },
        },
        policy={
            "resolved_policy": {
                "metrics": {"normalized_nll_per_utf8_byte": {"ratio_max": maximum}}
            }
        },
        policy_digest="sha256:" + "a" * 64,
    )


@pytest.mark.parametrize("reason", [[], {}], ids=["array", "object"])
def test_render_rejects_structured_perplexity_unavailability_reason(
    tmp_path: Path, reason: object
) -> None:
    report = _nll_report()
    report["derived_measurements"]["perplexity_ratio"]["reason"] = reason
    evidence, _ = _evidence(tmp_path, report_payload=report)
    output = tmp_path / "report.md"

    with pytest.raises(
        EvidenceReportError, match="derived perplexity_ratio unavailability is invalid"
    ) as caught:
        render_evidence(evidence, markdown_path=output)

    assert caught.value.exit_code == 2
    assert caught.value.written_outputs == {}
    assert not output.exists()


def test_closed_report_renderer_covers_normalized_nll_and_html_escaping() -> None:
    report = _nll_report()
    report["comparison_id"] = "<comparison>"

    closed = validate_comparison_report(report)
    markdown = render_markdown(
        _report_view(closed, evidence_signer="sha256:" + "a" * 64, observations=[])
    )
    html = render_html(
        _report_view(closed, evidence_signer="<unsafe-signer>", observations=[])
    )

    assert "Normalized negative log-likelihood" in markdown
    assert "| 1 nats / byte | 1.05 nats / byte | 1.05 ratio | 2 |" in markdown
    assert (
        "| Finite-schedule upper ratio bound | 1.05 | &lt;= 1.1 | Passed |" in markdown
    )
    assert "&lt;comparison&gt;" in html
    assert "&lt;unsafe-signer&gt;" in html
    assert "Inventory, checksums and embedded evidence signature verified" in html
    assert "Not performed by report" in html
    assert (
        "Perplexity interpretation unavailable: target token counts unavailable"
        in markdown
    )
    assert "Acceptance uses normalized NLL per expected UTF-8 byte" in markdown


def test_closed_report_renderer_explains_side_accuracy_qualification() -> None:
    report = build_comparison_report(
        comparison_id="model-comparison",
        paired_records={
            "format": "invarlock/paired-records-v1",
            "metric": "exact_match",
            "schedule_sha256": "0" * 64,
            "records": [
                {
                    "record_id": "one",
                    "baseline": {"score": 1.0},
                    "subject": {"score": 0.0},
                }
            ],
        },
        policy={
            "resolved_policy": {
                "metrics": {
                    "exact_match": {
                        "delta_min_pp": -100.0,
                        "minimum_side_accuracy": 0.5,
                    }
                }
            }
        },
        policy_digest="sha256:" + "a" * 64,
    )

    view = _report_view(
        validate_comparison_report(report),
        evidence_signer="sha256:" + "a" * 64,
        observations=[],
    )
    markdown = render_markdown(view)

    assert "| Baseline accuracy | 100% | &gt;= 50% | Passed |" in markdown
    assert "| Candidate accuracy | 0% | &gt;= 50% | Not met |" in markdown
    assert "The candidate accuracy was below the required minimum." in markdown


@pytest.mark.parametrize("side", ["baseline", "subject"])
@pytest.mark.parametrize("minimum", [0.7, math.nextafter(0.7, 1)])
def test_accuracy_floor_preserves_adjacent_values_in_checks(side, minimum):
    from invarlock.exact_match_sensitivity import _native_report

    scores = [1] * 7 + [0] * 3
    report = _native_report(
        scores if side == "baseline" else [1] * 10,
        scores if side == "subject" else [1] * 10,
        {"delta_min_pp": -100, "minimum_side_accuracy": minimum},
    )
    before = copy.deepcopy(report)
    view = _report_view(
        validate_comparison_report(report),
        evidence_signer="example",
        observations=[],
    )
    name = "Baseline accuracy" if side == "baseline" else "Candidate accuracy"
    check = next(c for c in view.metrics[0].checks if c.name == name)
    assert minimum * 100 == 70
    if minimum == 0.7:
        assert check.passed and view.decision == "pass"
        assert (check.observed, check.required) == ("70%", ">= 70%")
    else:
        assert not check.passed and view.decision == "fail"
        assert check.observed == "0.7 (fraction)"
        assert check.required == ">= 0.7000000000000001 (fraction)"
        for page in (
            render_markdown(view),
            render_html(view),
        ):
            assert "0.7000000000000001" in page and "fraction" in page
    assert report == before


def test_closed_report_rejects_internally_contradictory_values() -> None:
    report = _report()
    report["comparison"] = {
        "kind": "exact_match_delta_pp",
        "value": 49.0,
        "minimum": -1.0,
    }
    with pytest.raises(EvidenceReportError, match="does not match the side means"):
        validate_comparison_report(report)

    report = _report()
    report["verdict"] = "fail"
    with pytest.raises(EvidenceReportError, match="verdict does not match"):
        validate_comparison_report(report)


def test_score_comparison_checks_side_means_before_paired_outcomes() -> None:
    report = _report()
    report["comparison"] = {
        "kind": "exact_match_delta_pp",
        "value": 49.0,
        "minimum": -1.0,
    }
    report["paired_binary"] = {}
    with pytest.raises(EvidenceReportError, match="does not match the side means"):
        validate_comparison_report(report)


def test_ratio_checks_derived_measurements_before_side_means() -> None:
    report = _nll_report()
    report["comparison"] = {
        "kind": "normalized_nll_ratio",
        "value": 1.04,
        "maximum": 1.1,
    }
    report["derived_measurements"] = {}
    with pytest.raises(EvidenceReportError, match="derived measurements are invalid"):
        validate_comparison_report(report)


def test_render_rejects_unsafe_evidence_root_and_html_destination(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(tmp_path)
    alias = tmp_path / "evidence-link"
    alias.symlink_to(evidence, target_is_directory=True)
    with pytest.raises(EvidenceReportError, match="real directory"):
        render_evidence(alias)

    with pytest.raises(EvidenceReportError, match="must name a regular file"):
        render_evidence(evidence, html_path=Path("/"))


def test_report_error_exposes_stable_exit_code() -> None:
    assert EvidenceReportError("invalid").exit_code == 2
    assert EvidenceReportError("write failed", exit_code=1).exit_code == 1


def _qualified_exact_report() -> dict[str, object]:
    return build_comparison_report(
        comparison_id="qualified",
        paired_records={
            "format": "invarlock/paired-records-v1",
            "metric": "exact_match",
            "schedule_sha256": "0" * 64,
            "records": [
                {
                    "record_id": "one",
                    "baseline": {"score": 1.0},
                    "subject": {"score": 1.0},
                },
                {
                    "record_id": "two",
                    "baseline": {"score": 0.0},
                    "subject": {"score": 1.0},
                },
            ],
        },
        policy={
            "resolved_policy": {
                "metrics": {
                    "exact_match": {
                        "delta_min_pp": -100.0,
                        "minimum_record_count": 2,
                        "maximum_interval_width_pp": 200.0,
                    }
                }
            }
        },
        policy_digest="sha256:" + "a" * 64,
    )


def _replace_nll_comparison_with_exact_kind(value: dict[str, object]) -> None:
    comparison = value["comparison"]
    assert isinstance(comparison, dict)
    comparison.pop("maximum")
    comparison.update(kind="exact_match_delta_pp", minimum=-10.0)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value.update(policy_digest=""), "policy_digest is invalid"),
        (lambda value: value.update(record_count=0), "record_count is invalid"),
        (
            lambda value: value["subject"].update(mean_score=2.0),
            "score means must be between zero and one",
        ),
        (
            lambda value: value["comparison"].update(value=101.0),
            "score comparison is out of range",
        ),
        (
            lambda value: value["comparison"].update(minimum=-101.0),
            "score policy limit is out of range",
        ),
        (
            lambda value: value["uncertainty"].update(lower=-101.0),
            "score uncertainty is out of range",
        ),
        (lambda value: value.update(uncertainty=[]), "uncertainty is invalid"),
        (
            lambda value: value["uncertainty"].update(extra=True),
            "uncertainty is invalid",
        ),
        (
            lambda value: value["uncertainty"].update(method="other"),
            "uncertainty method is invalid",
        ),
        (
            lambda value: value["uncertainty"].update(scope="other"),
            "uncertainty scope is invalid",
        ),
        (
            lambda value: value["uncertainty"].update(interval_mass=0.9),
            "uncertainty mass is invalid",
        ),
        (
            lambda value: value["uncertainty"].update(lower=60.0, upper=50.0),
            "uncertainty bounds are invalid",
        ),
        (lambda value: value.update(paired_binary=[]), "paired_binary is invalid"),
        (
            lambda value: value["paired_binary"].update(discordant_pairs=0),
            "paired_binary counts are invalid",
        ),
        (
            lambda value: value["paired_binary"].update(
                mcnemar_exact_two_sided_p_value=2.0
            ),
            "paired_binary values are invalid",
        ),
        (
            lambda value: value["paired_binary"].update(
                effect_size_confidence_interval={}
            ),
            "paired_binary values are invalid",
        ),
        (lambda value: value.update(extra=True), "fields are invalid"),
        (lambda value: value.update(format="other"), "format is invalid"),
        (lambda value: value.update(comparison_id=""), "comparison_id is invalid"),
        (lambda value: value.update(record_count=True), "record_count is invalid"),
        (lambda value: value.update(baseline=[]), "baseline is invalid"),
        (
            lambda value: value["baseline"].update(mean_score=True),
            "baseline.mean_score must be a number",
        ),
        (lambda value: value.update(comparison=[]), "comparison is invalid"),
        (
            lambda value: value["comparison"].update(kind="other"),
            "comparison is invalid",
        ),
        (
            lambda value: value["comparison"].update(value=True),
            "comparison.value must be a number",
        ),
        (
            lambda value: value["comparison"].update(value=10**400),
            "comparison.value must be finite",
        ),
        (
            lambda value: value["comparison"].update(value=float("inf")),
            "comparison.value must be finite",
        ),
        (lambda value: value.update(verdict="unknown"), "verdict is invalid"),
    ],
)
def test_closed_report_rejects_invalid_fields_and_numeric_values(
    mutate: object, message: str
) -> None:
    report = _report()
    assert callable(mutate)
    mutate(report)
    with pytest.raises(EvidenceReportError, match=message):
        validate_comparison_report(report)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            _replace_nll_comparison_with_exact_kind,
            "metric and comparison kind",
        ),
        (
            lambda value: value["uncertainty"].update(extra=True),
            "uncertainty is invalid",
        ),
        (
            lambda value: value["uncertainty"].update(method="other"),
            "uncertainty method is invalid",
        ),
        (
            lambda value: value["uncertainty"].update(scope="other"),
            "uncertainty scope is invalid",
        ),
        (
            lambda value: value["uncertainty"].update(replicates=1024),
            "uncertainty replicates are invalid",
        ),
        (
            lambda value: value["baseline"].update(mean_score=0.0),
            "ratio means must be non-negative",
        ),
        (
            lambda value: value["comparison"].update(maximum=0.0),
            "ratio comparison and uncertainty",
        ),
        (
            lambda value: value.update(derived_measurements={}),
            "derived measurements are invalid",
        ),
        (
            lambda value: value["comparison"].update(value=1.01),
            "does not match the side means",
        ),
    ],
)
def test_closed_nll_report_rejects_invalid_resampling_and_ratio_surfaces(
    mutate: object, message: str
) -> None:
    report = _nll_report()
    assert callable(mutate)
    mutate(report)
    with pytest.raises(EvidenceReportError, match=message):
        validate_comparison_report(report)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda value: value.update(sample_qualification=[]),
            "sample_qualification is invalid",
        ),
        (
            lambda value: value["sample_qualification"].update(record_count=[]),
            "record_count is invalid",
        ),
        (
            lambda value: value["sample_qualification"].update(interval_width=[]),
            "interval_width is invalid",
        ),
        (
            lambda value: value["sample_qualification"]["record_count"].update(
                minimum=0
            ),
            "values are invalid",
        ),
        (
            lambda value: value["sample_qualification"]["interval_width"].update(
                unit="ratio"
            ),
            "values are invalid",
        ),
        (
            lambda value: value["sample_qualification"]["record_count"].update(
                passed=False
            ),
            "verdict is invalid",
        ),
    ],
)
def test_closed_report_replays_sample_qualification_fields(
    mutate: object, message: str
) -> None:
    report = copy.deepcopy(_qualified_exact_report())
    assert callable(mutate)
    mutate(report)
    with pytest.raises(EvidenceReportError, match=message):
        validate_comparison_report(report)


def test_renderer_includes_available_perplexity_and_sample_qualification() -> None:
    report = _nll_report()
    report["derived_measurements"] = {
        "perplexity_ratio": {
            "status": "available",
            "basis": "authenticated_target_likelihood",
            "method": "target_token_weighted_perplexity_ratio_v1",
            "tokenizer_metadata_sha256": "b" * 64,
            "target_token_count": 2,
            "baseline_perplexity": 2.0,
            "subject_perplexity": 2.1,
            "ratio": 1.05,
        }
    }
    closed = validate_comparison_report(report)
    view = _report_view(closed, evidence_signer="sha256:" + "a" * 64, observations=[])
    assert "Baseline perplexity" in render_markdown(view, include_details=True)
    html = render_html(view)
    assert "Baseline perplexity" in html

    for rendered in (render_markdown(view), html):
        assert "Baseline perplexity: 2." in rendered
        assert "Candidate perplexity: 2.1." in rendered
        assert "Perplexity ratio: 1.05." in rendered
        assert "These derived values do not affect acceptance" in rendered

    qualified = validate_comparison_report(_qualified_exact_report())
    qualified_view = _report_view(
        qualified, evidence_signer="sha256:" + "a" * 64, observations=[]
    )
    assert "| Record count | 2 | &gt;= 2 | Passed |" in render_markdown(qualified_view)


def _manifest(evidence: Path) -> dict[str, object]:
    payload = json.loads((evidence / "manifest.json").read_bytes())
    assert isinstance(payload, dict)
    return payload


def test_shared_writer_cleans_up_when_stream_construction_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "report.html"
    opened: list[int] = []

    def fail(descriptor: int, *_args: object, **_kwargs: object):
        opened.append(descriptor)
        raise RuntimeError("injected stream construction failure")

    monkeypatch.setattr(os, "fdopen", fail)
    with pytest.raises(RuntimeError, match="stream construction"):
        captured_contracts.atomic_write(destination, b"<p>report</p>")
    assert not destination.exists()
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_shared_writer_never_removes_a_concurrent_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "report.html"

    def replace_and_fail(_descriptor: int, *_args: object, **_kwargs: object) -> object:
        destination.write_text("independent output", encoding="utf-8")
        raise OSError(errno.EIO, "injected stream construction failure")

    monkeypatch.setattr(os, "fdopen", replace_and_fail)
    with pytest.raises(OSError, match="stream construction|private staging"):
        captured_contracts.atomic_write(destination, b"<p>report</p>")
    assert destination.read_text(encoding="utf-8") == "independent output"
    assert list(tmp_path.iterdir()) == [destination]


def test_shared_writer_preserves_complete_output_on_postpublication_sync_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "report.html"
    published = False
    real_fsync = os.fsync
    real_rename = atomic_file._rename_no_replace

    def track_rename(**kwargs: object) -> int:
        nonlocal published
        result = real_rename(**kwargs)
        published = True
        return result

    def fail_after_publication(descriptor: int) -> None:
        if published:
            raise OSError(errno.EIO, "injected post-publication failure")
        real_fsync(descriptor)

    monkeypatch.setattr(atomic_file, "_rename_no_replace", track_rename)
    monkeypatch.setattr(os, "fsync", fail_after_publication)
    with pytest.raises(OSError, match="post-publication failure"):
        captured_contracts.atomic_write(destination, b"<p>report</p>")
    assert destination.read_text(encoding="utf-8") == "<p>report</p>"
    assert list(tmp_path.iterdir()) == [destination]


def test_shared_writer_retries_a_private_name_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    occupied = tmp_path / ".invarlock-write-occupied"
    occupied.write_text("independent output", encoding="utf-8")
    names = iter(("occupied", "available"))
    monkeypatch.setattr(atomic_file.secrets, "token_hex", lambda _length: next(names))

    destination = tmp_path / "report.html"
    captured_contracts.atomic_write(destination, b"<p>report</p>")

    assert occupied.read_text(encoding="utf-8") == "independent output"
    assert destination.read_text(encoding="utf-8") == "<p>report</p>"
    assert not (tmp_path / ".invarlock-write-available").exists()


def test_shared_writer_rejects_exhausted_private_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    occupied = tmp_path / ".invarlock-write-occupied"
    occupied.write_text("independent output", encoding="utf-8")
    monkeypatch.setattr(atomic_file.secrets, "token_hex", lambda _length: "occupied")

    with pytest.raises(OSError, match="allocate a private staging directory"):
        captured_contracts.atomic_write(tmp_path / "report.html", b"<p>report</p>")

    assert occupied.read_text(encoding="utf-8") == "independent output"
    assert list(tmp_path.iterdir()) == [occupied]


def test_shared_writer_does_not_unlink_an_unopened_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    occupied = tmp_path / ".invarlock-write-occupied"
    occupied.write_text("independent output", encoding="utf-8")
    real_open = os.open

    monkeypatch.setattr(atomic_file.secrets, "token_hex", lambda _length: "occupied")

    def fail_candidate_open(
        path: object, flags: int, *args: object, **kwargs: object
    ) -> int:
        if path == occupied.name and flags & os.O_WRONLY:
            raise OSError(errno.EMFILE, "injected open failure")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail_candidate_open)
    with pytest.raises(OSError, match="stream construction|private staging"):
        captured_contracts.atomic_write(tmp_path / "report.html", b"<p>report</p>")

    assert occupied.read_text(encoding="utf-8") == "independent output"
    assert list(tmp_path.iterdir()) == [occupied]


def test_shared_writer_preserves_a_rename_time_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "report.html"
    real_rename = atomic_file._rename_no_replace

    def occupy_then_rename(**kwargs: object) -> int:
        destination.write_text("independent output", encoding="utf-8")
        return real_rename(**kwargs)

    monkeypatch.setattr(atomic_file, "_rename_no_replace", occupy_then_rename)
    with pytest.raises(FileExistsError):
        captured_contracts.atomic_write(destination, b"<p>report</p>")

    assert destination.read_text(encoding="utf-8") == "independent output"
    assert list(tmp_path.iterdir()) == [destination]


def test_report_json_loader_and_manifest_path_inventory_fail_closed(
    tmp_path: Path,
) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_bytes(b"[]")
    with pytest.raises(EvidenceReportError, match="must be a JSON object"):
        bindings.load_object_with_bytes(invalid, label="input", max_bytes=10)
    invalid.write_bytes(b"{")
    with pytest.raises(EvidenceReportError):
        bindings.load_object_with_bytes(invalid, label="input", max_bytes=10)

    manifest = {
        "inputs": {"skip": None, "kept": {"path": "inputs/kept.json"}},
        "evidence": [],
        "paired_records": {"path": "records/paired.json"},
        "observations": {
            "skip": None,
            "kept": {"path": "observations/kept.json"},
        },
    }
    assert bindings._manifest_payload_paths(manifest) == {
        "inputs/kept.json",
        "records/paired.json",
        "observations/kept.json",
    }
    assert bindings._manifest_payload_paths({"paired_records": None}) == set()


def test_observations_require_all_manifest_bindings(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path, with_observation=True)
    manifest = _manifest(evidence)
    loaded, errors = bindings._load_observations(evidence, manifest)
    assert len(loaded) == 1 and not errors

    missing = manifest.copy()
    del missing["observations"]
    assert bindings._load_observations(evidence, missing) == (
        [],
        ["normalized request observations are missing from manifest"],
    )

    inputs = manifest["inputs"]
    assert isinstance(inputs, dict)
    for role in ("dataset", "policy", "baseline", "subject"):
        entry = inputs[role]
        unbound = {**entry, "material_digest": None}
        candidate = {**manifest, "inputs": {**inputs, role: unbound}}
        assert bindings._load_observations(evidence, candidate) == (
            [],
            ["manifest observation bindings are unavailable"],
        )
        assert bindings._reference_binding_errors(evidence, candidate) == [
            f"manifest material digest does not bind {entry['path']}"
        ]


def test_observation_loader_rejects_each_untrusted_manifest_surface(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(tmp_path, with_observation=True)
    manifest = _manifest(evidence)

    cases: list[tuple[dict[str, object], str]] = []
    missing_request = copy.deepcopy(manifest)
    missing_request["evidence"] = {}
    cases.append((missing_request, "request reference is invalid"))

    unsafe_request = copy.deepcopy(manifest)
    unsafe_request["evidence"]["request"]["path"] = "../request.json"  # type: ignore[index]
    cases.append((unsafe_request, "request path is unsafe"))

    invalid_references = copy.deepcopy(manifest)
    invalid_references["observations"] = []
    cases.append((invalid_references, "manifest observations are invalid"))

    mismatched = copy.deepcopy(manifest)
    mismatched["observations"] = {}
    cases.append((mismatched, "do not match normalized request"))

    invalid_inputs = copy.deepcopy(manifest)
    invalid_inputs["inputs"] = []
    cases.append((invalid_inputs, "manifest inputs are invalid"))

    unavailable_bindings = copy.deepcopy(manifest)
    unavailable_bindings["comparison_id"] = None
    cases.append((unavailable_bindings, "bindings are unavailable"))

    invalid_entry = copy.deepcopy(manifest)
    invalid_entry["observations"]["spectral-summary"] = []  # type: ignore[index]
    cases.append((invalid_entry, "entry is invalid"))

    invalid_path = copy.deepcopy(manifest)
    invalid_path["observations"]["spectral-summary"]["path"] = None  # type: ignore[index]
    cases.append((invalid_path, "path is invalid"))

    unsafe_observation = copy.deepcopy(manifest)
    unsafe_observation["observations"]["spectral-summary"]["path"] = "../x"  # type: ignore[index]
    cases.append((unsafe_observation, "path is unsafe"))

    for candidate, message in cases:
        loaded, errors = bindings._load_observations(evidence, candidate)
        assert loaded == []
        assert any(message in error for error in errors), (message, errors)

    request_path = evidence / "request.json"
    original_request = request_path.read_bytes()
    request_path.write_bytes(b"[]")
    assert bindings._load_observations(evidence, manifest)[1] == [
        "normalized request is not canonical JSON"
    ]
    request_path.write_bytes(canonical_json_bytes({"observations": {}}))
    assert (
        "observations are invalid"
        in bindings._load_observations(evidence, manifest)[1][0]
    )
    request_path.write_bytes(canonical_json_bytes({"observations": []}))
    assert (
        "do not match normalized request"
        in bindings._load_observations(evidence, manifest)[1][0]
    )
    request_path.write_bytes(original_request)


def test_observation_loader_reports_payload_binding_and_encoding_errors(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(tmp_path, with_observation=True)
    manifest = _manifest(evidence)
    observation_path = evidence / "observations/spectral-summary.json"
    original = observation_path.read_bytes()

    observation_path.write_bytes(b"[]")
    assert (
        "must be a JSON object" in bindings._load_observations(evidence, manifest)[1][0]
    )

    observation_path.write_bytes(json.dumps(json.loads(original), indent=2).encode())
    errors = bindings._load_observations(evidence, manifest)[1]
    assert any("canonical JSON" in error for error in errors)
    assert any("manifest digest" in error for error in errors)

    payload = json.loads(original)
    payload["payload"] = {"changed": True}
    observation_path.write_bytes(canonical_json_bytes(payload))
    errors = bindings._load_observations(evidence, manifest)[1]
    assert any("does not match normalized request" in error for error in errors)
    observation_path.write_bytes(original)


def test_reference_binding_checker_covers_identity_and_record_failures(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(tmp_path)
    manifest = _manifest(evidence)

    baseline = evidence / "inputs/baseline.json"
    baseline.write_bytes(b"[]")
    errors = bindings._reference_binding_errors(evidence, manifest)
    assert any("must be a JSON object" in error for error in errors)
    assert any("manifest digest" in error for error in errors)

    baseline.write_bytes(b"{")
    errors = bindings._reference_binding_errors(evidence, manifest)
    assert any("valid JSON" in error for error in errors)

    records = evidence / "records/paired-records.json"
    records.write_bytes(canonical_json_bytes({"records": []}))
    errors = bindings._reference_binding_errors(evidence, manifest)
    assert any("digest does not bind paired records" in error for error in errors)
    assert any("count does not bind paired records" in error for error in errors)

    records.write_bytes(b"{")
    assert any(
        "valid JSON" in error
        for error in bindings._reference_binding_errors(evidence, manifest)
    )

    assert (
        bindings._reference_binding_errors(
            evidence,
            {"inputs": [], "evidence": {"skip": None, "invalid": {"path": None}}},
        )
        == []
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.clear(), "side_accuracy is invalid"),
        (lambda value: value.update(minimum=1.1), "minimum is invalid"),
        (lambda value: value.update(baseline=[]), "baseline is invalid"),
        (
            lambda value: value["baseline"].update(observed=0.25),
            "baseline values are invalid",
        ),
        (lambda value: value.update(passed=False), "verdict is invalid"),
    ],
)
def test_side_accuracy_replay_rejects_every_untrusted_surface(
    mutation: object,
    message: str,
) -> None:
    value: dict[str, object] = {
        "minimum": 0.5,
        "baseline": {"observed": 1.0, "passed": True},
        "subject": {"observed": 1.0, "passed": True},
        "passed": True,
    }
    assert callable(mutation)
    mutation(value)

    with pytest.raises(EvidenceReportError, match=message):
        checks.validate_side_accuracy(
            value,
            metric="exact_match",
            side_means={"baseline": 1.0, "subject": 1.0},
        )


def test_native_tiny_ratio_keeps_loss_and_perplexity_distinct_from_one():
    report = _nll_report(subject=1.0004, maximum=1.0)
    assert report["verdict"] == "fail"
    report["derived_measurements"]["perplexity_ratio"] = {
        "status": "available",
        "basis": "authenticated_target_likelihood",
        "method": "target_token_weighted_perplexity_ratio_v1",
        "tokenizer_metadata_sha256": "b" * 64,
        "target_token_count": 2,
        "baseline_perplexity": math.exp(1),
        "subject_perplexity": math.exp(1.0004),
        "ratio": math.exp(1.0004 - 1),
    }
    closed = validate_comparison_report(report)
    view = _report_view(closed, evidence_signer="example", observations=[])
    assert "a candidate-to-baseline ratio of 1.0004." in view.summary
    assert view.metrics[0].change == "1.0004 ratio"
    assert view.metrics[0].candidate == "1.0004 nats / byte"
    for rendered in (render_markdown(view), render_html(view)):
        assert "Perplexity ratio: 1.0004" in rendered
        assert "These derived values do not affect acceptance" in rendered

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from invarlock import evidence_pack_integrity as integrity
from invarlock import evidence_reporting as reporting
from invarlock.evidence_pack_contract import (
    EVIDENCE_PATHS,
    MAX_OBSERVATION_BYTES,
    build_comparison_report,
    canonical_json_bytes,
)
from invarlock.evidence_reporting import EvidenceReportError, render_evidence
from tests.evidence_packs._support_reports import _evidence, _report


def test_report_refuses_a_symlink_inside_the_snapshot_source(tmp_path: Path) -> None:
    evidence, _ = _evidence(tmp_path)
    (evidence / "link").symlink_to(evidence / "manifest.json")
    destination = tmp_path / "report.html"

    with pytest.raises(EvidenceReportError, match="must not contain symlinks"):
        render_evidence(evidence, html_path=destination)
    assert not destination.exists()


@pytest.mark.parametrize("location", ["source", "materialized"])
def test_report_checks_snapshot_stability_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    evidence, _ = _evidence(tmp_path)
    destination = tmp_path / "report.html"
    read_signed = reporting.read_signed_report

    def add_after_read(root: Path) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
        signed = read_signed(root)
        directory = evidence if location == "source" else root
        if location == "materialized":
            # Simulate a writer changing the read-only copy after validation.
            directory.chmod(0o700)
        (directory / "unexpected.json").write_bytes(b"{}")
        return signed

    monkeypatch.setattr(reporting, "read_signed_report", add_after_read)
    reason = (
        "snapshot changed" if location == "source" else "materialized inventory changed"
    )
    with pytest.raises(EvidenceReportError, match=reason):
        render_evidence(evidence, html_path=destination)
    assert not destination.exists()


def test_render_markdown_from_complete_evidence_signed_pack(
    tmp_path: Path,
) -> None:
    evidence, signer = _evidence(tmp_path)

    result = render_evidence(evidence, explain=True)

    assert "# InvarLock comparison report" in result.text
    assert "**Recorded policy result: Policy satisfied**" in result.text
    assert "| 50% | 100% | +50 pp | 2 |" in result.text
    assert "This report summarizes the evidence bundle." in result.text
    assert "embedded evidence signature verified" in result.text
    assert "independently supplied trust profile" in result.text
    assert "create the signed acceptance or rejection receipt" in result.text
    assert signer in result.text
    assert result.pack_manifest_digest == (
        "sha256:"
        + hashlib.sha256((evidence / "manifest.json").read_bytes()).hexdigest()
    )
    assert result.requested_outputs == result.written_outputs == {}
    assert "### Artifact: Differs" in result.text
    assert "**Baseline:** fixture://baseline" in result.text
    assert "**Candidate:** fixture://subject" in result.text


def test_render_html_is_self_contained_and_no_clobber(tmp_path: Path) -> None:
    evidence, signer = _evidence(tmp_path)
    html = tmp_path / "reports" / "report.html"

    result = render_evidence(evidence, html_path=html)

    assert result.written_outputs == {"html": str(html)}
    rendered = html.read_text(encoding="utf-8")
    assert '<h2 id="decision">Policy satisfied</h2>' in rendered
    assert "This report summarizes the evidence bundle." in rendered
    assert signer in rendered
    assert "fixture://baseline" in rendered
    assert rendered.index("fixture://subject") < rendered.index(
        "Results and requirements"
    )
    with pytest.raises(EvidenceReportError, match="already exists"):
        render_evidence(evidence, html_path=html)


def test_html_and_markdown_explain_every_configured_policy_check(
    tmp_path: Path,
) -> None:
    report = build_comparison_report(
        comparison_id="qualified-example",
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
                        "minimum_record_count": 3,
                        "maximum_interval_width_pp": 200.0,
                        "minimum_side_accuracy": 0.8,
                    }
                }
            }
        },
        policy_digest="sha256:" + "a" * 64,
    )
    assert report["verdict"] == "fail"
    evidence, _ = _evidence(tmp_path, report_payload=report)
    destination = tmp_path / "qualified.html"
    rendered = render_evidence(evidence, html_path=destination)
    html = destination.read_text()
    for name in (
        "Paired lower bound",
        "Record count",
        "Interval width",
        "Baseline accuracy",
        "Candidate accuracy",
    ):
        assert name in rendered.text
        assert name in html
    assert "Policy not met" in html
    assert "50%" in html and "80%" in html and "100%" in html
    assert "Not met" in html and "Passed" in html
    assert "Content-Security-Policy" in html
    assert "<script" not in html


@pytest.mark.parametrize("field", ["sample_qualification", "side_accuracy"])
def test_failed_relative_bound_still_validates_optional_checks(
    tmp_path: Path, field: str
) -> None:
    report = _report()
    report["comparison"]["minimum"] = 100.0
    report["verdict"] = "fail"
    report[field] = {"malformed": True}
    evidence, _ = _evidence(tmp_path, report_payload=report)
    with pytest.raises(EvidenceReportError, match=field):
        render_evidence(evidence, html_path=tmp_path / "invalid.html")
    assert not (tmp_path / "invalid.html").exists()


def test_render_html_rejects_a_destination_inside_the_evidence_pack(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(tmp_path)

    with pytest.raises(EvidenceReportError, match="outside the immutable evidence"):
        render_evidence(evidence, html_path=evidence / "rendered.html")

    assert not evidence.joinpath("rendered.html").exists()


def test_render_authenticated_observations_separately_from_verdict(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(tmp_path, with_observation=True)
    html = tmp_path / "observations.html"

    result = render_evidence(evidence, html_path=html, explain=True)

    assert "**Recorded policy result: Policy satisfied**" in result.text
    assert "## Authenticated observations" in result.text
    assert (
        "paired metric and policy remain the complete acceptance calculation"
        in result.text
    )
    assert "spectral-summary" in result.text
    assert '"verdict": "fail"' in result.text
    assert '"authority": "observation"' in result.text
    rendered = html.read_text(encoding="utf-8")
    assert "<summary>Authenticated observations</summary>" in rendered
    assert (
        "paired metric and policy remain the complete acceptance calculation"
        in rendered
    )


def test_render_rejects_signed_observation_payload_over_publisher_limit(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(
        tmp_path,
        with_observation=True,
        raw_observation_payload={"blob": "x" * MAX_OBSERVATION_BYTES},
    )

    with pytest.raises(
        EvidenceReportError,
        match=f"payload exceeds the {MAX_OBSERVATION_BYTES}-byte limit",
    ):
        render_evidence(evidence)


def test_render_rejects_signed_noncanonical_observation_envelope(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(
        tmp_path,
        with_observation=True,
        canonical_observation=False,
    )

    with pytest.raises(EvidenceReportError, match="must use canonical JSON"):
        render_evidence(evidence)


def test_render_rejects_duplicate_signed_observation_request_entries(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(
        tmp_path,
        with_observation=True,
        duplicate_observation_request=True,
    )

    with pytest.raises(
        EvidenceReportError,
        match="normalized request observation entry is invalid",
    ):
        render_evidence(evidence)


def test_render_escapes_authenticated_observation_payload_in_html(
    tmp_path: Path,
) -> None:
    evidence, _signer = _evidence(
        tmp_path,
        with_observation=True,
        raw_observation_payload={"note": "<script>alert('observation')</script>"},
    )
    html = tmp_path / "observation.html"

    render_evidence(evidence, html_path=html)

    rendered = html.read_text(encoding="utf-8")
    assert "<script>alert('observation')</script>" not in rendered
    assert "&lt;script&gt;alert(&#x27;observation&#x27;)&lt;/script&gt;" in rendered


def test_render_rejects_tampered_bound_report(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path)
    report_path = evidence / EVIDENCE_PATHS["evaluation_report"]
    report_path.write_bytes(canonical_json_bytes({**_report(), "verdict": "fail"}))

    with pytest.raises(EvidenceReportError, match="checksum mismatch"):
        render_evidence(evidence)


def test_render_rejects_unchecksummed_extra_file(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path)
    (evidence / "extra.txt").write_text("not part of the pack\n", encoding="utf-8")

    with pytest.raises(EvidenceReportError, match="extra files"):
        render_evidence(evidence)


def test_render_rejects_checksummed_file_outside_manifest(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path, checksummed_extra=True)

    with pytest.raises(EvidenceReportError, match="outside the evidence manifest"):
        render_evidence(evidence)


def test_render_rejects_tampered_evidence_signature(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path)
    signature_path = evidence / integrity.MANIFEST_SIGNATURE_FILENAME
    signature = json.loads(signature_path.read_text(encoding="utf-8"))
    signature["signature"]["value"] = base64.b64encode(b"\0" * 64).decode("ascii")
    signature_path.write_bytes(canonical_json_bytes(signature))

    with pytest.raises(EvidenceReportError, match="signature verification failed"):
        render_evidence(evidence)


def test_render_rejects_incomplete_pack(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path)
    (evidence / EVIDENCE_PATHS["subject_run_report"]).unlink()

    with pytest.raises(EvidenceReportError, match="missing"):
        render_evidence(evidence)


def test_render_rejects_authenticated_nonclosed_report(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path, report_extra_field=True)

    with pytest.raises(EvidenceReportError, match="fields are invalid"):
        render_evidence(evidence)


@pytest.mark.parametrize("field", ["comparison", "verdict"])
@pytest.mark.parametrize("invalid", [[], {}], ids=["array", "object"])
def test_render_rejects_structured_comparison_kind_and_verdict(
    tmp_path: Path, field: str, invalid: object
) -> None:
    report = _report()
    if field == "comparison":
        comparison = report["comparison"]
        assert isinstance(comparison, dict)
        comparison["kind"] = invalid
    else:
        report["verdict"] = invalid
    evidence, _ = _evidence(tmp_path, report_payload=report)
    output = tmp_path / "report.html"
    message = f"canonical report {field} is invalid"

    with pytest.raises(EvidenceReportError, match=message) as caught:
        render_evidence(evidence, html_path=output)

    assert caught.value.exit_code == 2
    assert caught.value.payload is not None
    assert caught.value.payload["errors"] == [message]
    assert caught.value.written_outputs == {}
    assert not output.exists()


def test_render_rejects_authenticated_semantically_false_verdict(
    tmp_path: Path,
) -> None:
    report = _report()
    report["verdict"] = "fail"
    evidence, _signer = _evidence(tmp_path, report_payload=report)

    with pytest.raises(EvidenceReportError, match="verdict does not match"):
        render_evidence(evidence)


@pytest.mark.parametrize(
    ("metric", "comparison"),
    [
        (
            "exact_match",
            {"kind": "normalized_nll_ratio", "value": 1.0, "maximum": 1.1},
        ),
        (
            "normalized_nll_per_utf8_byte",
            {"kind": "exact_match_delta_pp", "value": 0.0, "minimum": 0.0},
        ),
    ],
)
def test_render_rejects_metric_comparison_kind_contradiction(
    tmp_path: Path,
    metric: str,
    comparison: dict[str, object],
) -> None:
    report = _report()
    report["metric"] = metric
    report["comparison"] = comparison
    if metric == "normalized_nll_per_utf8_byte":
        report.pop("paired_binary")
        report["derived_measurements"] = {
            "perplexity_ratio": {
                "status": "unavailable",
                "basis": "authenticated_target_likelihood",
                "method": "target_token_weighted_perplexity_ratio_v1",
                "reason": "target_token_counts_unavailable",
            }
        }
    evidence, _signer = _evidence(tmp_path, report_payload=report)

    with pytest.raises(EvidenceReportError, match="do not agree"):
        render_evidence(evidence)


def test_render_rejects_signed_noncanonical_manifest(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path, canonical_manifest=False)

    with pytest.raises(EvidenceReportError, match="manifest is not canonical JSON"):
        render_evidence(evidence)


def test_render_rejects_non_manifest(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path, manifest_format="unsupported-pack")

    with pytest.raises(EvidenceReportError, match="manifest schema failed"):
        render_evidence(evidence)


def test_render_html_rejects_symlinked_output_parent(tmp_path: Path) -> None:
    evidence, _signer = _evidence(tmp_path)
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(real_parent, target_is_directory=True)

    with pytest.raises(EvidenceReportError, match="parent must be a real directory"):
        render_evidence(evidence, html_path=linked_parent / "report.html")
    assert not (real_parent / "report.html").exists()


@pytest.mark.parametrize("delta", [-0.25, -0.1])
def test_authenticated_report_rejects_shifted_side_means_with_unchanged_delta(
    tmp_path, delta
):
    report = _report()
    report["baseline"]["mean_score"] += delta
    report["subject"]["mean_score"] += delta
    # Both means still imply the original +50 pp change, but contradict the counts.
    evidence, _ = _evidence(tmp_path, report_payload=report)
    destination = tmp_path / "report.html"
    with pytest.raises(EvidenceReportError, match="side means.*paired outcome"):
        render_evidence(evidence, html_path=destination)
    assert not destination.exists()

"""Compare supplied local evidence without merging the recorded decisions."""

from __future__ import annotations

import json
import shutil

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.evidence_reporting import EvidenceReportError, render_evidence
from tests._evaluation_support import build_pack, example_project, write_snapshot
from tests.reporting.test_report_trajectory import (
    DIFFERENT_SCHEDULE,
    GGUF,
    HARNESS,
    INSPECT,
)


def test_linked_signed_reports_preserve_current_report_decision_and_identity(tmp_path):
    junit = tmp_path / "current.xml"
    original = render_evidence(GGUF, junit_path=junit)
    assert "case_comparisons" not in original.insights
    xml, html, data = (tmp_path / f"compared.{ext}" for ext in ("xml", "html", "json"))
    compared = render_evidence(
        GGUF,
        compare_with=INSPECT,
        junit_path=xml,
        html_path=html,
        insights_path=data,
    )
    assert compared.pack_manifest_digest == original.pack_manifest_digest
    assert compared.insights["decision"] == original.insights["decision"]
    assert compared.insights["metrics"] == original.insights["metrics"]
    assert xml.read_bytes() == junit.read_bytes()
    (item,) = compared.insights["case_comparisons"]
    assert item["previous_digest"] == render_evidence(INSPECT).pack_manifest_digest
    assert item["kind"] == "linked"
    assert item["record_count"] == 400
    assert len(item["groups"]["Earlier loss recovered"]) == 11
    assert len(item["groups"]["Earlier loss persisted"]) == 26
    assert sum(map(len, item["groups"].values())) == 400
    assert item["groups"]["Earlier loss recovered"][0] == "mmlu_pro_00375"
    assert json.loads(data.read_bytes()) == compared.insights
    for text in (html.read_text(), compared.text):
        assert "11 of 37 earlier losses recovered" in text
        assert "26 persisted" in text
        assert "runtime" in text and "revision" in text
        assert "57 of 400" in text
        assert "Earlier gain reversed" in text
        assert item["previous_digest"] in text
    assert "Earlier loss recovered" not in original.text


def test_cli_warns_against_recounting_identical_pairs(tmp_path):
    data = tmp_path / "insights.json"
    result = CliRunner().invoke(
        app,
        [
            "report",
            str(HARNESS),
            "--compare-with",
            str(INSPECT),
            "--insights",
            str(data),
        ],
        terminal_width=130,
    )
    assert result.exit_code == 0, result.output
    assert "same 400 paired observations" in result.output
    assert "Count these cases once" in result.output
    assert "runtime" in result.output
    (previous,) = json.loads(data.read_bytes())["case_comparisons"]
    assert previous["kind"] == "repeated"
    assert previous["record_count"] == 400


def test_misalignment_or_modified_prior_never_publishes(tmp_path):
    out = tmp_path / "report.md"
    prior = tmp_path / "prior"
    for source in (DIFFERENT_SCHEDULE, prior):
        with pytest.raises(EvidenceReportError):
            render_evidence(GGUF, compare_with=source, markdown_path=out)
        assert not out.exists()
    shutil.copytree(INSPECT, prior)
    with pytest.raises(EvidenceReportError):
        render_evidence(GGUF, compare_with=prior, markdown_path=prior / "out.md")
    assert not (prior / "out.md").exists()
    (prior / "manifest.json").write_text("{}")
    with pytest.raises(EvidenceReportError):
        render_evidence(GGUF, compare_with=prior, markdown_path=out)
    assert not out.exists()


def test_captured_repeated_scores_alone_do_not_establish_duplicate_evidence(tmp_path):
    left, right, policy = example_project("judge")
    first, second, other, local = (
        tmp_path / n for n in ("first", "second", "other", "local")
    )
    for directory in (first, second):
        write_snapshot(
            directory, build_pack(left, right, policy, key=Ed25519PrivateKey.generate())
        )
    write_snapshot(local, build_pack(left, right, policy))
    right["records"][0]["output"] += " "
    write_snapshot(
        other, build_pack(left, right, policy, key=Ed25519PrivateKey.generate())
    )
    result = render_evidence(second, compare_with=first)
    (item,) = result.insights["case_comparisons"]
    assert item["kind"] == "repeated"
    assert "same 40 paired observations" in result.text
    for source, target in [
        (first, other),
        (first, local),
        (local, first),
        (first, GGUF),
        (GGUF, first),
    ]:
        with pytest.raises(EvidenceReportError):
            render_evidence(target, compare_with=source)


def _captured_chain(tmp_path, *, earlier_loss=True, exact=True):
    from copy import deepcopy

    a, b, policy = example_project("classification")
    policy["slices"] = []
    policy["metrics"] = [policy["metrics"][0]]
    if exact:
        policy["metrics"][0].update(kind="exact_match", configuration={})
    c = deepcopy(a)
    c["run_id"] = "final"
    c["artifact_digest"] = "sha256:" + "c" * 64
    for index, (left, middle, right) in enumerate(
        zip(a["records"], b["records"], c["records"], strict=True)
    ):
        left["output"] = left["expected"]
        middle["output"] = (
            "other" if index == 3 and earlier_loss else middle["expected"]
        )
        right["output"] = "other" if index == 4 else right["expected"]
    first, second = tmp_path / "a", tmp_path / "b"
    key = Ed25519PrivateKey.generate()
    write_snapshot(first, build_pack(a, b, policy, key=key))
    write_snapshot(second, build_pack(b, c, policy, key=key))
    return first, second


@pytest.mark.parametrize("earlier_loss", [True, False])
def test_captured_literal_paths_require_same_run_and_inputs(tmp_path, earlier_loss):
    prior, current = _captured_chain(tmp_path, earlier_loss=earlier_loss)
    data = tmp_path / "s.json"
    result = CliRunner().invoke(
        app,
        ["report", str(current), "--compare-with", str(prior), "--insights", str(data)],
    )
    assert result.exit_code == 0, result.output
    (item,) = json.loads(data.read_text())["case_comparisons"]
    assert item["groups"]["New loss"] == ["case-4"]
    if earlier_loss:
        assert item["groups"]["Earlier loss recovered"] == ["case-3"]
        assert "1 of 1 earlier loss recovered" in result.stdout
    else:
        assert "no earlier losses" in result.stdout
        assert not item["groups"]["Earlier loss recovered"]
    assert not item["groups"]["Earlier loss persisted"]
    assert "Earlier gain reversed" in result.stdout
    assert "runtime differs" not in result.stdout


def test_captured_must_establish_unique_inputs_and_literal_match(tmp_path):
    from copy import deepcopy

    from invarlock.captured_reporting import _load, _view
    from invarlock.report_trajectory import compare_captured

    prior, current = _captured_chain(tmp_path, exact=False)
    with pytest.raises(EvidenceReportError, match="literal exact-match"):
        render_evidence(current, compare_with=prior)
    manifest, data, signer, _ = _load(prior)
    view = _view(manifest, data, signer)
    other = deepcopy(data)
    records = other["subject"]["records"]
    records[0]["input"] += " "
    with pytest.raises(ValueError, match="same cases"):
        compare_captured(view, view, data, other)
    records.pop(0)
    with pytest.raises(ValueError, match="same captured case IDs"):
        compare_captured(view, view, data, other)
    records.append(records[0])
    with pytest.raises(ValueError, match="unique"):
        compare_captured(view, view, data, other)


def test_no_comparison_for_sets_judge_packs_or_client_handoff(tmp_path):
    from tests.evidence_sets.support import fixture
    from tests.reporting.handoff import context

    root, _ = fixture(tmp_path)
    for path in (root, root / "judge"):
        with pytest.raises(EvidenceReportError, match="--compare-with"):
            render_evidence(path, compare_with=INSPECT)
    target = tmp_path / "package"
    result = CliRunner().invoke(
        app,
        [
            "report",
            str(GGUF),
            "--compare-with",
            str(INSPECT),
            "--package",
            str(target),
            "--review-context",
            str(context(tmp_path)),
        ],
    )
    assert result.exit_code != 0 and "--compare-with" in result.output
    assert not target.exists()


def test_projected_inputs_still_bind_the_original_case(tmp_path):
    from copy import deepcopy

    from invarlock.captured_reporting import _load, _view
    from invarlock.evaluator_capture import _project_record
    from invarlock.report_trajectory import compare_captured

    prior, _ = _captured_chain(tmp_path)
    manifest, data, signer, _ = _load(prior)
    view = _view(manifest, data, signer)
    for role in ("baseline", "subject"):
        records = data[role]["records"]
        records[0]["input"] = {"body": "same", "context": "one"}
        records[0] = _project_record(
            records[0], {"kind": "json-pointer", "pointer": "/input/body"}
        )
    other = deepcopy(data)
    other["baseline"]["records"][0]["context"]["input_projection"]["source"]["input"][
        "context"
    ] = "two"
    with pytest.raises(ValueError, match="projection"):
        compare_captured(view, view, data, other)


def test_linked_captured_evaluator_keeps_output_context(tmp_path):
    from invarlock.evaluation_records.adapters import _inspect
    from tests.evaluation_records.test_integration_audit import inspect_log

    a, b, policy = example_project("classification")
    policy["slices"] = []
    policy["metrics"] = [
        dict(
            policy["metrics"][0], kind="exact_match", configuration={}, minimum_count=1
        )
    ]
    for run, answer in ((a, "a"), (b, "different")):
        payload = inspect_log()
        payload["samples"][0]["output"]["choices"][0]["message"]["content"] = answer
        run["records"] = _inspect(payload)
    key = Ed25519PrivateKey.generate()
    first, second = tmp_path / "a", tmp_path / "b"
    write_snapshot(first, build_pack(a, b, policy, key=key))
    write_snapshot(second, build_pack(b, a, policy, key=key))
    repeats = render_evidence(first, compare_with=first)
    assert repeats.insights["case_comparisons"][0]["kind"] == "repeated"
    assert "same paired observation" in repeats.text
    paths = render_evidence(second, compare_with=first)
    assert paths.insights["case_comparisons"][0]["groups"][
        "Earlier loss recovered"
    ] == ["a"]

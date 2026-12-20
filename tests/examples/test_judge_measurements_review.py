from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples import judge_measurements_reference as ref
from examples import judge_measurements_review as review

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "examples/judge-measurements/references/k2-32b"


@pytest.fixture(scope="module")
def frozen():
    pins = json.loads((ARCHIVE / "archive.json").read_text())
    # The pin here tests transport binding; operators obtain it independently.
    pin = pins["reference_manifest_sha256"]
    return pin, review.pinned_files(ARCHIVE / "reference.zip", pin)


def filled(files, stage="rubric_development"):
    sheet = review.decode(
        files,
        ref.review_path(
            stage, "grounded_qa", reference_format=ref.reference_format(files)
        ),
    )
    return rate_cases(sheet)


def rate_cases(sheet):
    labels = [r["label"] for r in sheet["scale"]["ratings"]]
    for row in sheet["cases"]:
        row["response_1_rating"] = labels[0]
        row["response_2_rating"] = labels[-1]
        row["review_notes"] = "Reviewed against the supplied context."
    return sheet


# Start the costly bundle conversion early so other workers can replay the
# remaining cases while both review stages share the converted archive.
@pytest.fixture(scope="module")
def current_bundle(tmp_path_factory, frozen):
    _, files = frozen
    current = tmp_path_factory.mktemp("current-reference") / "current"
    # The ZIP fixture already authenticated every legacy byte. Rebuild from
    # that snapshot and let each review independently verify the new bundle.
    verified = ref.rebuild_bundle(
        files,
        current,
        ref.obj(ROOT / "examples/judge-measurements/k2-judge-templates.json"),
    )
    pin = ref.sha(ref.read(current / "reference.json"))
    assert verified["manifest_sha256"] == pin
    return current, pin


@pytest.mark.parametrize("stage", ["rubric_development", "final_validation"])
def test_current_bundle_reviews_use_neutral_records(tmp_path, current_bundle, stage):
    bundle, pin = current_bundle
    manifest = ref.obj(bundle / "reference.json")
    assert manifest["format"] == "invarlock/k2-judge-answer-reference-v2"
    template = f"reference_review/{stage}/grounded_qa.json"
    assert template in manifest["files"]
    completed = tmp_path / "completed.json"
    completed.write_bytes(ref.canonical_payload(rate_cases(ref.obj(bundle / template))))
    output = tmp_path / "review"
    result = review.complete_review(
        bundle=bundle,
        expected_sha256=pin,
        completed=completed,
        reviewer="reviewer-1",
        outcome="rubric_confirmed",
        output=output,
    )
    assert result["format"] == "invarlock/k2-single-reviewer-record-v2"
    assert result["agreement_protocol"]["id"] == "single-reviewer-exact-label-v2"
    labels = ref.obj(output / "reconciled-labels.json")
    selection = ref.obj(bundle / "grounded_qa/selection.json")
    expected = selection[
        "pilot" if stage == "rubric_development" else "reference_review"
    ]
    assert {row["case_id"] for row in labels} == set(expected)
    assert "human" not in ref.canonical_payload(result).decode()


@pytest.mark.parametrize("field", ["input", "response_1", "response_2", "review_id"])
def test_review_rejects_changed_immutable_case(frozen, field):
    _, files = frozen
    template = review.decode(files, "human_review/rubric_development/grounded_qa.json")
    sheet = filled(files)
    sheet["cases"][0][field] += "edited"
    with pytest.raises(ValueError, match="changed frozen"):
        review.validate_review(sheet, template)


@pytest.mark.parametrize(
    "change", ["rubric", "scale", "order", "missing", "label", "notes", "extra"]
)
def test_review_rejects_incomplete_or_modified_sheet(frozen, change):
    _, files = frozen
    template = review.decode(files, "human_review/rubric_development/grounded_qa.json")
    sheet = filled(files)
    if change == "rubric":
        sheet["rubric"]["text"] += "x"
    elif change == "scale":
        sheet["scale"]["ratings"][0]["value"] = "0.1"
    elif change == "order":
        sheet["cases"].reverse()
    elif change == "missing":
        sheet["cases"].pop()
    elif change == "label":
        sheet["cases"][0]["response_1_rating"] = None
    elif change == "notes":
        sheet["cases"][0]["review_notes"] = "é" * 2049
    else:
        sheet["cases"][0]["extra"] = True
    with pytest.raises(ValueError):
        review.validate_review(sheet, template)


def test_reconciliation_preserves_frozen_orientation(frozen):
    _, files = frozen
    sheet = filled(files)
    result = review.reconcile(sheet, review.decode(files, "grounded_qa/selection.json"))
    raw = review.decode(files, "grounded_qa/raw.json")
    answers = {
        side: {r["id"]: r["output"] for r in raw[role]}
        for side, role in (("baseline", "A"), ("subject", "B"))
    }
    by_id = {r["review_id"]: r for r in sheet["cases"]}
    for row in result:
        original = by_id[row["review_id"]]
        position = 1 if row["rating"] == original["response_1_rating"] else 2
        assert answers[row["side"]][row["case_id"]] == original[f"response_{position}"]
    assert len(result) == 80


def kwargs(tmp_path, frozen, **overrides):
    pin, files = frozen
    sheet = tmp_path / "completed.json"
    sheet.write_bytes(ref.canonical_payload(filled(files)))
    return dict(
        bundle=ARCHIVE / "reference.zip",
        expected_sha256=pin,
        completed=sheet,
        reviewer="reviewer-1",
        outcome="rubric_confirmed",
        output=tmp_path / "result",
        **overrides,
    )


def test_complete_review_freezes_record_and_refuses_overwrite(tmp_path, frozen):
    args = kwargs(tmp_path, frozen)
    result = review.complete_review(**args)
    assert result["format"] == "invarlock/k2-single-reviewer-record-v2"
    assert result["agreement_protocol"]["id"] == "single-reviewer-exact-label-v2"
    assert "human" not in ref.canonical_payload(result).decode()
    assert result["activation"] == "not_activated"
    assert result["agreement"] is None
    assert result["completed_review_sha256"] == ref.sha(
        ref.read(args["output"] / "completed-review.json")
    )
    assert not (args["output"] / "plan.json").exists()
    with pytest.raises(FileExistsError):
        review.complete_review(**args)


@pytest.mark.parametrize("pin", [None, "", "0" * 64, "../bad"])
def test_independent_pin_required(pin):
    with pytest.raises(ValueError):
        review.pinned_files(ARCHIVE / "reference.zip", pin)


@pytest.fixture
def pinned_review(frozen, monkeypatch):
    # Exercise review rules against fresh mappings of the authenticated bytes.
    # API, CLI, directory, overwrite and pin tests still use the real reader.
    pin, files = frozen
    archive_sha256 = ref.obj(ARCHIVE / "archive.json")["archive"]["sha256"]

    def snapshot(bundle, expected_sha256):
        assert bundle == ARCHIVE / "reference.zip"
        assert expected_sha256 == pin
        assert ref.sha(ref.read(bundle, ref.MAX_ARCHIVE_BYTES)) == archive_sha256
        return files.copy()

    monkeypatch.setattr(review, "pinned_files", snapshot)
    return frozen


def test_activation_requires_complete_pilot_measurements(tmp_path, pinned_review):
    args = kwargs(tmp_path, pinned_review, activate=True)
    with pytest.raises(ValueError, match="complete retained pilot"):
        review.complete_review(**args)
    assert not args["output"].exists()
    args["outcome"] = "revision_required"
    with pytest.raises(ValueError, match="rubric-confirmed"):
        review.complete_review(**args)
    assert not args["output"].exists()


def test_unrelated_measurements_cannot_activate(tmp_path, pinned_review):
    args = kwargs(
        tmp_path,
        pinned_review,
        activate=True,
        measurements=ROOT / "tests/fixtures/judge_measurements/measurements.json",
    )
    with pytest.raises(ValueError, match="measurements do not bind the supplied plan"):
        review.complete_review(**args)
    assert not args["output"].exists()


def test_activation_exports_exact_candidates_after_validation(
    tmp_path, pinned_review, monkeypatch
):
    # Collection replay has separate integration coverage; isolate activation ordering.
    _, files = pinned_review
    measured = {"completeness": {"status": "complete"}, "trials": []}
    measurement_path = tmp_path / "measurements.json"
    measurement_path.write_bytes(ref.canonical_payload(measured))
    seen = []
    monkeypatch.setattr(
        review, "validate_measurements", lambda *a, **kw: seen.append((a, kw))
    )
    args = kwargs(tmp_path, pinned_review, activate=True, measurements=measurement_path)
    result = review.complete_review(**args)
    assert seen and result["activation"] == "activated"
    candidate = review.decode(files, "grounded_qa/final/candidate_plan.json")
    for name in ("plan", "analysis_policy"):
        assert ref.obj(args["output"] / f"{name}.json") == candidate[name]


def test_agreement_counts_all_repetitions_and_missing_without_inflating_answers():
    labels = [{"case_id": "c", "side": "baseline", "rating": "good"}]
    measured = {
        "trials": [
            {
                "case_id": "c",
                "side": "baseline",
                "status": "complete",
                "parse": {"rating": label},
            }
            for label in ("good", "good", "bad")
        ]
        + [{"case_id": "c", "side": "baseline", "status": "failed"}]
    }
    result = review.agreement(labels, measured)
    assert result["reviewed_answers"] == 1
    assert result["scheduled_trials"] == 4
    assert result["incomplete_trials"] == 1
    assert result["exact_agreement"] == {"numerator": 2, "denominator": 3}
    assert result["confusion"] == [
        {"reference_label": "good", "judge": "bad", "count": 1},
        {"reference_label": "good", "judge": "good", "count": 2},
    ]
    assert result["protocol"]["id"] == "single-reviewer-exact-label-v2"
    assert result["protocol"]["aggregation"] == (
        "compare every scheduled judge repetition to one reference label"
    )
    assert "human" not in ref.canonical_payload(result).decode()
    assert "not inter-rater reliability" in result["protocol"]["scope"]


def test_final_validation_cannot_activate(tmp_path, pinned_review):
    args = kwargs(tmp_path, pinned_review, activate=True)
    args["completed"].write_bytes(
        ref.canonical_payload(filled(pinned_review[1], "final_validation"))
    )
    with pytest.raises(ValueError, match="pilot review"):
        review.complete_review(**args)
    assert not args["output"].exists()


def test_directory_snapshot_validates_every_pin(tmp_path, frozen):
    pin, files = frozen
    bundle = tmp_path / "reference"
    bundle.mkdir()
    for name, payload in files.items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    snap = review.pinned_files(bundle, pin)
    assert snap["grounded_qa/selection.json"] == files["grounded_qa/selection.json"]
    (bundle / "grounded_qa/selection.json").write_text("{}")
    with pytest.raises(ValueError, match="digest or size mismatch"):
        review.pinned_files(bundle, pin)


@pytest.mark.parametrize("extra", ("file", "symlink"))
def test_directory_snapshot_rejects_unlisted_entries(tmp_path, frozen, extra):
    pin, files = frozen
    bundle = tmp_path / "reference"
    bundle.mkdir()
    for name, payload in files.items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    unexpected = bundle / "unlisted"
    if extra == "file":
        unexpected.write_text("not retained", encoding="utf-8")
    else:
        unexpected.symlink_to(bundle / "reference.json")
    with pytest.raises(ValueError, match="unlisted|symlink|unexpected"):
        review.pinned_files(bundle, pin)


def test_measurement_loader_uses_the_full_measurement_contract_limit(
    tmp_path, monkeypatch
):
    seen = {}

    def read(_path, *, label, max_bytes):
        seen.update(label=label, max_bytes=max_bytes)
        return b"{}"

    monkeypatch.setattr(review, "read_regular_file_bytes", read)
    assert review.measurements_object(tmp_path / "measurements.json") == {}
    assert seen == {
        "label": "judge measurements",
        "max_bytes": review.MEASUREMENTS_MAX_BYTES,
    }
    assert review.MEASUREMENTS_MAX_BYTES == 384 * 1024 * 1024


def test_labels_are_written_before_orientation_is_revealed(
    tmp_path, pinned_review, monkeypatch
):
    args = kwargs(tmp_path, pinned_review)
    original = review.reconcile

    def inspect_order(sheet, selection):
        frozen_sheet = args["output"] / "completed-review.json"
        assert ref.obj(frozen_sheet) == sheet
        assert frozen_sheet.stat().st_mode & 0o777 == 0o600
        return original(sheet, selection)

    monkeypatch.setattr(review, "reconcile", inspect_order)
    review.complete_review(**args)


def test_no_agreement_denominator_is_reported_as_zero_not_perfect():
    result = review.agreement([], {"trials": []})
    assert result["exact_agreement"] == {"numerator": 0, "denominator": 0}


@pytest.mark.parametrize(
    "field,value",
    [
        ("reviewer", "../name"),
        ("outcome", "approved"),
        ("stage", "unknown"),
        ("workflow", "unknown"),
    ],
)
def test_review_rejects_invalid_identity_outcome_and_stage(
    tmp_path, pinned_review, field, value
):
    args = kwargs(tmp_path, pinned_review)
    if field in {"stage", "workflow"}:
        sheet = ref.obj(args["completed"])
        sheet[field] = value
        args["completed"].write_bytes(ref.canonical_payload(sheet))
    else:
        args[field] = value
    message = {
        "reviewer": "bounded pseudonymous identifier",
        "outcome": "review outcome",
        "stage": "unsupported review workflow or stage",
        "workflow": "unsupported review workflow or stage",
    }[field]
    with pytest.raises(ValueError, match=message):
        review.complete_review(**args)
    assert not args["output"].exists()


def test_review_requires_object_and_exact_sheet_fields(tmp_path, frozen):
    path = tmp_path / "measurements.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        review.measurements_object(path)
    _, files = frozen
    template = review.decode(files, "human_review/rubric_development/grounded_qa.json")
    for invalid in ([], {**filled(files), "extra": 1}):
        with pytest.raises(ValueError, match="fields differ"):
            review.validate_review(invalid, template)


def test_agreement_ignores_answers_outside_reviewed_subset():
    result = review.agreement(
        [],
        {
            "trials": [
                {"case_id": "unreviewed", "side": "subject", "status": "complete"}
            ]
        },
    )
    assert result["scheduled_trials"] == 0
    assert result["exact_agreement"] == {"numerator": 0, "denominator": 0}


def test_review_cli_freezes_result_and_reports_overwrite_error(
    tmp_path, frozen, monkeypatch, capsys
):
    args = kwargs(tmp_path, frozen)
    command = ["review"]
    for name, value in args.items():
        command.extend(["--" + name.replace("_", "-"), str(value)])
    monkeypatch.setattr("sys.argv", command)
    review.main()
    value = json.loads(capsys.readouterr().out)
    assert value["activation"] == "not_activated"
    assert (args["output"] / "review-record.json").is_file()
    with pytest.raises(SystemExit) as exc:
        review.main()
    assert exc.value.code == 2
    assert "Review validation failed" in capsys.readouterr().err


def test_legacy_final_review_reconciles_retained_selection(frozen):
    _, files = frozen
    assert ref.reference_format(files) == "invarlock/k2-judge-answer-reference-v1"
    selection = review.decode(files, "grounded_qa/selection.json")
    labels = review.reconcile(filled(files, "final_validation"), selection)
    assert {row["case_id"] for row in labels} == set(selection["human_review"])


def test_final_reconciliation_rejects_ambiguous_selection(frozen):
    _, files = frozen
    selection = review.decode(files, "grounded_qa/selection.json")
    selection["reference_review"] = selection["human_review"]
    with pytest.raises(ValueError):
        review.reconcile(filled(files, "final_validation"), selection)

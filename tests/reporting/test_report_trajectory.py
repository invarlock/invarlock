"""Only align authenticated exact-match packs that share complete observations."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from invarlock.evidence_pack_contract import canonical_json_bytes
from invarlock.evidence_reporting import _render_native_evidence
from invarlock.report_trajectory import compare_traces, native_trace

ROOT = Path(__file__).resolve().parents[2]
TRANSACTIONS = ROOT / "examples/evaluator-qualification/signed-transactions"
PUBLIC = ROOT / "public_evidence/evidence"
INSPECT = TRANSACTIONS / "qwen35-inspect-ai/evidence"
HARNESS = TRANSACTIONS / "qwen35-lm-evaluation-harness/evidence"
GGUF = PUBLIC / "qwen3.5-9b-bf16-to-q5-k-m-gguf/evidence"
DIFFERENT_SCHEDULE = PUBLIC / "qwen3.8-27b-bf16-to-q5-k-m-gguf/evidence"


@pytest.fixture(scope="module")
def view():
    return _render_native_evidence(INSPECT)[0]


@pytest.fixture(scope="module")
def first(view):
    return native_trace(INSPECT, view)


def _trace(root):
    return native_trace(root, _render_native_evidence(root)[0])


@pytest.fixture(scope="module")
def second():
    return _trace(GGUF)


def test_repeated_evaluator_pair_has_only_two_stages(first):
    comparison = compare_traces(first, _trace(HARNESS))
    assert comparison.kind == "repeated"
    assert comparison.runtime_changed and not comparison.revision_changed
    assert comparison.record_count == 400
    assert {key: len(ids) for key, ids in comparison.paths.items()} == {
        "00": 151,
        "01": 27,
        "10": 37,
        "11": 185,
    }


def test_linked_paths_partition_the_schedule_in_order(first, second):
    comparison = compare_traces(first, second)
    assert comparison.kind == "linked"
    assert comparison.runtime_changed and comparison.revision_changed
    assert comparison.record_count == 400
    assert {key: len(ids) for key, ids in comparison.paths.items()} == {
        "000": 145,
        "001": 6,
        "010": 6,
        "011": 21,
        "100": 26,
        "101": 11,
        "110": 4,
        "111": 181,
    }
    assert len({record for ids in comparison.paths.values() for record in ids}) == 400
    recovered = comparison.paths["101"]
    assert recovered[:2] == ("mmlu_pro_00375", "mmlu_pro_00614")
    assert recovered[-1] == "mmlu_pro_12149"


def test_identical_observations_preserve_empty_paths_and_exact_identity(second):
    unchanged = replace(second, baseline=second.subject)
    same = compare_traces(unchanged, unchanged)
    assert same.kind == "repeated"
    assert not same.runtime_changed and not same.revision_changed
    assert tuple(same.paths) == ("00", "01", "10", "11")
    assert same.paths["01"] == same.paths["10"] == ()


def test_repeated_pair_qualifies_revision_change_independently(first):
    side = first.subject
    revised = replace(side.artifact, immutable_revision="a" * 40)
    other = replace(first, subject=replace(side, artifact=revised))
    comparison = compare_traces(first, other)
    assert comparison.kind == "repeated"
    assert comparison.revision_changed and not comparison.runtime_changed


def test_revision_only_identity_requires_equal_revisions(first):
    side = first.subject

    def with_revision(revision):
        artifact = replace(
            side.artifact, checkpoint_tree_sha256=None, immutable_revision=revision
        )
        return replace(first, subject=replace(side, artifact=artifact))

    with pytest.raises(ValueError, match="observations"):
        compare_traces(with_revision("a" * 40), with_revision("b" * 40))


def test_same_inputs_with_different_schedule_cannot_join(first):
    other = _trace(DIFFERENT_SCHEDULE)
    assert first.records == other.records
    with pytest.raises(ValueError, match="schedule"):
        compare_traces(first, other)


def test_different_inputs_or_order_cannot_join(first, second):
    (record_id, _), *rest = second.records
    for records in (second.records[::-1], ((record_id, "a" * 64), *rest)):
        with pytest.raises(ValueError, match="inputs"):
            compare_traces(first, replace(second, records=records))


@pytest.mark.parametrize("field", ["observations", "matches"])
@pytest.mark.parametrize("join", ["intermediate", "baseline", "subject"])
def test_join_requires_every_observation_and_its_decision(first, second, join, field):
    other = second if join == "intermediate" else first
    role = "subject" if join == "subject" else "baseline"
    side = getattr(other, role)
    mismatch = replace(side, **{field: getattr(side, field)[::-1]})
    with pytest.raises(ValueError, match="observations"):
        compare_traces(first, replace(other, **{role: mismatch}))


@pytest.mark.parametrize(
    "field", ["checkpoint_tree_sha256", "tokenizer_metadata_sha256", "model_id"]
)
def test_distinct_checkpoint_or_tokenizer_cannot_join(first, second, field):
    side = second.baseline
    artifact = replace(
        side.artifact, **{field: "other" if field == "model_id" else "a" * 64}
    )
    with pytest.raises(ValueError, match="observations"):
        compare_traces(
            first, replace(second, baseline=replace(side, artifact=artifact))
        )


def test_reject_missing_or_nonbinary_results(view):
    (metric,) = view.metrics
    rows = metric.cases.population
    duplicate = replace(metric.cases, retained=(*rows[:-1], rows[0]))
    for bad in (
        replace(view, metrics=(replace(metric, cases=duplicate),)),
        replace(view, technical={**view.technical, "metric": "loss"}),
        replace(view, metrics=()),
        replace(view, metrics=(replace(metric, cases=None),)),
        replace(view, metrics=(replace(metric, match_changes=None),)),
        replace(view, technical={**view.technical, "record_count": 401}),
    ):
        with pytest.raises(ValueError, match="complete"):
            native_trace(INSPECT, bad)


@pytest.mark.parametrize(
    "member",
    [
        "providers/subject/runtime-scoring.observation.json",
        "records/paired-records.json",
        "inputs/baseline_runtime.json",
        "inputs/baseline.json",
        "inputs/dataset.json",
        "providers/subject/model-artifact.identity.json",
        "providers/subject/runtime-provider.receipt.json",
    ],
)
def test_trace_requires_intact_observation_and_ledger_bindings(view, tmp_path, member):
    root = shutil.copytree(INSPECT, tmp_path / "evidence")
    path = root / member
    data = json.loads(path.read_bytes())
    if member.endswith("observation.json"):
        data["records"][0]["output_text"] = "different answer"
    elif member.endswith("identity.json"):
        data["immutable_revision"] = ""
    elif member.endswith("receipt.json"):
        data["device"]["driver_version"] = {"untrusted": "different answer"}
    elif member == "inputs/baseline.json":
        data["role"] = "subject"
    elif member.startswith("records"):
        data["records"][0]["subject"]["observation_record_digest"] = (
            "sha256:" + "0" * 64
        )
    else:
        data["digest"] = "sha256:" + "0" * 64
    path.write_bytes(
        canonical_json_bytes(data, newline=not member.startswith("providers"))
    )
    with pytest.raises(ValueError, match="bindings") as failure:
        native_trace(root, view)
    assert "different answer" not in str(failure.value)


@pytest.mark.parametrize(
    "setting", ["cpu_threads", "prompt_batch_size", "prompt_microbatch_size"]
)
def test_runtime_controls_in_request_are_not_lost(tmp_path, setting):
    source = _render_native_evidence(GGUF)[0]
    path = tmp_path / "snapshot"
    shutil.copytree(GGUF, path)
    before = native_trace(path, source)
    request = path / "request.json"
    payload = json.loads(request.read_bytes())
    payload["comparison"]["subject"]["runtime"]["settings"][setting] //= 2
    request.write_bytes(canonical_json_bytes(payload))
    assert compare_traces(before, native_trace(path, source)).runtime_changed
    request.write_text("{}")
    with pytest.raises(ValueError, match="bindings"):
        native_trace(path, source)


@pytest.mark.parametrize(
    "key, value",
    [("metric", "normalized_nll_per_utf8_byte"), ("task", "question_answering")],
)
def test_cannot_align_an_unrelated_request(tmp_path, view, key, value):
    path = tmp_path / "snapshot"
    shutil.copytree(INSPECT, path)
    request = path / "request.json"
    payload = json.loads(request.read_bytes())
    assert payload["comparison"][key] != value
    payload["comparison"][key] = value
    request.write_bytes(canonical_json_bytes(payload))
    with pytest.raises(ValueError, match="bindings"):
        native_trace(path, view)

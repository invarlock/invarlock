"""Checkpoint admission, recovery and cached trials for compatible judges."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from invarlock.judge_measurements.contracts import canonical_payload
from invarlock.judge_measurements.openai_compatible import (
    OpenAICompatibleJudgeError,
    OpenAICompatibleJudgeOptions,
    _checkpoint_sources,
    _checkpoint_sources_pinned,
    _validate_cached,
    collect_openai_compatible,
)
from tests.judge_measurements._support_openai_compatible import (
    _collect,
    _inputs,
    _install_transport,
)


def test_checkpoint_parser_rejects_every_ambiguous_layout(tmp_path):
    options = OpenAICompatibleJudgeOptions(checkpoint_directory=None)
    assert _checkpoint_sources(options, b"identity", 1) == []

    mismatch = tmp_path / "mismatch"
    mismatch.mkdir(mode=0o700)
    assert _checkpoint_sources_pinned(mismatch, b"one", 1) == []
    with pytest.raises(OpenAICompatibleJudgeError, match="different collection"):
        _checkpoint_sources_pinned(mismatch, b"two", 1)

    unexpected = tmp_path / "unexpected"
    unexpected.mkdir(mode=0o700)
    (unexpected / "surprise").write_text("x")
    with pytest.raises(OpenAICompatibleJudgeError, match="unexpected entry"):
        _checkpoint_sources_pinned(unexpected, b"identity", 1)

    missing_admission = tmp_path / "missing-admission"
    missing_admission.mkdir(mode=0o700)
    _checkpoint_sources_pinned(missing_admission, b"identity", 1)
    (missing_admission / "result-000001.json").write_text("{}")
    with pytest.raises(OpenAICompatibleJudgeError, match="lacks admission"):
        _checkpoint_sources_pinned(missing_admission, b"identity", 1)

    bad_admission = tmp_path / "bad-admission"
    bad_admission.mkdir(mode=0o700)
    _checkpoint_sources_pinned(bad_admission, b"identity", 1)
    (bad_admission / "admission-000001.json").write_text("{}")
    (bad_admission / "result-000001.json").write_text("{}")
    with pytest.raises(OpenAICompatibleJudgeError, match="admission is invalid"):
        _checkpoint_sources_pinned(bad_admission, b"identity", 1)

    noncanonical = tmp_path / "noncanonical"
    noncanonical.mkdir(mode=0o700)
    _checkpoint_sources_pinned(noncanonical, b"identity", 1)
    (noncanonical / "admission-000001.json").write_bytes(
        canonical_payload(
            {
                "format": "invarlock/openai-compatible-judge-admission-v1",
                "batch": 1,
            }
        )
    )
    (noncanonical / "result-000001.json").write_text('{ "value": 1 }')
    with pytest.raises(OpenAICompatibleJudgeError, match="canonical object"):
        _checkpoint_sources_pinned(noncanonical, b"identity", 1)

    gap = tmp_path / "gap"
    gap.mkdir(mode=0o700)
    _checkpoint_sources_pinned(gap, b"identity", 2)
    (gap / "admission-000002.json").write_text("{}")
    with pytest.raises(OpenAICompatibleJudgeError, match="non-contiguous"):
        _checkpoint_sources_pinned(gap, b"identity", 2)


@pytest.mark.parametrize("status", [200, 503])
def test_checkpoint_admission_reserves_exact_retained_bytes(
    tmp_path, monkeypatch, status
):
    from invarlock.judge_measurements import openai_compatible as collector

    transport = {"status": status, "headers": {"server": 'é"\\'}}
    result, (plan, collection, baseline, subject), _ = _collect(
        tmp_path, monkeypatch, **transport
    )
    prefix = deepcopy(result)
    prefix["trials"] = prefix["trials"][:2]
    prefix["sources"] = prefix["sources"][:2]
    prefix["completeness"].update(
        recorded_trials=2, completed_trials=2 if status == 200 else 0
    )
    size = len(canonical_payload(prefix))
    calls = _install_transport(monkeypatch, **transport)
    options = OpenAICompatibleJudgeOptions(checkpoint_directory=tmp_path / "resume")
    capacity = collector.MEASUREMENTS_MAX_BYTES - collector._MEASUREMENTS_ENVELOPE_BYTES
    for available, admitted in ((0, 1), (size - 1, 2), (size, 3)):
        monkeypatch.setattr(
            collector, "_NEXT_SOURCE_RESERVATION_BYTES", capacity - available
        )
        with pytest.raises(OpenAICompatibleJudgeError, match="capacity was exhausted"):
            collect_openai_compatible(
                plan,
                configuration=collection,
                baseline_run=baseline,
                subject_run=subject,
                options=options,
            )
        assert len(calls) == admitted


def test_checkpoint_resume_uses_zero_network_calls(tmp_path, monkeypatch):
    measurements, artifacts, calls = _collect(tmp_path, monkeypatch)
    assert len(calls) == 4
    plan, collection, baseline, subject = artifacts
    from invarlock.judge_measurements import openai_compatible

    monkeypatch.setattr(
        openai_compatible,
        "_client",
        lambda *_args, **_kwargs: pytest.fail("resume contacted the service"),
    )
    resumed = collect_openai_compatible(
        plan,
        configuration=collection,
        baseline_run=baseline,
        subject_run=subject,
        options=OpenAICompatibleJudgeOptions(
            checkpoint_directory=tmp_path / "checkpoint"
        ),
    )
    assert resumed == measurements


def test_checkpoint_rejects_non_object_attempt_before_pending_request(
    tmp_path, monkeypatch
):
    _, (plan, collection, baseline, subject), calls = _collect(tmp_path, monkeypatch)
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "admission-000004.json").unlink()
    (checkpoint / "result-000004.json").unlink()
    first = checkpoint / "result-000001.json"
    source = json.loads(first.read_bytes())
    source["trials"][0]["attempts"][0] = None
    first.write_bytes(canonical_payload(source))

    calls.clear()
    with pytest.raises(OpenAICompatibleJudgeError, match="must contain one attempt"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
            options=OpenAICompatibleJudgeOptions(checkpoint_directory=checkpoint),
        )
    assert not calls


def _expected_trial_identity(trial):
    return {
        name: trial[name]
        for name in (
            "trial_id",
            "case_id",
            "side",
            "repetition",
            "answer_sha256",
            "plan_sha256",
        )
    }


@pytest.mark.parametrize(
    "fault", ["source_error", "configuration", "trials", "slot", "mapping"]
)
def test_cached_source_validation_rejects_each_substitution(
    tmp_path, monkeypatch, fault
):
    from invarlock.judge_measurements import openai_compatible

    measurements, artifacts, _ = _collect(tmp_path, monkeypatch)
    plan, collection, *_ = artifacts
    source = json.loads(measurements["sources"][0]["content"])
    trial = source["trials"][0]
    expected = _expected_trial_identity(trial)
    request = trial["attempts"][0]["request"]["text"].encode()
    pending = [(expected, request, source["http"]["request"])] * 4
    if fault == "source_error":
        monkeypatch.setattr(
            openai_compatible,
            "_openai_compatible_source_errors",
            lambda *_args: ["forged source"],
        )
    else:
        monkeypatch.setattr(
            openai_compatible,
            "_openai_compatible_source_errors",
            lambda *_args: [],
        )
        if fault == "configuration":
            source["collection"] = {**collection, "max_calls": 5}
        elif fault == "trials":
            source["trials"] = []
        elif fault == "slot":
            source["trials"][0]["case_id"] = "other"
        else:
            source["trials"][0]["attempts"][0]["source"]["scorer_id"] = "other"
    with pytest.raises(OpenAICompatibleJudgeError):
        _validate_cached(
            [source],
            pending=pending,
            plan=plan,
            configuration=collection,
            options=OpenAICompatibleJudgeOptions(
                scorer_id="judge", checkpoint_directory=tmp_path / "checkpoint"
            ),
        )


def test_cached_sources_reject_repeated_non_null_response_ids(tmp_path, monkeypatch):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, *_ = _inputs(tmp_path)
    monkeypatch.setattr(
        openai_compatible, "_openai_compatible_source_errors", lambda *_args: []
    )
    monkeypatch.setattr(
        openai_compatible, "_validate_measurement_trial_shape", lambda *_: None
    )
    monkeypatch.setattr(
        openai_compatible, "_check_attempts", lambda *_args, **_kwargs: None
    )
    pending = []
    sources = []
    for index in range(2):
        trial = {
            "trial_id": f"trial-{index}",
            "case_id": f"case-{index}",
            "side": "baseline",
            "repetition": 1,
            "answer_sha256": "0" * 64,
            "plan_sha256": "1" * 64,
            "attempts": [
                {
                    "request_id": "repeated-id",
                    "source": {
                        "source_id": f"openai-compatible-judge-{index + 1:06d}",
                        "scorer_id": "judge",
                        "model_event_id": f"trial-{index}",
                        "record_index": 0,
                        "attempt_index": 0,
                    },
                }
            ],
        }
        expected = _expected_trial_identity(trial)
        pending.append((expected, b"{}", {}))
        sources.append({"collection": collection, "trials": [trial]})
    with pytest.raises(
        OpenAICompatibleJudgeError, match="reused a non-null response ID"
    ):
        _validate_cached(
            sources,
            pending=pending,
            plan=plan,
            configuration=collection,
            options=OpenAICompatibleJudgeOptions(scorer_id="judge"),
        )


def test_ambiguous_admission_is_never_retried(tmp_path, monkeypatch):
    plan, collection, baseline, subject = _inputs(tmp_path)
    calls = _install_transport(monkeypatch, error=KeyboardInterrupt())
    options = OpenAICompatibleJudgeOptions(checkpoint_directory=tmp_path / "checkpoint")
    with pytest.raises(KeyboardInterrupt):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
            options=options,
        )
    assert len(calls) == 1
    with pytest.raises(OpenAICompatibleJudgeError, match="cannot be retried"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
            options=options,
        )
    assert len(calls) == 1


def test_checkpoint_rejects_symlink_and_public_directory(tmp_path, monkeypatch):
    plan, collection, baseline, subject = _inputs(tmp_path)
    _install_transport(monkeypatch)
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    linked = tmp_path / "linked"
    linked.symlink_to(target, target_is_directory=True)
    for checkpoint in (linked, tmp_path / "public"):
        if checkpoint.name == "public":
            checkpoint.mkdir(mode=0o755)
            checkpoint.chmod(0o755)
        with pytest.raises(OpenAICompatibleJudgeError, match="private|unsafe"):
            collect_openai_compatible(
                plan,
                configuration=collection,
                baseline_run=baseline,
                subject_run=subject,
                options=OpenAICompatibleJudgeOptions(checkpoint_directory=checkpoint),
            )

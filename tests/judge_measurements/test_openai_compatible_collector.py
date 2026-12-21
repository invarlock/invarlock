"""Admission, checkpoints and replay for compatible judge services."""

from __future__ import annotations

import asyncio
import hashlib
import json
from copy import deepcopy
from typing import Any

import pytest

from invarlock.judge_measurements._openai_compatible_replay import (
    _check_openai_compatible_sources,
    _openai_compatible_source_errors,
)
from invarlock.judge_measurements.contracts import (
    JudgeMeasurementContractError,
    canonical_payload,
    validate_measurements,
)
from invarlock.judge_measurements.openai_compatible import (
    OpenAICompatibleJudgeError,
    OpenAICompatibleJudgeOptions,
    _checkpoint_sources,
    _checkpoint_sources_pinned,
    _validate_cached,
    collect_openai_compatible,
    preflight_openai_compatible,
    validate_openai_compatible_collection,
)
from tests.judge_measurements._support_openai_compatible import (
    _collect,
    _inputs,
    _install_transport,
    _success_payload,
)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda plan: plan["judge"].update(requested_model="other"),
        lambda plan: plan["judge"]["config"].update(reasoning_effort="low"),
        lambda plan: plan["schedule"].update(
            max_attempts=2, retry_on=["transport_error"]
        ),
    ],
)
def test_endpoint_plan_constraints_reject_misbound_or_retrying_plans(
    tmp_path, mutation
):
    plan, collection, *_ = _inputs(tmp_path)
    mutation(plan)
    with pytest.raises((OpenAICompatibleJudgeError, JudgeMeasurementContractError)):
        validate_openai_compatible_collection(collection, plan)


@pytest.mark.parametrize("field", ["max_calls", "max_output_tokens"])
def test_endpoint_budgets_must_reserve_the_complete_plan(tmp_path, field):
    plan, collection, *_ = _inputs(tmp_path)
    collection[field] = 1
    with pytest.raises(OpenAICompatibleJudgeError, match="reserve every"):
        validate_openai_compatible_collection(collection, plan)


def test_endpoint_plan_rejects_source_count_before_rendering(tmp_path, monkeypatch):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, baseline, subject = _inputs(tmp_path)
    binding = plan["answer_bindings"][0]
    plan["answer_bindings"] = [
        {**binding, "case_id": f"case-{index:03d}"} for index in range(101)
    ]
    plan["sampling"]["case_units"] = [
        {"case_id": item["case_id"], "unit_id": item["case_id"]}
        for item in plan["answer_bindings"]
    ]
    plan["schedule"].update(repetitions=5, expected_trials=1010)
    collection.update(max_calls=1010, max_output_tokens=1010 * 128)
    with pytest.raises(OpenAICompatibleJudgeError, match="source-count limit"):
        validate_openai_compatible_collection(collection, plan)

    monkeypatch.setattr(
        openai_compatible,
        "render_judge_request",
        lambda *_args, **_kwargs: pytest.fail("oversized plan rendered a request"),
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="source-count limit"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )


def test_endpoint_input_budget_stops_at_first_exceeding_request(tmp_path, monkeypatch):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, baseline, subject = _inputs(tmp_path)
    collection["max_input_bytes"] = 1
    monkeypatch.setenv("INVARLOCK_ALLOW_JUDGE_NETWORK", "1")
    rendered = 0
    original = openai_compatible.render_judge_request

    def counted_render(*args, **kwargs):
        nonlocal rendered
        rendered += 1
        if rendered > 1:
            pytest.fail("collector rendered after exhausting the input-byte budget")
        return original(*args, **kwargs)

    monkeypatch.setattr(openai_compatible, "render_judge_request", counted_render)
    monkeypatch.setattr(
        openai_compatible,
        "_client",
        lambda *_args, **_kwargs: pytest.fail("input budget admitted a network call"),
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="input-byte reservation"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )
    assert rendered == 1


def test_preflight_rejects_missing_wrong_dependency_and_credential(
    tmp_path, monkeypatch
):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, *_ = _inputs(tmp_path)
    monkeypatch.setattr(
        openai_compatible.importlib.metadata,
        "version",
        lambda _name: (_ for _ in ()).throw(
            openai_compatible.importlib.metadata.PackageNotFoundError
        ),
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="httpx==0.28.1"):
        preflight_openai_compatible(collection, plan)
    monkeypatch.setattr(
        openai_compatible.importlib.metadata, "version", lambda _name: "0"
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="httpx==0.28.1"):
        preflight_openai_compatible(collection, plan)
    monkeypatch.setattr(
        openai_compatible.importlib.metadata, "version", lambda _name: "0.28.1"
    )
    collection["authentication"] = "bearer_env"
    monkeypatch.delenv("INVARLOCK_OPENAI_COMPATIBLE_API_KEY", raising=False)
    with pytest.raises(OpenAICompatibleJudgeError, match="must be set"):
        preflight_openai_compatible(collection, plan)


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


def _rehash_source(
    measurements: dict[str, Any], source: dict[str, Any], index: int = 0
) -> None:
    payload = canonical_payload(source)
    retained = measurements["sources"][index]
    retained.update(
        content=payload.decode("utf-8"),
        byte_size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def _response_blob(payload: bytes) -> dict[str, Any]:
    return {
        "media_type": "application/json",
        "encoding": "utf-8",
        "text": payload.decode(),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _assert_http_replay_error(source, plan, expected, **changes):
    changed = deepcopy(source)
    changed["http"].update(changes)
    errors = _openai_compatible_source_errors(changed, plan)
    assert any(expected in error for error in errors), (expected, errors)


def test_pure_replay_rejects_closed_endpoint_source_failure_shapes(
    tmp_path, monkeypatch
):
    success_root = tmp_path / "success"
    success_root.mkdir()
    measurements, artifacts, _ = _collect(success_root, monkeypatch)
    plan = artifacts[0]
    success = json.loads(measurements["sources"][0]["content"])

    malformed = deepcopy(success)
    malformed.pop("http")
    assert "unsupported shape" in _openai_compatible_source_errors(malformed, plan)[0]

    invalid_configuration = deepcopy(success)
    invalid_configuration["collection"].pop("service")
    assert (
        "configuration is invalid"
        in _openai_compatible_source_errors(invalid_configuration, plan)[0]
    )

    noncanonical = deepcopy(success)
    noncanonical["collection"]["base_url"] = noncanonical["collection"][
        "base_url"
    ].rstrip("/")
    assert any(
        "endpoint is not canonical" in error
        for error in _openai_compatible_source_errors(noncanonical, plan)
    )

    no_attempt = deepcopy(success)
    no_attempt["trials"][0]["attempts"] = []
    assert any(
        "must contain one attempt" in error
        for error in _openai_compatible_source_errors(no_attempt, plan)
    )

    invalid_request = deepcopy(success)
    invalid_request["trials"][0]["attempts"][0]["request"] = None
    assert any(
        "request material is invalid" in error
        for error in _openai_compatible_source_errors(invalid_request, plan)
    )

    malformed_request = deepcopy(success)
    malformed_request["trials"][0]["attempts"][0]["request"]["text"] = "{"
    assert (
        "request material is invalid"
        in _openai_compatible_source_errors(malformed_request, plan)[0]
    )

    non_object_request = deepcopy(success)
    non_object_request["trials"][0]["attempts"][0]["request"]["text"] = "[]"
    assert (
        "must be an object"
        in _openai_compatible_source_errors(non_object_request, plan)[0]
    )

    _assert_http_replay_error(
        success, plan, "wire request differs", request={"nonfinite": float("nan")}
    )
    _assert_http_replay_error(
        success, plan, "response headers are invalid", response_headers=[]
    )
    _assert_http_replay_error(
        success, plan, "HTTP status is invalid", response_status=None
    )
    _assert_http_replay_error(
        success,
        plan,
        "exceeds its byte limit",
        response_body=_response_blob(b"x" * (2 * 1024 * 1024 + 1)),
    )
    _assert_http_replay_error(
        success,
        plan,
        "contains credential material",
        response_body=_response_blob(b'{"authorization":"secret"}'),
    )
    _assert_http_replay_error(
        success, plan, "success response is incomplete", response_body=None
    )
    _assert_http_replay_error(
        success,
        plan,
        "success response is invalid",
        response_body=_response_blob(b"{}"),
    )
    over_budget = _success_payload(
        usage={"prompt_tokens": 20, "completion_tokens": 129}
    )
    _assert_http_replay_error(
        success,
        plan,
        "success response is invalid",
        response_body=_response_blob(over_budget),
    )

    failure_root = tmp_path / "failure"
    failure_root.mkdir()
    failed_measurements, _, _ = _collect(
        failure_root, monkeypatch, status=400, body=b'{"error":"safe"}'
    )
    failure = json.loads(failed_measurements["sources"][0]["content"])

    _assert_http_replay_error(
        failure, plan, "HTTP error outcome is invalid", response_status=200
    )
    _assert_http_replay_error(
        failure,
        plan,
        "unsafe failure retained a response body",
        outcome="response_too_large",
    )
    _assert_http_replay_error(
        failure,
        plan,
        "unsafe failure retained response headers",
        outcome="transport_error",
        response_status=None,
        response_body=None,
    )

    invalid_failure = deepcopy(failure)
    invalid_failure["service_identity"]["response_model"] = "invented"
    assert any(
        "failed outcome is invalid" in error
        for error in _openai_compatible_source_errors(invalid_failure, plan)
    )


def test_pure_replay_rejects_inconsistent_endpoint_shards_and_budgets(
    tmp_path, monkeypatch
):
    measurements, artifacts, _ = _collect(tmp_path, monkeypatch)
    plan = artifacts[0]
    sources = [
        json.loads(measurements["sources"][index]["content"]) for index in range(2)
    ]
    inconsistent = deepcopy(sources)
    inconsistent[1]["collection"]["max_calls"] += 1
    with pytest.raises(
        JudgeMeasurementContractError, match="inconsistent endpoint configuration"
    ):
        _check_openai_compatible_sources(inconsistent, plan)

    exhausted = deepcopy(sources[:1])
    exhausted[0]["collection"]["max_input_bytes"] = 1
    with pytest.raises(
        JudgeMeasurementContractError, match="aggregate resource reservations"
    ):
        _check_openai_compatible_sources(exhausted, plan)


@pytest.mark.parametrize(
    "tamper",
    [
        "bool_n",
        "usage",
        "finish",
        "endpoint",
        "body",
        "outcome_shape",
        "encoding_shape",
    ],
)
def test_replay_rejects_forged_sources_after_hash_recomputation(
    tmp_path, monkeypatch, tamper
):
    measurements, artifacts, _ = _collect(tmp_path, monkeypatch)
    plan, _, baseline, subject = artifacts
    forged = deepcopy(measurements)
    source = json.loads(forged["sources"][0]["content"])
    if tamper == "bool_n":
        source["http"]["request"]["n"] = True
    elif tamper == "usage":
        source["trials"][0]["attempts"][0]["usage"]["input_tokens"] += 1
        forged["trials"][0] = deepcopy(source["trials"][0])
    elif tamper == "finish":
        source["trials"][0]["attempts"][0]["finish_reason"] = "length"
        forged["trials"][0] = deepcopy(source["trials"][0])
    elif tamper == "endpoint":
        source["collection"]["base_url"] = "http://127.0.0.1:9000/v1/"
    elif tamper == "body":
        source["http"]["response_body"]["sha256"] = "0" * 64
    elif tamper == "outcome_shape":
        source["http"]["outcome"] = []
    else:
        source["http"]["response_body"]["encoding"] = []
    _rehash_source(forged, source)
    with pytest.raises(JudgeMeasurementContractError):
        validate_measurements(
            forged,
            plan,
            baseline_run=baseline,
            subject_run=subject,
        )


def test_replay_rejects_repeated_non_null_compatible_response_ids(
    tmp_path, monkeypatch
):
    measurements, artifacts, _ = _collect(tmp_path, monkeypatch)
    plan, _, baseline, subject = artifacts
    forged = deepcopy(measurements)
    first = json.loads(forged["sources"][0]["content"])
    second = json.loads(forged["sources"][1]["content"])
    repeated = first["service_identity"]["request_id"]
    response_body = second["http"]["response_body"]
    response = json.loads(response_body["text"])
    response["id"] = repeated
    raw = canonical_payload(response)
    response_body.update(text=raw.decode(), sha256=hashlib.sha256(raw).hexdigest())
    second["service_identity"]["request_id"] = repeated
    second["trials"][0]["attempts"][0]["request_id"] = repeated
    forged["trials"][1] = deepcopy(second["trials"][0])
    _rehash_source(forged, second, 1)
    with pytest.raises(
        JudgeMeasurementContractError, match="response IDs must be unique"
    ):
        validate_measurements(
            forged,
            plan,
            baseline_run=baseline,
            subject_run=subject,
        )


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


def test_small_collection_can_run_without_checkpoint(tmp_path, monkeypatch):
    plan, collection, baseline, subject = _inputs(tmp_path)
    calls = _install_transport(monkeypatch)
    measurements = collect_openai_compatible(
        plan,
        configuration=collection,
        baseline_run=baseline,
        subject_run=subject,
    )
    assert measurements["completeness"]["completed_trials"] == 4
    assert len(calls) == 4


def test_collection_rejects_network_input_and_client_before_admission(
    tmp_path, monkeypatch
):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, baseline, subject = _inputs(tmp_path)
    monkeypatch.delenv("INVARLOCK_ALLOW_JUDGE_NETWORK", raising=False)
    monkeypatch.setattr(openai_compatible, "network_policy_allows", lambda: False)
    with pytest.raises(OpenAICompatibleJudgeError, match="allowed network policy"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )

    monkeypatch.setenv("INVARLOCK_ALLOW_JUDGE_NETWORK", "1")
    too_small = dict(collection)
    too_small["max_input_bytes"] = 1
    with pytest.raises(OpenAICompatibleJudgeError, match="input-byte reservation"):
        collect_openai_compatible(
            plan,
            configuration=too_small,
            baseline_run=baseline,
            subject_run=subject,
        )

    monkeypatch.setattr(
        openai_compatible,
        "_client",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("private")),
    )
    checkpoint = tmp_path / "client-checkpoint"
    with pytest.raises(OpenAICompatibleJudgeError, match="could not be initialized"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
            options=OpenAICompatibleJudgeOptions(checkpoint_directory=checkpoint),
        )
    assert not list(checkpoint.glob("admission-*.json"))


def test_collection_capacity_and_credential_defenses_run_before_calls(
    tmp_path, monkeypatch
):
    from invarlock.judge_measurements import openai_compatible

    plan, collection, baseline, subject = _inputs(tmp_path)
    monkeypatch.setenv("INVARLOCK_ALLOW_JUDGE_NETWORK", "1")
    monkeypatch.setattr(
        openai_compatible,
        "_NEXT_SOURCE_RESERVATION_BYTES",
        openai_compatible.MEASUREMENTS_MAX_BYTES,
    )
    with pytest.raises(OpenAICompatibleJudgeError, match="durable checkpoint"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
        )
    with pytest.raises(OpenAICompatibleJudgeError, match="capacity was exhausted"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
            options=OpenAICompatibleJudgeOptions(
                checkpoint_directory=tmp_path / "capacity-checkpoint"
            ),
        )

    monkeypatch.setattr(openai_compatible, "preflight_openai_compatible", lambda *_: {})
    collection["authentication"] = "bearer_env"
    monkeypatch.delenv("INVARLOCK_OPENAI_COMPATIBLE_API_KEY", raising=False)
    monkeypatch.setattr(openai_compatible, "_NEXT_SOURCE_RESERVATION_BYTES", 1)
    with pytest.raises(OpenAICompatibleJudgeError, match="must be set"):
        collect_openai_compatible(
            plan,
            configuration=collection,
            baseline_run=baseline,
            subject_run=subject,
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


def test_active_event_loop_rejects_before_checkpoint(tmp_path):
    plan, collection, baseline, subject = _inputs(tmp_path)
    checkpoint = tmp_path / "checkpoint"

    async def invoke():
        with pytest.raises(OpenAICompatibleJudgeError, match="active event loop"):
            collect_openai_compatible(
                plan,
                configuration=collection,
                baseline_run=baseline,
                subject_run=subject,
                options=OpenAICompatibleJudgeOptions(checkpoint_directory=checkpoint),
            )

    asyncio.run(invoke())
    assert not checkpoint.exists()

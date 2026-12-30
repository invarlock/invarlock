"""Check recorded live reservations without executing a provider."""

import pytest

from invarlock.workflows.contracts import digest
from invarlock.workflows.schedule_facts import schedule_facts
from invarlock.workflows.sessions import Session

_WIDTH = 128
_OUTPUT = 2048
_LIMITS = {"bytes": 32768, "seconds": 60, "generated": _OUTPUT}


def _model(budget):
    return {
        "provider": "vllm_offline",
        "settings": {
            "scheduler": "continuous-v1",
            "token_evidence": "sha256-v1",
            "stop_ids": [0],
        },
        "batch_size": _WIDTH,
        "batch_tokens": budget,
        "context": 32768,
        "output": _OUTPUT,
    }


def _session(model, index, *, interactive=False):
    case = {"tools": {}, "initial": {}}
    limits = _LIMITS
    if interactive:
        case = {"tools": {"read": ["item"], "write": []}, "initial": {"item": "ready"}}
        limits = {**_LIMITS, "calls": 1, "turns": 2, "generated": 2 * _OUTPUT}
    return Session(
        f"flow/s{index}/v",
        case,
        [{"role": "user", "content": "x"}],
        limits,
        model,
        role="subject",
    )


def _reply(session, ordinal, inputs, cohort):
    rendered = digest([1] * inputs)
    return {
        "text": "ok",
        "input_tokens": inputs,
        "output_tokens": 2,
        "elapsed_ms": 1,
        "finish": "stop",
        "rendered": rendered,
        "request_id": session.request_id(rendered),
        "tokens": {
            "worker": digest("fixture"),
            "ordinal": ordinal,
            "width": _WIDTH,
            "cohort": cohort,
            "sha256": digest([7, 0]),
            "stop_id": 0,
        },
    }


@pytest.mark.parametrize("inputs", [1, 32])
def test_recorded_width_reserves_at_least_one_input_token_per_peer(inputs):
    # Every peer needs a positive prompt and its full output reserve.
    minimum = inputs + _OUTPUT + (_WIDTH - 1) * (_OUTPUT + 1)
    model = _model(minimum)
    cohort = digest(sorted(_session(model, i).scope for i in range(_WIDTH)))
    session = _session(model, 0)
    session.apply(_reply(session, 0, inputs, cohort))
    row = session.record()
    _session(model, 0).replay(row)
    for budget in (minimum - 1, _WIDTH * _OUTPUT):
        with pytest.raises(ValueError):
            _session(_model(budget), 0).replay(row)


def _run(budget, inputs):
    model = _model(budget)
    scenarios = [{"id": f"s{i}", "variants": [{"id": "v"}]} for i in range(len(inputs))]
    plan = {
        "subject": model,
        "limits": _LIMITS,
        "workflows": [{"id": "flow", "scenarios": scenarios}],
    }
    rows = {}
    for start in range(0, len(inputs), _WIDTH):
        peers = [_session(model, i) for i in range(start, start + _WIDTH)]
        cohort = digest(sorted(s.scope for s in peers))
        for i, session in enumerate(peers, start=start):
            # Each individual replay must succeed even in the adverse cohort.
            session.apply(_reply(session, i, inputs[i], cohort))
            row = session.record()
            _session(model, i).replay(row)
            rows[session.identifier] = {**row, "attempts": 1}
    return {"verified": True}, plan, {"subject": rows}


_INPUTS = [8, 24] * (_WIDTH // 2)
_REQUIRED = sum(_INPUTS) + _WIDTH * _OUTPUT


def test_reject_known_cohort_over_budget_by_one_token():
    invalid = _run(_REQUIRED - 1, _INPUTS)
    with pytest.raises(ValueError):
        schedule_facts(invalid, "subject")


def test_two_disjoint_full_cohorts_reuse_budget():
    # Two disjoint groups may each consume the exact same full reservation.
    valid = _run(_REQUIRED, _INPUTS + _INPUTS)
    facts = schedule_facts(valid, "subject")
    assert facts["peak"] == _WIDTH and not facts["incomplete"]
    assert facts["worker_sessions"] == [2 * _WIDTH]


def test_same_cohort_on_new_turn_releases_previous_reservations():
    model = _model(_WIDTH * (_OUTPUT + 32))
    peers = [_session(model, i, interactive=True) for i in range(_WIDTH)]
    cohort = digest(sorted(s.scope for s in peers))
    rows = {}
    for i, session in enumerate(peers):
        initial = _reply(session, i, 16, cohort)
        initial["text"] = '{"call":"get","key":"item"}'
        session.apply(initial)
        assert session.stop is None
        session.apply(_reply(session, _WIDTH + i, 32, cohort))
        row = session.record()
        _session(model, i, interactive=True).replay(row)
        rows[session.identifier] = {**row, "attempts": 1}

    plan = {
        "subject": model,
        "limits": peers[0].limits,
        "workflows": [
            {
                "id": "flow",
                "scenarios": [
                    {"id": f"s{i}", "variants": [{"id": "v"}]} for i in range(_WIDTH)
                ],
            }
        ],
    }
    run = {"verified": True}, plan, {"subject": rows}
    facts = schedule_facts(run, "subject")
    assert facts["peak"] == _WIDTH and not facts["incomplete"]
    assert facts["worker_sessions"] == [_WIDTH]

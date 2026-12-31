"""Callbacks cannot change validated work through caller-owned containers."""

import pytest

from invarlock.runtime_providers.vllm_offline import OfflineEngine
from invarlock.runtime_providers.vllm_steps import Prompt, Stepper
from invarlock.workflows.contracts import digest
from tests.runtime_providers.test_vllm_token_evidence import complete, model
from tests.workflows.test_continuous import Steps, request


@pytest.mark.parametrize("phase", ["abort", "add", "cancel"])
def test_stepper_snapshots_before_engine_callbacks(phase):
    engine = Steps()
    engine.emit = lambda: []
    config = model()
    config["settings"]["cache"] = True
    runner = Stepper(engine, config, None)
    old, peer, pending = [request(i, i) for i in range(3)]
    runner.tick([old], [])
    abort, add = engine.abort_request, engine.add_request
    cancel = [old["id"]]
    pending["tokens"] = Prompt.freeze(pending["tokens"])

    def abort_callback(keys):
        abort(keys)
        if phase == "abort":
            pending["scope"] = peer["scope"]
        elif phase == "cancel":
            cancel.clear()

    def add_callback(key, prompt, sampling):
        add(key, prompt, sampling)
        if phase == "add":
            pending["scope"] = peer["scope"]

    engine.abort_request = abort_callback
    engine.add_request = add_callback
    frame = runner.tick([peer, pending], cancel)
    assert frame["cancelled"] == [old["id"]]
    assert frame["active"] == list(engine.active) == [peer["id"], pending["id"]]
    assert engine.active[pending["id"]]["cache_salt"] == digest(
        [runner.nonce, digest(2)]
    )
    engine.emit = None
    tokens = runner.tick([], [])["done"][0]["reply"]["tokens"]
    assert tokens["cohort"] == digest(sorted([peer["scope"], digest(2)]))
    runner.close()
    assert not engine.active


def test_stepper_rejects_clashes_before_callbacks():
    engine = Steps()
    engine.emit = lambda: []
    runner = Stepper(engine, model(), None)
    old, other = request(1, 1), request(2, 2)
    runner.tick([old, other], [])
    duplicate = request(3, 2)
    duplicate["tokens"] = Prompt.freeze(duplicate["tokens"])
    with pytest.raises(ValueError, match="duplicate"):
        runner.tick([duplicate], [old["id"]])
    with pytest.raises(ValueError, match="cancellation"):
        runner.tick([], [old["id"], old["id"]])
    assert not engine.aborts and len(engine.adds) == 2
    runner.close()


@pytest.mark.parametrize("hook", ["add_request", "abort_request"])
def test_backend_cannot_start_a_second_transition(hook):
    engine = Steps()
    engine.emit = lambda: []
    runner = Stepper(engine, model(), None)
    original = getattr(engine, hook)
    seen = []

    def callback(*args):
        original(*args)
        with pytest.raises(ValueError, match="reentrant"):
            runner.tick([], [])
        with pytest.raises(ValueError, match="reentrant"):
            runner.close()
        seen.append(hook)

    setattr(engine, hook, callback)
    job = request(0, 1)
    assert runner.tick([job], [])["active"] == [job["id"]]
    runner.close()
    assert seen == [hook]
    assert not runner.live and not engine.active


def test_backend_cannot_redefine_valid_token_stops():
    engine = Steps()
    config = model()
    job = request(0, 1)
    runner = Stepper(engine, config, None)

    def respond():
        config["settings"]["stop_ids"].clear()
        return [complete(engine, job, [42, 7])]

    engine.emit = respond
    with pytest.raises(ValueError, match="inconsistent token stop"):
        runner.tick([job], [])
    runner.close()


def test_owner_stays_attached_during_nested_shutdown():
    owner = OfflineEngine.__new__(OfflineEngine)
    engine = Steps()
    runner = owner.stepper = Stepper(engine, model(), None)
    stopped = []
    owner._shutdown = lambda: stopped.append(True)

    def step():
        with pytest.raises(ValueError, match="reentrant"):
            owner.close()
        assert owner.stepper is runner and not stopped
        return []

    engine.emit = step
    job = request(1, 1)
    assert runner.tick([job], [])["active"] == [job["id"]]
    owner.close()
    owner.close()
    assert stopped == [True] and not engine.active


@pytest.mark.parametrize("inserted", [False, True])
def test_failed_admission_does_not_strand_a_peer(inserted):
    engine = Steps()
    engine.emit = lambda: []
    runner = Stepper(engine, model(), None)
    a, b = request(0, 0), request(1, 1)
    runner.tick([a], [])
    abort, add = engine.abort_request, engine.add_request

    def strict_abort(ids):
        if any(i not in engine.active for i in ids):
            raise ValueError("unknown ID")
        abort(ids)

    def fail(*args):
        if inserted:
            add(*args)
        raise OSError("interrupted admission")

    engine.abort_request = strict_abort
    engine.add_request = fail
    with pytest.raises(OSError, match="interrupted admission"):
        runner.tick([b], [])
    with pytest.raises(ValueError, match="requires drain"):
        runner.tick([], [])
    runner.close()
    assert not engine.active and not runner.live and runner._prompt_tokens == 0


@pytest.mark.parametrize("invalid_first", [False, True])
def test_rejected_frame_drains_peers_even_when_completed_ids_are_gone(invalid_first):
    engine = Steps()
    runner = Stepper(engine, model(), None)
    a, b = request(0, 0), request(1, 1)
    abort = engine.abort_request

    def strict_abort(keys):
        if not set(keys) <= engine.active.keys():
            raise ValueError("unknown ID")
        abort(keys)

    engine.abort_request = strict_abort
    invalid = a if invalid_first else b
    engine.emit = lambda: [complete(engine, invalid, [42, 7])]
    with pytest.raises(ValueError, match="inconsistent token stop"):
        runner.tick([a, b], [])
    with pytest.raises(ValueError, match="requires drain"):
        runner.tick([], [])
    runner.close()
    assert not engine.active and not runner.live and runner._prompt_tokens == 0


@pytest.mark.parametrize(
    ("key", "limit", "error"),
    [("batch_tokens", 1, "active token budget"), ("batch_size", 1, "too many live")],
)
def test_live_limits_can_tighten_without_relaxing_initial_ceiling(key, limit, error):
    config = model()
    engine = Steps()
    engine.emit = lambda: []
    runner = Stepper(engine, config, None)
    runner.tick([request(0, 0), request(1, 1)], [])
    config[key] = limit
    with pytest.raises(ValueError, match=error):
        runner.tick([], [])
    config[key] = 1_024
    assert len(runner.tick([], [])["active"]) == 2
    with pytest.raises(ValueError, match="too many live"):
        runner.tick([request(2, 2), request(3, 3)], [])
    runner.close()


def test_backend_must_confirm_idle_even_after_an_interrupted_tick():
    engine = Steps()
    engine.fail_at = 1
    runner = Stepper(engine, model(), None)
    with pytest.raises(OSError, match="lost engine"):
        runner.tick([request(1, 1)], [])
    abort = engine.abort_request

    def refuse(keys):
        raise KeyError("refused")

    engine.abort_request = refuse
    with pytest.raises(ValueError, match="drain incomplete"):
        runner.close()
    assert runner.live and engine.active
    engine.abort_request = abort
    runner.close()
    assert not runner.live and not engine.active


def test_unexpected_abort_error_is_preserved_on_ordinary_shutdown():
    engine = Steps()
    engine.emit = lambda: []
    runner = Stepper(engine, model(), None)
    runner.tick([request(1, 1)], [])
    abort = engine.abort_request

    def refuse(keys):
        raise ValueError("backend refused shutdown")

    engine.abort_request = refuse
    with pytest.raises(ValueError, match="backend refused shutdown"):
        runner.close()
    assert runner.live and engine.active
    engine.abort_request = abort
    runner.close()
    assert not runner.live and not engine.active


def test_reject_mutable_prompt_constructor_and_incomplete_echo():
    with pytest.raises(ValueError, match="expected frozen prompt tokens"):
        Prompt([1, 2])
    prompt = Prompt.freeze([1, 2])
    assert not prompt.matches(None)
    assert not prompt.matches([1])
    assert prompt.matches((1, 2))

"""Check sampled tool continuations without using private case data."""

import json
from collections import Counter

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import expectations, preflight
from invarlock.workflows.contracts import encode, read
from tests.workflows.test_continuous import (
    install,
    invoke,
    setup_plan,
    use_simulated_engine,
)


def test_probe_rejects_an_opening_only_template(tmp_path, monkeypatch):
    path, trust, _ = setup_plan(tmp_path)

    def opening_only(messages):
        if any(m["role"] == "assistant" for m in messages):
            raise ValueError("incompatible fixture")
        return [1]

    machines = install(monkeypatch, render=opening_only)
    assert preflight(path, trust)["later_turns"] == "counted at admission"
    args = ["evaluate", path, "--workflow-trust", trust, "--probe-tool-turn"]
    failure = invoke(*args, "--preflight", code=2)
    assert "tool follow-up" in failure["error"] and not failure["verified"]
    assert "requires" in invoke(*args, code=2)["error"]
    assert not machines and not (tmp_path / "journal").exists()


@pytest.mark.parametrize("both", [False, True])
def test_probe_counts_without_changing_the_forecast(tmp_path, monkeypatch, both):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    if both:
        use_simulated_engine(plan["baseline"])
        path.write_bytes(encode(plan))
        trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    probes = []

    def count(messages):
        if messages[-2]["role"] == "assistant":
            probes.append(messages)
            return list(encode(messages))
        return [1]

    machines = install(monkeypatch, render=count)
    before = preflight(path, trust)
    assert not probes
    after = preflight(path, trust, parallel=True, probe_tool_turn=True)
    assert len(probes) == 6 * (1 + int(both))
    variants = Counter()
    for messages in probes:
        assert messages[0]["content"] == plan["template"]
        assert messages[:-2] == probes[0][:-2]
        call = json.loads(messages[-2]["content"])
        observation = json.loads(messages[-1]["content"])
        assert call["call"] == "get" and observation["ok"] is True
        variants[call["key"], observation["observation"]] += 1
    assert variants == {
        pair: 2 * (1 + int(both))
        for pair in [("color", "red"), ("shade", "red"), ("color", "tan")]
    }
    assert "sampled" in after["later_turns"].lower()
    assert "subject" in after["later_turns"]
    assert ("baseline" in after["later_turns"]) == both
    assert {**after, "later_turns": before["later_turns"]} == before
    assert (
        invoke(
            "evaluate",
            path,
            "--workflow-trust",
            trust,
            "--preflight",
            "--probe-tool-turn",
        )
        == after
    )
    assert not machines


def test_probe_requires_native_tools_and_room(tmp_path, monkeypatch):
    path, trust, _ = generate(tmp_path / "scripted", selection=["actions"])
    with pytest.raises(ValueError, match="native"):
        preflight(path, trust, probe_tool_turn=True)
    path, trust, _ = setup_plan(tmp_path / "fixed", "analysis")
    with pytest.raises(ValueError, match="tool"):
        preflight(path, trust, probe_tool_turn=True)
    path, trust, _ = setup_plan(tmp_path / "native")
    with pytest.raises(ValueError, match="boolean"):
        preflight(path, trust, probe_tool_turn=1)
    install(
        monkeypatch,
        render=lambda m: [1] * (32768 if m[-2]["role"] == "assistant" else 1),
    )
    with pytest.raises(ValueError, match="tool follow-up exceeds context"):
        preflight(path, trust, probe_tool_turn=True)


def test_probe_disabled_at_zero_calls(tmp_path):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    plan["limits"]["calls"] = 0
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    with pytest.raises(ValueError, match="enabled tool workload"):
        preflight(path, trust, probe_tool_turn=True)


@pytest.mark.parametrize(
    "mode",
    ["constant", "system", "last", "assistant", "observation", "unstable", "late"],
)
def test_tool_probe_requires_independent_stable_changes(tmp_path, monkeypatch, mode):
    path, trust, _ = setup_plan(tmp_path)
    seen = 0

    def render(messages):
        nonlocal seen
        if messages[-2]["role"] != "assistant":
            return [1]
        seen += 1
        if mode == "constant":
            return [1]
        if mode == "system":
            return list(encode(messages[0]))
        if mode == "last":
            return list(encode(messages[-1]))
        if mode == "assistant":
            return list(encode([m for m in messages if m["role"] != "assistant"]))
        if mode == "observation":
            return list(encode(messages[:-1]))
        if mode == "unstable" or seen == 6:
            return [seen]
        return list(encode(messages))

    machines = install(monkeypatch, render=render)
    args = ["evaluate", path, "--workflow-trust", trust, "--preflight"]
    assert invoke(*args)["later_turns"] == "counted at admission"
    assert seen == 0
    failure = invoke(*args, "--probe-tool-turn", code=2)
    assert "subject" in failure["error"]
    assert ("unstable" if mode in {"unstable", "late"} else "distinguish") in failure[
        "error"
    ]
    assert not machines and not (tmp_path / "journal").exists()


def test_probe_checks_remaining_generation_reserve_before_count(tmp_path, monkeypatch):
    path, trust, _ = setup_plan(tmp_path)
    plan = read(path)
    pin = read(trust)["signer"]
    plan["limits"]["generated"] = plan["subject"]["output"]
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, pin)))
    counted = []

    def render(messages):
        counted.append(messages)
        return list(encode(messages)) if messages[-2]["role"] == "assistant" else [1]

    install(monkeypatch, render=render)
    with pytest.raises(ValueError, match="generation budget"):
        preflight(path, trust, probe_tool_turn=True)
    assert not counted
    # One positive call token plus the next full output reserve is necessary.
    plan["limits"]["generated"] += 1
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, pin)))
    assert "subject" in preflight(path, trust, probe_tool_turn=True)["later_turns"]

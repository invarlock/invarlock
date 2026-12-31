"""An explicit synthetic output limit preserves the partial turn without a final answer."""

import json

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock.cli.app import app
from invarlock.engine import workflows
from invarlock.workflows.contracts import digest, encode, read
from invarlock.workflows.providers import Scripted, run_batch
from tests.workflows.test_history_replay_cost import reply, start
from tests.workflows.test_session_boundaries import approve


@pytest.mark.parametrize(
    "item",
    [
        {"finish": "stop", "text": "one two"},
        {"finish": "length", "text": "one two", "output_tokens": 2},
        {"finish": "length", "text": "one two", "extra": None},
        {"finish": "length"},
        {"text": "one two"},
        {"finish": False, "text": "one two"},
        {"finish": "length", "text": None},
        {"finish": "length", "text": ["one", "two"]},
        {"finish": "length", "text": " \n\t"},
        {"finish": "length", "text": "one"},
        {"finish": "length", "text": "one two three"},
        False,
        1,
        ["one", "two"],
    ],
)
def test_reject_invalid_reply_before_first_turn(tmp_path, item):
    # Even a malformed later turn must be rejected before generation starts.
    script = {"case": ["one", item]}
    path = tmp_path / "subject.json"
    path.write_bytes(encode(script))
    for preflight in (True, False):
        with pytest.raises(ValueError):
            Scripted(
                {"artifact": digest(script), "output": 2}, path, preflight=preflight
            )


@pytest.mark.parametrize(
    "turns,limit",
    [
        ({"finish": "length", "text": "one"}, 1),
        ([{"finish": "length", "text": ""}], 0),
    ],
)
def test_length_stop_requires_a_list_and_positive_reserve(tmp_path, turns, limit):
    script = {"case": turns}
    path = tmp_path / "subject.json"
    path.write_bytes(encode(script))
    with pytest.raises(ValueError):
        Scripted({"artifact": digest(script), "output": limit}, path)


@pytest.mark.parametrize("role", ["baseline", "subject", "judge"])
def test_preflight_checks_script_even_when_it_only_counts_inputs(tmp_path, role):
    path, trust, _ = generate(tmp_path, selection=["writing"], variants=1)
    plan = read(path)
    file = tmp_path / f"{role}.json"
    script = read(file)
    next(iter(script.values()))[0] = {"finish": "length", "text": "short"}
    file.write_bytes(encode(script))
    with pytest.raises(ValueError, match="artifact"):
        workflows.preflight(path, trust)
    plan[role]["artifact"] = digest(script)
    approve(path, trust, plan)
    with pytest.raises(ValueError, match="length"):
        workflows.preflight(path, trust)


@pytest.mark.parametrize("item", ["one two", "", None])
def test_plain_replies_keep_their_wire_bytes(tmp_path, item):
    session = start("synthetic", continuous=False)
    script = {"case": [item]}
    session.model.update(output=2, artifact=digest(script))
    file = tmp_path / "subject.json"
    file.write_bytes(encode(script))
    expected = reply(session, item or "")
    if item is None:
        expected["finish"] = "infrastructure"
    engine = Scripted(session.model, file)
    assert encode(engine.call([session], "generate")) == encode([expected])


def test_length_stop_does_not_execute_a_partial_tool_turn(tmp_path):
    session = start("synthetic", continuous=False)
    call = '{"call":"get","key":"label"}'
    script = {"case": [call, {"finish": "length", "text": call}]}
    session.model.update(output=1, batch_tokens=256, artifact=digest(script))
    file = tmp_path / "baseline.json"
    file.write_bytes(encode(script))
    run_batch(Scripted(session.model, file), [session])
    normal, partial = session.events
    assert normal["effect"]["ok"] and "effect" not in partial
    assert partial["reply"]["text"] == call
    assert session.stop == "length" and session.answer is None


@pytest.mark.parametrize("compact", [False, True])
def test_cli_records_and_replays_explicit_length_stop(tmp_path, compact):
    path, trust, key = generate(
        tmp_path, selection=["intake", "writing"], variants=1, compact=compact
    )
    plan = read(path)
    file = tmp_path / "subject.json"
    # The whitespace count reaches the reserve. The provider supplies all other metadata.
    text = "one\ttwo\nthree\u2003four"
    script = {slot: [{"finish": "length", "text": text}] for slot in read(file)}
    file.write_bytes(encode(script))
    plan["subject"].update(output=4, artifact=digest(script))
    approve(path, trust, plan)

    def invoke(*args, code=0):
        result = CliRunner().invoke(app, [*map(str, args), "--json"])
        assert result.exit_code == code, result.output
        return json.loads(result.stdout)

    evaluate = ("evaluate", path, "--workflow-trust", trust)
    assert invoke(*evaluate, "--preflight")["sessions"] == 4
    original = invoke(*evaluate, "--signing-key", key, "--fail-on-policy", code=7)
    assert original["policy_result"] == "regression"
    file.unlink()
    pack = tmp_path / "evidence"
    verified = invoke("verify", pack, "--trust-profile", trust)
    assert verified["verified"] and verified["synthetic"]
    assert (
        verified["owner_decision"] is None and verified["policy_result"] == "regression"
    )
    html = tmp_path / "review.html"
    assert invoke("report", pack, "--trust-profile", trust, "--html", html) == verified
    assert html.stat().st_size > 0
    profile, _, records = workflows.verify_records(pack, trust)
    assert profile == verified
    for workflow in profile["workflows"]:
        pair = workflow["variants"][0]
        side = pair["subject"]
        assert side["stop"] == side["status"] == "length"
        assert side["mechanical"] == 0
        assert side["score"] == (None if workflow["rating"] else 0)
        assert side["trial_attempts"] == 0
        assert workflow["critical_failures"] == [pair["id"]]
        counts = workflow["counts"]["subject"]
        assert counts["completed"] == counts["infrastructure_failures"] == 0
        row = records["subject"][pair["id"]]
        assert row["answer"] is None
        turn = row["events"][0]["reply"]
        assert turn["text"] == text and turn["finish"] == "length"
        assert turn["output_tokens"] == 4

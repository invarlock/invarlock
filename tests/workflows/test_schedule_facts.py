"""Independent scheduling checks on the shape returned by verify_records."""

from copy import deepcopy

import pytest

from invarlock.workflows.contracts import digest
from invarlock.workflows.schedule_facts import schedule_facts


def case(letter):
    return f"flow/scenario/{letter}"


def scope(letter):
    return digest(["subject", case(letter)])


def example(groups):
    # (worker, peers present at admission, newly admitted sessions).
    ids = sorted({i for _, _, arrivals in groups for i in arrivals})
    model = {
        "provider": "vllm_offline",
        "settings": {"scheduler": "continuous-v1", "token_evidence": "sha256-v1"},
        "batch_size": 3,
        "batch_tokens": 128,
        "output": 8,
    }
    scenario = {"id": "scenario", "variants": [{"id": i} for i in ids]}
    plan = {
        "subject": model,
        "limits": {"bytes": 8192},
        "workflows": [{"id": "flow", "scenarios": [scenario]}],
    }
    rows = {}
    ordinal = {}
    for worker, members, arrivals in groups:
        for i in arrivals:
            row = rows.setdefault(
                case(i), {"id": case(i), "events": [], "attempts": 1, "stop": "answer"}
            )
            t = len(row["events"])
            tokens = {
                "sha256": digest([17, 23]),
                "stop_id": 23,
                "worker": digest(worker),
                "ordinal": ordinal.get(worker, 0),
                "width": len(members),
                "cohort": digest(sorted(map(scope, members))),
            }
            ordinal[worker] = tokens["ordinal"] + 1
            rendered = digest(["prompt", i, t])
            history = digest([i, t])
            reply = {
                "finish": "stop",
                "input_tokens": 2,
                "tokens": tokens,
                "rendered": rendered,
                "request_id": digest([scope(i), t, history, rendered]),
            }
            row["events"].append({"turn": t, "history": history, "reply": reply})
    return {"verified": True}, plan, {"subject": rows}


def reply(run, letter, turn=0):
    return run[2]["subject"][case(letter)]["events"][turn]["reply"]


def test_reject_cross_session_substitution():
    run = example([("w", "ab", "ab")])
    reply(run, "b")["tokens"]["ordinal"] = 0
    with pytest.raises(ValueError, match="ordinal"):
        schedule_facts(run, "subject")


def test_actual_admission_order_and_repeated_scope_after_restart():
    # Canonical case position orders workers even if the records arrived out of order.
    run = example(
        [
            ("two", "de", "ed"),
            ("one", "ab", "ba"),
            ("one", "bc", "c"),
            ("one", "c", "c"),
        ]
    )
    assert schedule_facts(run, "subject") == {
        "peak": 2,
        "workers": 2,
        "worker_sessions": [3, 2],
        "order": digest([case(k) for k in "baced"]),
        "incomplete": False,
        "worker_ids": [digest("one"), digest("two")],
    }


def test_repeated_cohort_and_concurrent_refills_are_not_completion_order():
    run = example(
        [
            ("one", "ab", "ab"),
            ("one", "ab", "a"),
            ("one", "abc", "c"),
            ("one", "abc", "ba"),
        ]
    )
    assert schedule_facts(run, "subject")["order"] == digest([case(k) for k in "abc"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ordinal", 4),
        ("width", 3),
        ("width", 4),
        ("cohort", digest("unexpected")),
        ("worker", digest("other")),
    ],
)
def test_bad_complete_worker_facts(field, value):
    run = example([("one", "ab", "ab"), ("one", "c", "c")])
    reply(run, "b")["tokens"][field] = value
    with pytest.raises(ValueError):
        schedule_facts(run, "subject")


def test_impossible_cohort_membership():
    # Three sessions exist, but c was never admitted alongside a or b.
    for groups in [
        [("w", "ac", "ab"), ("w", "c", "c")],
        [("w", "a", "a"), ("w", "bc", "b"), ("w", "c", "c")],
        [("w", "a", "a"), ("w", "abc", "b"), ("w", "c", "c")],
        [("w", "ab", "ab"), ("w", "ab", "c")],
        # A continuation of a cannot precede b's admission in the first group.
        [("w", "ab", "aab")],
        # The intermediate refill leaves the survivor unknown. The final
        # group still claims the full worker, so its members are determined.
        [("w", "ab", "ab"), ("w", "bc", "c"), ("w", "adc", "a")],
    ]:
        with pytest.raises(ValueError, match="cohort"):
            schedule_facts(example(groups), "subject")


def test_too_wide_for_worker_and_cross_worker_reuse():
    run = example(
        [
            ("one", "ab", "ab"),
            ("one", "ac", "c"),
            ("two", "de", "de"),
            ("two", "ac", "f"),
        ]
    )
    with pytest.raises(ValueError, match="cohort"):
        schedule_facts(run, "subject")


def test_effective_limit_and_generated_deadline():
    run = example([("one", "ab", "ab")])
    run[2]["subject"][case("a")]["stop"] = "timeout"
    assert schedule_facts(run, "subject")["incomplete"]
    run[1]["limits"]["bytes"] = 2**21
    with pytest.raises(ValueError, match="width"):
        schedule_facts(run, "subject")


def test_cancellation_can_leave_a_gap_but_not_duplicate_an_ordinal():
    run = example([("w", "abc", "abc"), ("w", "d", "d")])
    row = run[2]["subject"][case("b")]
    row["stop"] = "cancelled"
    event = reply(run, "b")
    del event["tokens"]
    event["finish"] = "cancelled"
    facts = schedule_facts(run, "subject")
    assert facts["incomplete"] and facts["worker_sessions"] == [3]
    assert facts["peak"] == 3
    reply(run, "c")["tokens"]["ordinal"] = 0
    with pytest.raises(ValueError, match="ordinal"):
        schedule_facts(run, "subject")


def test_reserve_surviving_peer_and_replace_earlier_turn():
    run = example([("w", "ab", "ab"), ("w", "bc", "c"), ("w", "bc", "b")])
    reply(run, "b")["input_tokens"] = 105
    reply(run, "b", 1)["input_tokens"] = 103
    reply(run, "c")["input_tokens"] = 9
    assert schedule_facts(run, "subject")["peak"] == 2
    reply(run, "c")["input_tokens"] = 10
    with pytest.raises(ValueError, match="budget"):
        schedule_facts(run, "subject")


def test_initial_reservation_with_repeated_same_cohort():
    run = example([("w", "ab", "ab"), ("w", "ab", "ba")])
    reply(run, "a")["input_tokens"] = 50
    reply(run, "b")["input_tokens"] = 63
    with pytest.raises(ValueError, match="budget"):
        schedule_facts(run, "subject")


def test_partial_and_unknown():
    run = example([("w", "a", "a")])
    r = reply(run, "a")
    r["tokens"]["stop_id"] = None
    assert schedule_facts(run, "subject")["incomplete"]
    r["finish"] = "length"
    row = run[2]["subject"][case("a")]
    row["stop"] = "length"
    assert not schedule_facts(run, "subject")["incomplete"]
    row["attempts"] = 2
    assert schedule_facts(run, "subject")["incomplete"]
    row["attempts"] = 1
    row["events"] = []
    assert schedule_facts(run, "subject")["incomplete"]
    del run[2]["subject"][case("a")]
    assert schedule_facts(run, "subject")["workers"] == 0
    assert schedule_facts(run, "subject")["incomplete"]


def test_unsupported_and_forged_inputs():
    run = example([("w", "a", "a"), ("w", "a", "a")])
    for obj, key, val in [
        (run[0], "verified", False),
        (run[1]["subject"], "provider", "synthetic"),
        (run[1]["subject"]["settings"], "token_evidence", "other"),
        (run[1]["subject"]["settings"], "scheduler", "other"),
        (reply(run, "a"), "request_id", digest("swapped")),
        (reply(run, "a", 1)["tokens"], "worker", digest("other")),
        (reply(run, "a", 1)["tokens"], "ordinal", 0),
    ]:
        old = deepcopy(obj[key])
        obj[key] = val
        with pytest.raises(ValueError):
            schedule_facts(run, "subject")
        obj[key] = old
    with pytest.raises(ValueError):
        schedule_facts(run, "judge")

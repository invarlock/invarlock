"""Comparison consumes the replayed records, never a provider or a judge."""

from copy import deepcopy

import pytest

from invarlock.workflows.contracts import Doc, digest, encode
from invarlock.workflows.schedule_comparison import compare_role


def _event(turn: int) -> Doc:
    return {
        "turn": turn,
        "history": digest(["prompt", turn]),
        "reply": {
            "text": "private answer",
            "input_tokens": 8,
            "output_tokens": 2,
            "elapsed_ms": 2,
            "finish": "stop",
            "rendered": digest([7] * 8),
            "tokens": {
                "sha256": digest([42, 0]),
                "stop_id": 0,
                "worker": digest("first"),
                "ordinal": turn,
                "width": 1,
                "cohort": digest(["scope"]),
            },
        },
    }


def _panel() -> tuple[Doc, Doc, Doc]:
    variants = []
    records: Doc = {"subject": {}, "baseline": {}}
    for name in ("a", "b"):
        key = f"w/s/{name}"
        entry: Doc = {"id": key}
        for role in records:
            entry[role] = {"mechanical": 1, "score": 1.0, "status": "answer"}
            records[role][key] = {
                "id": key,
                "events": [_event(0)],
                "answer": "private answer",
                "state": {"flag": True},
                "stop": "answer",
                "writes": [],
                "invalid": False,
            }
        variants.append(entry)
    scenario = {"id": "s", "variants": [{"id": "a"}, {"id": "b"}]}
    plan = {"workflows": [{"id": "w", "scenarios": [scenario]}]}
    return {"verified": True, "workflows": [{"variants": variants}]}, plan, records


def test_reordering_and_peers_are_separate_from_output() -> None:
    a, b = _panel(), _panel()
    b[0]["workflows"][0]["variants"].reverse()
    b[1]["workflows"][0]["scenarios"][0]["variants"].reverse()
    reply = b[2]["subject"]["w/s/a"]["events"][0]["reply"]
    reply.update(elapsed_ms=277, request_id="new")
    reply["tokens"].update(
        worker=digest("second"), ordinal=88, width=2, cohort=digest(["scope", "peer"])
    )
    result = compare_role(a, b, "subject")
    assert result["changed_cohorts"] == result["changed_widths"] == 1
    assert result["sessions"] == result["comparable_turns"] == 2
    assert not result["changed"] and not result["incomplete"]
    assert result["differences"] == []


def test_hidden_tokens_even_with_unchanged_text_and_grades() -> None:
    a, b = _panel(), _panel()
    reply = b[2]["subject"]["w/s/b"]["events"][0]["reply"]
    reply["tokens"].update(sha256=digest([42, 5]), stop_id=5)
    result = compare_role(a, b, "subject")
    assert result["changed_tokens"] == result["changed_stop_ids"] == 1
    assert result["changed"] and not result["incomplete"]
    assert result["changed_text"] == result["changed_scores"] == 0
    assert result["differences"][0]["first_divergence"] == 0
    assert not compare_role(a, b, "baseline")["changed"]


def test_history_first_divergence_and_unmatched_suffix() -> None:
    a, b = _panel(), _panel()
    left = a[2]["baseline"]["w/s/b"]
    right = b[2]["baseline"]["w/s/b"]
    left["events"].extend([_event(1), _event(2), _event(3)])
    right["events"].extend([_event(1), _event(2)])
    right["events"][1].update(effect={"observation": "private result"})
    right["events"][2].update(history=digest("new"))
    right["events"][2]["reply"].update(
        rendered=digest([8]), input_tokens=1, text="private text", output_tokens=3
    )
    right.update(state={"flag": 1}, answer="private changed")
    result = compare_role(a, b, "baseline")
    assert result["changed"] and result["incomplete"]
    assert result["matched_turns"] == 4
    assert result["comparable_turns"] == 3
    assert result["changed_inputs"] == result["reference_only_turns"] == 1
    assert result["changed_text"] == result["changed_output_lengths"] == 1
    assert result["changed_effects"] == result["changed_states"] == 1
    assert result["changed_answers"] == result["changed_sessions"] == 1
    assert result["differences"][0]["first_divergence"] == 1
    assert b"private" not in encode(result)
    assert compare_role(b, a, "baseline")["candidate_only_turns"] == 1


@pytest.mark.parametrize("field", ["tokens", "stop_ids", "inputs", "scores"])
def test_unknown_on_both_sides_is_incomplete(field: str) -> None:
    a = _panel()
    reply = a[2]["subject"]["w/s/a"]["events"][0]["reply"]
    if field == "tokens":
        reply.pop("tokens")
    elif field == "stop_ids":
        reply["tokens"]["stop_id"] = None
    elif field == "inputs":
        reply.pop("rendered")
    else:
        a[0]["workflows"][0]["variants"][0]["subject"]["score"] = None
    result = compare_role(a, deepcopy(a), "subject")
    assert result["incomplete"] and result["incomplete_sessions"] == 1
    assert result[f"missing_{field}"] == 1
    assert not result["changed"]


def test_length_has_no_stop_token_and_can_have_a_grade() -> None:
    a, b = _panel(), _panel()
    row = b[2]["subject"]["w/s/a"]
    row.update(stop="length", answer=None)
    row["events"][0]["reply"]["finish"] = "length"
    row["events"][0]["reply"]["tokens"]["stop_id"] = None
    b[0]["workflows"][0]["variants"][0]["subject"].update(
        mechanical=0, score=0.0, status="length"
    )
    result = compare_role(a, b, "subject")
    assert result["changed"] and not result["incomplete"]
    assert result["changed_finishes"] == result["changed_stop_ids"] == 1
    assert result["changed_statuses"] == result["changed_mechanical"] == 1
    assert result["changed_scores"] == 1


def test_grade_change_alone_has_no_divergent_turn() -> None:
    a, b = _panel(), _panel()
    b[0]["workflows"][0]["variants"][1]["baseline"]["score"] = 0.5
    result = compare_role(a, b, "baseline")
    assert result["changed_scores"] == 1 and result["changed_mechanical"] == 0
    assert result["differences"][0]["first_divergence"] is None
    assert result["differences"][0]["changes"] == ["scores"]


def test_unmatched_turn_without_prior_divergence() -> None:
    a, b = _panel(), _panel()
    b[2]["subject"]["w/s/a"]["events"].append(_event(1))
    result = compare_role(a, b, "subject")
    assert result["incomplete"] and result["changed"]
    assert result["candidate_only_turns"] == 1
    assert result["differences"][0]["first_divergence"] == 1


def test_infrastructure_failure_is_not_a_grade() -> None:
    a, b = _panel(), _panel()
    row = b[2]["subject"]["w/s/a"]
    row.update(stop="cancelled", answer=None)
    reply = row["events"][0]["reply"]
    reply.pop("tokens")
    reply.update(text="", output_tokens=0, finish="cancelled")
    b[0]["workflows"][0]["variants"][0]["subject"].update(
        score=None, status="cancelled", mechanical=None
    )
    result = compare_role(a, b, "subject")
    assert result["incomplete"]
    assert result["missing_scores"] == result["missing_outcomes"] == 1
    assert result["changed_scores"] == result["changed_mechanical"] == 0


def test_case_identity_required() -> None:
    a, b = _panel(), _panel()
    b[0]["workflows"][0]["variants"][1]["id"] = "w/s/a"
    with pytest.raises(ValueError):
        compare_role(a, b, "subject")
    with pytest.raises(ValueError):
        compare_role(a, a, "judge")
    b = _panel()
    b[2]["subject"]["w/s/a"]["events"][0]["turn"] = 1
    with pytest.raises(ValueError, match="misordered"):
        compare_role(a, b, "subject")
    b[2]["subject"].pop("w/s/a")
    with pytest.raises(ValueError, match="inventory"):
        compare_role(a, b, "subject")

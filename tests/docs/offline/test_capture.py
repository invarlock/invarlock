"""Exercise both offline answer transports and the real judge preflight."""

import json

from invarlock.engine import run_digest
from tests.docs.offline.commands import block, read, run, stage


def test_answer_capture_to_judge_preflight(tmp_path):
    page = "examples/answer-capture/README.md"
    stage(tmp_path, "examples/answer-capture", "examples/judge-measurements")
    run(tmp_path, block(page, "--adapter examples.answer_capture_offline"))
    run(tmp_path, block(page, "--transport answer-transport.json"))
    for name in ("answer-capture-output", "answer-process-output"):
        saved = tmp_path / name
        assert len(list(saved.glob("*.attempt.json"))) == 2
        for side in ("baseline", "subject"):
            records = read(saved / f"{side}_run.json")["records"]
            assert [(row["id"], row["output"]) for row in records] == [
                ("case-1", "offline fixture answer")
            ]

    run(tmp_path, block(page, "python -m examples.answer_capture_judge"))
    prepared = tmp_path / "captured-judge-inputs"
    plan = read(prepared / "plan.json")
    for side in ("baseline", "subject"):
        frozen = read(tmp_path / "answer-process-output" / f"{side}_run.json")
        assert plan[f"{side}_run_sha256"] == run_digest(frozen)
    assert plan["schedule"]["expected_trials"] == 2

    # The synthetic grader has no live provider. Only this failure is expected.
    preflight = block(page, "invarlock evaluate captured-judge-inputs/request.json")
    assert "--preflight" in preflight
    result = json.loads(run(tmp_path, preflight, status=2))
    assert result["kind"] == "judge" and result["ok"] is False
    assert "configured collection requires a supported provider" in result["errors"][0]
    assert not (prepared / "evidence").exists()

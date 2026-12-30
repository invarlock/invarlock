"""Storage admission for compact hosted sessions, without contacting a service."""

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from examples.workflow_review.generate import generate
from invarlock.workflows import schedule, storage, storage_requirements, volumes
from invarlock.workflows.contracts import digest, encode, read, signed
from tests.workflows.test_volumes import repin
from tests.workflows.test_volumes import volumes as packaging


def hosted(model):
    settings = {
        "profile": "chat-completions-v1",
        "service": "openai",
        "request_model": "fixture",
        "response_model": "fixture",
        "route": None,
        "response_provider": None,
        "reasoning": None,
        "input_overhead": 32,
        "max_request_bytes": 65536,
        "max_response_bytes": 4194304,
        "timeout_seconds": 60,
    }
    return {
        **model,
        "provider": "hosted_chat",
        "settings": settings,
        "artifact": digest(settings),
        "seed": 0,
    }


def receipt(model):
    return {
        "model": digest(model),
        "service": digest(model["settings"]),
        "profile": "chat-completions-v1",
    }


@pytest.mark.parametrize("side", ["baseline", "subject"])
def test_hosted_page_splits_before_dispatch_without_changing_old_pages(tmp_path, side):
    path, _, _ = generate(
        tmp_path, compact=True, selection=["intake"], session_bytes=46800
    )
    plan = read(path)
    plan["packaging"] = packaging(262144)
    plan["limits"].update(attempts=1, unresolved="stop")
    pair = schedule.jobs(plan, side, {})
    assert len(pair) == 2
    for job in pair:
        job["case"]["prompt"] = "Return the intake record."
    for version in ("v1", "v2"):
        plan["format"] = "invarlock/workflow-plan-" + version
        assert list(schedule.pages(plan, side, pair)) == [pair]
        assert storage.reserve(plan, side, pair) == 130944

    plan[side] = hosted(plan[side])
    proof = receipt(plan[side])
    # The ordinary pair leaves only 128 bytes, less than even one service record.
    with pytest.raises(ValueError, match="page capacity before admission"):
        storage.reserve(plan, side, pair, receipt=proof)
    assert list(schedule.pages(plan, side, pair)) == [[pair[0]], [pair[1]]]
    for job in pair:
        reserve = storage.reserve(plan, side, [job], receipt=proof)
        assert reserve == storage.reserve(plan, side, [job])
        assert reserve <= volumes.page_limit(plan)


def test_hosted_projection_counts_fixed_and_interactive_metadata(tmp_path):
    path, _, _ = generate(
        tmp_path, compact=True, selection=["intake", "actions"], variants=1
    )
    plan = read(path)
    plan["limits"].update(attempts=1, unresolved="stop", turns=64, calls=63)
    jobs = schedule.jobs(plan, "subject", {})
    local = storage.project(plan)
    plan["subject"] = hosted(plan["subject"])
    service = {"response": digest("response"), "completion_id": digest("id")}
    extra = len(encode({"service": service})) - len(encode({})) + 1
    reserve = 0
    for job, turns in zip(jobs, (1, 64), strict=True):
        difference = storage.row_bytes(plan, "subject", job) - storage.row_bytes(
            plan, "baseline", job
        )
        assert difference >= turns * extra
        reserve += difference
    projection = storage.project(plan)
    assert (
        projection["projected_journal_bytes"]
        == local["projected_journal_bytes"] + reserve
    )
    assert (
        projection["projected_bytes"] - projection["plan_bytes"]
        == local["projected_bytes"] - local["plan_bytes"] + reserve
    )


def test_hosted_journal_boundary_without_packaging(tmp_path):
    path, trust, _ = generate(tmp_path, compact=True, selection=["intake"], variants=1)
    plan = read(path)
    plan["subject"] = hosted(plan["subject"])
    plan["limits"].update(attempts=1, unresolved="stop")
    plan["limits"]["journal_bytes"] = storage.project(plan)["projected_journal_bytes"]
    repin(path, trust, plan)
    assert storage_requirements(path, trust)["storage_warning"] is None
    storage.load_for_collection(path, trust, "subject")
    plan["limits"]["journal_bytes"] -= 1
    repin(path, trust, plan)
    assert storage_requirements(path, trust)["storage_warning"]
    with pytest.raises(ValueError, match="insufficient volume reservation"):
        storage.load_for_collection(path, trust, "subject")


def test_hosted_single_reply_exceeds_page_despite_spare_total_capacity(tmp_path):
    path, trust, _ = generate(
        tmp_path, compact=True, selection=["intake"], variants=1, session_bytes=20650
    )
    plan = read(path)
    plan["limits"].update(attempts=1, unresolved="stop")
    plan["packaging"] = packaging(65536)
    assert storage.project(plan)["storage_warning"] is None
    plan["subject"] = hosted(plan["subject"])
    repin(path, trust, plan)
    projection = storage_requirements(path, trust)
    assert projection["projected_bytes"] < projection["package_limit"]
    assert projection["projected_journal_bytes"] < projection["journal_limit"]
    assert projection["storage_warning"]
    with pytest.raises(ValueError, match="page capacity before admission"):
        storage.reserve(plan, "subject", schedule.jobs(plan, "subject", {}))
    with pytest.raises(ValueError, match="insufficient volume reservation"):
        storage.load_for_collection(path, trust, "subject")


def test_maximum_hosted_turns_and_escaped_text_fit_signed_page(tmp_path):
    path, _, _ = generate(
        tmp_path, compact=True, selection=["actions"], scenarios=8, batch_size=16
    )
    plan = read(path)
    model = plan["baseline"] = hosted(plan["baseline"])
    plan["limits"].update(attempts=1, unresolved="stop", turns=64, calls=63)
    group = schedule.jobs(plan, "baseline", {})
    assert len(group) == 16
    call = '{"call":"get","key":"confirmed"}'
    answer = "\0" * (plan["limits"]["bytes"] - 63 * len(call))
    assert answer
    events = [
        {
            "reply": {
                "text": text,
                "finish": "stop",
                "elapsed_ms": 1000,
                "rendered": digest(["wire", i]),
                "input_tokens": model["context"] - model["output"],
                "output_tokens": 100,
                "service": {
                    "response": digest(["reply", i]),
                    "completion_id": digest(i),
                },
            }
        }
        for i, text in enumerate([call] * 63 + [answer])
    ]
    rows = [
        storage.pack({"id": j["id"], "events": events, "answer": answer}) for j in group
    ]
    assert "text_b64" in rows[0]["replies"][-1]
    clock = 2**63 - 1
    page = {
        "format": storage.REPLIES,
        "role": "baseline",
        "plan": digest(plan),
        "jobs": digest(group),
        "index": 199999,
        "attempts": [{"attempt": 1, "started_ns": clock, "status": "completed"}],
        "ended_ns": clock,
        "receipt": receipt(model),
        "rows": rows,
    }
    private = Ed25519PrivateKey.generate()
    header = len(encode(signed({**page, "rows": []}, private)))
    assert header <= storage.reserve(plan, "baseline", [])
    bound = storage.reserve(plan, "baseline", group, receipt=page["receipt"])
    assert len(encode(signed(page, private))) <= bound <= volumes.page_limit(plan)
    assert bound == storage.reserve(plan, "baseline", group)

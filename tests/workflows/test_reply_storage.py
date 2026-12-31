"""Lossless storage with identical grading and unchanged limits."""

import json
from base64 import b64decode, b64encode

import pytest
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock.cli.app import app
from invarlock.workflows import (
    collect,
    expectations,
    preflight,
    publish,
    verify_records,
)
from invarlock.workflows.contracts import (
    ROLES,
    TOTAL_LIMIT,
    digest,
    encode,
    read,
    signed,
)


def test_storage_cli_needs_no_resources_or_key(tmp_path):
    path, trust, key = generate(
        tmp_path, selection=["writing"], compact=True, session_bytes=32768
    )
    key.unlink()
    for role in ("baseline", "subject", "judge"):
        (tmp_path / f"{role}.json").unlink()
    args = [
        "evaluate",
        str(path),
        "--workflow-trust",
        str(trust),
        "--workflow-stage",
        "storage",
        "--json",
    ]
    cli = CliRunner()
    assert cli.invoke(app, [*args, "--max-batches", "1"]).exit_code == 2
    result = cli.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["checkpoint_encoding"] == "replies-v1"
    assert not (tmp_path / "journal").exists()


def approve(path, trust, plan):
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))


def test_sizing_only_at_full_shape(tmp_path):
    from invarlock.workflows import storage_requirements

    path, trust, _ = generate(tmp_path, full=True)
    plan = read(path)
    plan["limits"]["bytes"] = 32768
    approve(path, trust, plan)
    legacy = storage_requirements(path, trust)
    assert legacy["projected_bytes"] > TOTAL_LIMIT and legacy["storage_warning"]
    plan["checkpoint_encoding"] = "replies-v1"
    path.write_bytes(encode(plan))
    with pytest.raises(ValueError, match="inventory mismatch"):
        storage_requirements(path, trust)
    approve(path, trust, plan)
    bound = storage_requirements(path, trust)
    assert not bound["storage_warning"]
    assert bound["package_limit"] == TOTAL_LIMIT == 384 * 1024**2
    assert bound["projected_bytes"] < TOTAL_LIMIT
    assert bound["projected_journal_bytes"] < plan["limits"]["journal_bytes"]
    assert not (tmp_path / "journal").exists()
    plan["limits"]["journal_bytes"] = bound["projected_journal_bytes"] - 1
    approve(path, trust, plan)
    assert storage_requirements(path, trust)["storage_warning"]
    plan["checkpoint_encoding"] = "guess"
    approve(path, trust, plan)
    with pytest.raises(ValueError):
        storage_requirements(path, trust)


@pytest.mark.parametrize(
    "payload",
    ["\0" * 32768, "🌿" * 8192, '"\\' * 16384],
    ids=["controls", "unicode", "escapes"],
)
def test_replay_compact_at_output_limit(tmp_path, payload):
    path, trust, key = generate(
        tmp_path, selection=["writing", "actions", "repair"], batch_size=2
    )
    plan = read(path)
    plan["limits"]["bytes"] = 32768
    plan["checkpoint_encoding"] = "replies-v1"
    data = read(tmp_path / "subject.json")
    slot = next(k for k in data if k.startswith("writing/"))
    data[slot] = [payload]
    plan["subject"]["artifact"] = digest(data)
    (tmp_path / "subject.json").write_bytes(encode(data))
    approve(path, trust, plan)
    info = preflight(path, trust)
    assert not info["storage_warning"]
    work = tmp_path / "work"
    out = tmp_path / "review"
    assert not collect(path, trust, key, work, "baseline", max_batches=1)["complete"]
    for role in ROLES:
        result = collect(path, trust, key, work, role)
        assert result["complete"]
        assert result["journal_bytes"] <= info["projected_journal_bytes"]
    result = publish(path, trust, key, work, out)
    profile, snapshot, records = verify_records(out, trust)
    assert (
        profile == result
        and snapshot == plan
        and profile["policy_result"] == "regression"
    )
    assert profile["bytes"] <= info["projected_bytes"]
    assert records["subject"][slot]["answer"] == payload
    assert (
        len(
            next(r for k, r in records["subject"].items() if k.startswith("actions/"))[
                "events"
            ]
        )
        > 1
    )
    saved = work / records["subject"][slot]["shard"]
    raw = saved.read_bytes()
    assert len(raw) < 65536
    original = read(saved)["body"]
    assert original["format"] == "invarlock/workflow-replies-v1"
    assert "answer" not in original["rows"][0]
    signer = load_pem_private_key(key.read_bytes(), password=None)
    # Even a re-signed malformed page cannot substitute its replayed trace.
    for change in ("trace", "reply", "encoding", "representation", "extra", "format"):
        page = read(saved)["body"]
        row = page["rows"][0]
        if change == "trace":
            row["trace"] = digest([])
        elif change == "reply":
            row["replies"] = []
        elif change == "encoding":
            row["replies"][0]["text_b64"] = "invalid!"
        elif change == "representation":
            # Same decoded UTF-8, different wire spelling. Even unused Base64
            # padding bits form part of the approved compact representation.
            reply = row["replies"][0]
            if "text" in reply:
                reply["text_b64"] = b64encode(reply.pop("text").encode()).decode()
            elif payload.startswith("\0"):
                encoded = reply["text_b64"]
                assert encoded.endswith("A=")
                reply["text_b64"] = encoded[:-2] + "B="
                assert b64decode(reply["text_b64"], validate=True) == payload.encode()
            else:
                reply["text"] = b64decode(reply.pop("text_b64"), validate=True).decode()
        elif change == "extra":
            row["answer"] = "substitution"
        else:
            page["format"] = "invarlock/workflow-checkpoint-v1"
        saved.write_bytes(encode(signed(page, signer)))
        with pytest.raises(ValueError):
            collect(path, trust, key, work, "subject")
        saved.write_bytes(raw)


def test_marker_reserved_before_dispatch(tmp_path):
    path, trust, key = generate(tmp_path, selection=["analysis"], batch_size=1)
    plan = read(path)
    plan["checkpoint_encoding"] = "replies-v1"
    plan["limits"]["journal_bytes"] = 16000
    approve(path, trust, plan)
    with pytest.raises(ValueError, match="capacity before admission"):
        collect(path, trust, key, tmp_path / "work", "baseline")
    assert not list((tmp_path / "work").iterdir())

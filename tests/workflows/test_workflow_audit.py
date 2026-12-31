"""Interoperability and decision tests for offline workflow reviews."""

import pytest

from examples.workflow_review.generate import generate
from invarlock.workflows import expectations, preflight
from invarlock.workflows.contracts import digest, encode, read, validate


def approve(path, trust, plan):
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))


def test_local_runner_identity(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["repair"])
    plan = read(path)
    plan.pop("checks_artifact", None)
    for identity in (
        "runner:latest",
        "sha256:abc",
        "sha256:" + "f" * 64 + "tag",
        "runner",
    ):
        plan["runner"] = identity
        approve(path, trust, plan)
        with pytest.raises(ValueError, match="runner"):
            validate(plan, read(trust))
    for identity in (digest("local image"), "runner@" + digest("remote manifest")):
        plan["runner"] = identity
        approve(path, trust, plan)
        validate(plan, read(trust))


def test_integer_controls_require_integer_tokens(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["writing"])
    plan = read(path)
    for owner, field in (
        (plan["subject"], "batch_size"),
        (plan["limits"], "attempts"),
        (plan["workflows"][0]["rating"], "repetitions"),
    ):
        old = owner[field]
        owner[field] = float(old)
        approve(path, trust, plan)
        with pytest.raises(ValueError, match="invalid workflow plan"):
            validate(plan, read(trust))
        owner[field] = old
    approve(path, trust, plan)
    assert preflight(path, trust)["sessions"] == 4


def test_preflight_pins_all_synthetic_workers(tmp_path):
    path, trust, _ = generate(tmp_path)
    assert preflight(path, trust)["sessions"] == 28
    for role in ("checks", "judge"):
        target = tmp_path / (role + ".json")
        original = target.read_bytes()
        target.write_bytes(b"{}")
        with pytest.raises(ValueError, match="artifact|fixture"):
            preflight(path, trust)
        target.write_bytes(original)


def test_cpu_preflight_uses_only_known_canaries(tmp_path, monkeypatch):
    from invarlock.workflows import software

    image = digest("worker image")
    path, trust, _ = generate(
        tmp_path, selection=["repair"], scenarios=4, function_image=image
    )
    assert not (tmp_path / "checks.json").exists()
    observed = []

    def observe(image_ref, language, source, x):
        assert image_ref == image and "return" in source
        observed.append(language)
        return {"status": "observed", "value": x + 1}

    monkeypatch.setattr(software, "_run", observe)
    report = preflight(path, trust)
    assert sorted(observed) == ["go", "python", "typescript"]
    assert report["software"]["image"] == image
    assert report["software"]["planned_submissions"] == 16
    monkeypatch.setattr(
        software, "_run", lambda *a: {"status": "invalid", "value": None}
    )
    with pytest.raises(ValueError, match="canary"):
        preflight(path, trust)


def test_unsupported_check_truth_never_scores(tmp_path):
    from examples.workflow_review.generate import fixture
    from invarlock.workflows import software

    case, replies = fixture("repair", 0, 1, {})
    rule = case["grade"]
    answer = replies[-1]
    checks = {}
    fixture("repair", 0, 1, checks)
    record = software.observe(rule, answer, "synthetic", checks)
    record["after"][1]["value"] = 9
    assert software.replay(rule, answer, "synthetic", record) == (
        0,
        "functional_failure",
    )


def test_partial_counts_and_exact_journal(tmp_path):
    from invarlock.workflows import collect, publish

    path, trust, key = generate(tmp_path, selection=["analysis"], batch_size=1)
    root = tmp_path / "journal"
    paused = collect(path, trust, key, root, "baseline", max_batches=1)
    assert not paused["complete"] and paused["records"] == 1
    assert paused["attempts"]["baseline"]["batches"] == 1
    with pytest.raises(ValueError):
        collect(path, trust, key, root, "baseline", max_batches=-1)
    for role in ("baseline", "subject"):
        collect(path, trust, key, root, role)
    first = root / "baseline-000000.1.start"
    marker = first.read_bytes()
    first.unlink()
    with pytest.raises((ValueError, OSError)):
        publish(path, trust, key, root, tmp_path / "bad")
    first.write_bytes(marker)
    stale = root / "baseline-000000.2.start"
    stale.write_bytes(marker)
    with pytest.raises(ValueError):
        publish(path, trust, key, root, tmp_path / "extra")
    stale.unlink()
    assert publish(path, trust, key, root, tmp_path / "pack")["verified"]


def test_stages_cannot_mix_journals(tmp_path):
    from invarlock.workflows import collect

    path, trust, key = generate(tmp_path, selection=["analysis"])
    root = tmp_path / "journal"
    collect(path, trust, key, root, "baseline")
    changed = read(path)
    changed["run_id"] = "new"
    approve(path, trust, changed)
    with pytest.raises(ValueError):
        collect(path, trust, key, root, "subject")
    assert not list(root.glob("subject*"))


def test_missing_answer_never_assigned_to_a_reviewer(tmp_path):
    from invarlock.workflows import ratings

    assert (
        ratings.assignments(
            "plan", [{"id": "slot", "reviewer": "someone", "prompt": {"answer": None}}]
        )
        == {}
    )
    assert not ratings.resolve(
        [{"answer": None, "stop": "missing_answer"}],
        {"reviewers": ["a"], "repetitions": 1, "adjudicator": None},
    )[1]


def test_reviewer_abstention_cannot_hide_a_required_failure(tmp_path):
    from invarlock.workflows import collect, publish

    path, trust, key = generate(tmp_path, selection=["writing"])
    plan = read(path)
    for role in ("subject", "judge"):
        file = tmp_path / f"{role}.json"
        script = read(file)
        if role == "judge":
            for slot in script:
                if "/subject/" in slot:
                    script[slot] = ['{"rating":null}']
        else:
            script["writing/t0-case0/v0"] = ["promise"]
        plan[role]["artifact"] = digest(script)
        file.write_bytes(encode(script))
    approve(path, trust, plan)
    work = tmp_path / "journal"
    for role in ("baseline", "subject", "judge"):
        collect(path, trust, key, work, role)
    result = publish(path, trust, key, work, tmp_path / "pack")
    assert result["policy_result"] == "regression"
    w = result["workflows"][0]
    assert w["critical_failures"] == ["writing/t0-case0/v0"]
    assert len(w["unresolved"]) == 2 and w["variants"][0]["subject"]["score"] is None


def test_faulty_fixtures_have_preservation_cases():
    from examples.workflow_review.generate import fixture
    from invarlock.workflows import software

    for index in (0, 2, 3):
        scripts = {}
        v, replies = fixture("repair", index, 1, scripts)
        rule = v["grade"]
        result = software.observe(rule, replies[-1], "synthetic", scripts)
        assert [
            obs["value"] == target
            for obs, (_, target) in zip(result["before"], rule["tests"], strict=True)
        ] == [False, True, True]


def test_labels_are_exact_and_approved(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["synthesis"])
    plan = read(path)
    item = plan["workflows"][0]["scenarios"][0]["variants"][0]
    item["reference"] = "[AA] also claims B."
    approve(path, trust, plan)
    with pytest.raises(ValueError, match="citation"):
        validate(plan, read(trust))
    item["reference"] = "[A] first. [B] second."
    approve(path, trust, plan)
    validate(plan, read(trust))


def test_preflight_forecast_and_checked_counts(tmp_path, monkeypatch):
    from invarlock.workflows.providers import Scripted

    path, trust, _ = generate(tmp_path, selection=["writing"], scenarios=3, variants=3)
    for row in (
        {"input_tokens": -1, "rendered": digest("ok")},
        {"input_tokens": True, "rendered": digest("ok")},
        {"input_tokens": 2, "rendered": "absent"},
    ):
        with monkeypatch.context() as m:
            m.setattr(
                Scripted,
                "call",
                lambda self, sessions, op, row=row: [row] * len(sessions),
            )
            with pytest.raises(ValueError, match="token count"):
                preflight(path, trust)
    data = preflight(path, trust)
    w = data["workflows"][0]
    assert (w["scenarios"], w["pairs"], w["sessions"], w["trials"]) == (3, 9, 18, 36)
    assert w["meaning"] and w["missing_policy"] == "complete_pairs_required"


def test_verified_review_rejects_repeated_shard_and_busy_journal(tmp_path):
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    from invarlock.workflows import collect, publish, verify
    from invarlock.workflows.collection import locked_journal
    from invarlock.workflows.contracts import signed

    path, trust, key = generate(tmp_path, selection=["actions"], batch_size=1)
    work = tmp_path / "saved"
    for side in ("baseline", "subject"):
        collect(path, trust, key, work, side)
    pack = tmp_path / "pack"
    with locked_journal(work):
        with pytest.raises(BlockingIOError):
            publish(path, trust, key, work, pack)
        with pytest.raises(BlockingIOError):
            collect(path, trust, key, work, "subject")
    assert publish(path, trust, key, work, pack)["verified"]
    manifest = pack / "workflow.json"
    index = read(manifest)["body"]
    index["shards"][1] = index["shards"][0]
    signer = load_pem_private_key(key.read_bytes(), password=None)
    manifest.write_bytes(encode(signed(index, signer)))
    with pytest.raises(ValueError, match="shard"):
        verify(pack, trust)


@pytest.mark.manual
def test_isolated_function_checks_restart_after_lost_result(tmp_path, monkeypatch):
    import os

    from invarlock.workflows import collect, publish, software, verify

    image = os.getenv("INVARLOCK_FUNCTION_IMAGE")
    if not image:
        pytest.skip("requires an approved local function runner image")
    plan, trust, key = generate(tmp_path, selection=["repair"], function_image=image)
    actual = software._run

    def lost_result(*args):
        # The worker finished, but the host never checkpointed its result.
        assert actual(*args) == {"status": "observed", "value": 1}
        raise InterruptedError("lost first observation")

    reports = []
    for label in ("recovered", "control"):
        journal = tmp_path / (label + "-journal")
        for side in ("baseline", "subject"):
            collect(plan, trust, key, journal, side)
        if label == "recovered":
            with monkeypatch.context() as m:
                m.setattr(software, "_run", lost_result)
                with pytest.raises(InterruptedError):
                    collect(plan, trust, key, journal, "checks")
            assert (journal / "checks-000000.1.start").is_file()
            assert not (journal / "checks-000000.json").exists()
        assert collect(plan, trust, key, journal, "checks")["records"] == 4
        pack = tmp_path / label
        publish(plan, trust, key, journal, pack)
        reports.append(verify(pack, trust))
    recovered, control = reports
    assert recovered["attempts"]["checks"] == {"batches": 2, "unresolved": 1}
    assert control["attempts"]["checks"] == {"batches": 1, "unresolved": 0}
    assert recovered["workflows"] == control["workflows"]

    def records(label):
        return read(tmp_path / label / "checks-000000.json")["body"]["rows"]

    assert records("recovered") == records("control")

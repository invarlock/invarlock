"""Exercise synthetic benchmark output through the installed commands."""

import json
import os
import subprocess
import sys
from itertools import chain, count
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.workflow_review.generate import generate
from invarlock.engine import workflows
from invarlock.workflows.contracts import digest, encode, read, validate

SCRIPT = Path(__file__).parents[2] / "examples" / "workflow_review" / "benchmark.py"


@pytest.mark.parametrize(
    ("selection", "manual"),
    [
        pytest.param(["writing"], "ballots", id="human-review"),
        pytest.param(["synthesis", "writing"], "ballots", id="mixed-review"),
        pytest.param(["intake"], "assessment", id="external-assessment"),
        pytest.param(["defect", "intake"], "assessment", id="mixed-checks"),
    ],
)
@pytest.mark.parametrize("native_all", [False, True])
def test_prepared_requires_staged_review_before_work(
    tmp_path, monkeypatch, capsys, selection, manual, native_all
):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    source, root = tmp_path / "inputs", tmp_path / "run"
    mixed = len(selection) > 1
    path, trust, _ = generate(
        source, selection=selection, compact=True, scenarios=2 if mixed else 1
    )
    plan = read(path)
    workflow = plan["workflows"][-1]
    # Mixed plans retain a runnable judge or runner for the first workflow.
    if manual == "ballots":
        workflow["rating"]["reviewers"] = [digest("reader-a"), digest("reader-b")]
        if not mixed:
            plan["judge"] = None
    else:
        variants = workflow["scenarios"][-1]["variants"]
        if mixed:
            variants = variants[-1:]
        for variant in variants:
            variant["grade"] = {
                "kind": "assessment",
                "assessor": digest("assessor"),
                "material": digest("material"),
                "method": digest("method"),
            }
    approved = workflows.expectations(plan, read(trust)["signer"])
    validate(plan, approved)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(approved))

    def unexpected(*args, **kwargs):
        pytest.fail("prepared review started a CLI stage")

    monkeypatch.setattr(benchmark, "subprocess", SimpleNamespace(run=unexpected))
    argv = [str(SCRIPT), str(root), "--prepared", str(source)]
    if mixed:
        argv.extend(["--uninterrupted", "--parallel-preflight"])
    if native_all:
        argv.append("--native-all")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert "use staged evaluation" in output.err and not output.out
    assert not root.exists()


def test_prepared_automated_checks_and_judge_run(tmp_path):
    source, root = tmp_path / "inputs", tmp_path / "run"
    generate(source, selection=["defect", "writing"], compact=True)
    result = json.loads(
        subprocess.check_output(
            [sys.executable, SCRIPT, root, "--prepared", source, "--uninterrupted"]
        )
    )
    assert result["policy_result"] == "pass"
    assert result["sessions"] == 8 and result["matched"] == 4
    assert result["trials"] == {"defect": 0, "writing": 8}
    assert {"run-checks", "run-judge", "verify", "report"} <= result["seconds"].keys()


@pytest.mark.parametrize("uninterrupted", [False, True])
def test_native_all_prepared_review(tmp_path, monkeypatch, capsys, uninterrupted):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    source, root = tmp_path / "inputs", tmp_path / "run"
    generate(source, selection=["defect", "writing"], compact=True, batch_size=1)
    argv = [str(SCRIPT), str(root), "--prepared", str(source), "--native-all"]
    if uninterrupted:
        argv.extend(["--uninterrupted", "--parallel-preflight", "--single-pass-report"])

    first = root / "journal/baseline-000000.json"
    paused = []
    calls = []

    def record(args, **kwargs):
        calls.append(args)
        completed = subprocess.run(args, **kwargs)
        if "--max-batches" in args:
            paused.append(first.read_bytes())
        return completed

    monkeypatch.setattr(benchmark, "subprocess", SimpleNamespace(run=record))
    monkeypatch.setattr(sys, "argv", argv)
    benchmark.main()
    result = json.loads(capsys.readouterr().out)
    assert result["execution"]["native_all"] is True
    assert result["execution"]["pause_requested"] is not uninterrupted
    assert ("--parallel-preflight" in calls[0]) is uninterrupted
    assert not any("--parallel-preflight" in call for call in calls[1:])
    assert result["cli_invocations"] == len(calls) == (3 if uninterrupted else 5)
    assert result["policy_result"] == "pass"
    assert result["sessions"] == 8 and result["matched"] == 4
    assert result["trials"] == {"defect": 0, "writing": 8}
    published = json.loads((root / "run-all.json").read_bytes())
    assert published["verified"]
    if uninterrupted:
        assert not paused and not (root / "pause.json").exists()
        assert set(result["seconds"]) == {"preflight", "run-all", "verify-and-report"}
        outputs = ["verify-and-report.json", "recipient/profile.json"]
    else:
        assert paused == [first.read_bytes()]
        pause = json.loads((root / "pause.json").read_bytes())
        assert not pause["complete"] and pause["records"] == 1
        assert set(result["seconds"]) == {
            "preflight",
            "pause",
            "run-all",
            "verify",
            "report",
        }
        outputs = ["verify.json", "report.json"]
    for name in outputs:
        assert json.loads((root / name).read_bytes()) == published
    for role in ("baseline", "subject"):
        stage = result["stages"][role]
        assert stage["wall_seconds"] is None and stage["tokens_per_second"] is None
        assert stage["attempts"] == 4
        scripts = json.loads((source / f"{role}.json").read_bytes())
        sizes = [len(script[-1].encode()) for script in scripts.values()]
        assert stage["final_answer_bytes"] == {
            "count": 4,
            "missing": 0,
            "total": sum(sizes),
            "minimum": min(sizes),
            "maximum": max(sizes),
        }


def test_native_all_rejects_explicit_single_check_worker(tmp_path):
    root = tmp_path / "run"
    rejected = subprocess.run(
        [sys.executable, SCRIPT, root, "--native-all", "--check-workers", "1"],
        capture_output=True,
    )
    assert (
        rejected.returncode == 2
        and b"--check-workers requires separate stages" in rejected.stderr
    )
    assert not rejected.stdout and not root.exists()


@pytest.mark.parametrize("kind", ["missing", "directory", "nonexecutable"])
def test_invalid_recipient_stops_before_generation(tmp_path, monkeypatch, capsys, kind):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    root, recipient = tmp_path / "run", tmp_path / "recipient"
    if kind == "directory":
        recipient.mkdir()
    elif kind == "nonexecutable":
        recipient.touch(mode=0o600)
        if os.access(recipient, os.X_OK):
            pytest.skip("filesystem does not distinguish executable files")

    def unexpected(*args, **kwargs):
        pytest.fail("generation started before checking the recipient")

    monkeypatch.setattr(benchmark, "generate", unexpected)
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), str(root), "--recipient", str(recipient)]
    )
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2 and "--recipient" in capsys.readouterr().err
    assert not root.exists()


@pytest.mark.parametrize("single_pass", [False, True])
def test_empty_recipient_html_gives_no_summary(
    tmp_path, monkeypatch, capsys, single_pass
):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    def truncate(args, **kwargs):
        completed = subprocess.run(args, **kwargs)
        if "--html" in args:
            args[args.index("--html") + 1].write_bytes(b"")
        return completed

    recipient = Path(sys.executable).with_name("invarlock")
    argv = [
        str(SCRIPT),
        str(tmp_path / "run"),
        "--native-all",
        "--recipient",
        str(recipient),
    ]
    if single_pass:
        argv.append("--single-pass-report")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(benchmark, "subprocess", SimpleNamespace(run=truncate))
    with pytest.raises(ValueError, match="empty.*HTML"):
        benchmark.main()
    assert not capsys.readouterr().out


@pytest.mark.parametrize("split", [True, False])
def test_stage_wall_time_includes_pause_and_keeps_precision(
    tmp_path, monkeypatch, capsys, split
):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    source = tmp_path / "inputs"
    generate(source, selection=["intake"], batch_size=1)
    argv = [str(SCRIPT), str(tmp_path / "run"), "--prepared", str(source)]
    if not split:
        argv.append("--uninterrupted")
    monkeypatch.setattr(sys, "argv", argv)
    # Preflight, baseline (optionally paused from 6 to 8), then subject.
    baseline = [2, 6, 8, 14] if split else [2, 14]
    ticks = chain([0, 1], baseline, [15, 26.00004], count(27))
    clock = SimpleNamespace(
        monotonic=ticks.__next__, monotonic_ns=lambda: round(next(ticks) * 10**9)
    )
    monkeypatch.setattr(benchmark, "time", clock)
    benchmark.main()
    result = json.loads(capsys.readouterr().out)
    seconds = result["seconds"]
    assert seconds.get("pause", 0) + seconds["run-baseline"] == (10 if split else 12)
    assert seconds["run-subject"] == 11
    assert result["cli_seconds"] == sum(seconds.values())
    assert result["stages"]["baseline"]["wall_seconds"] == 12
    assert result["stages"]["subject"]["wall_seconds"] == 11.00004


def test_prepared_benchmark_counts_returned_finals(tmp_path):
    source = tmp_path / "inputs"
    generate(
        source,
        selection=["intake", "actions"],
        answer_bytes=8192,
        typed_actions=True,
        volume_mib=1,
        total_mib=16,
        missing=True,
    )
    args = [
        sys.executable,
        SCRIPT,
        tmp_path / "run",
        "--prepared",
        source,
        "--single-pass-report",
        "--uninterrupted",
    ]
    result = json.loads(subprocess.check_output(args))
    assert result["answer_bytes_target"] is None
    assert result["cli_invocations"] == len(result["seconds"]) == 7
    assert result["sessions"] == 8 and result["matched"] == 3
    assert result["policy_result"] == "insufficient_evidence"
    for role in ("baseline", "subject"):
        scripts = json.loads((source / f"{role}.json").read_bytes())
        sizes = [len(s[-1].encode()) for s in scripts.values() if s[-1] is not None]
        assert result["stages"][role]["final_answer_bytes"] == {
            "count": len(sizes),
            "missing": len(scripts) - len(sizes),
            "total": sum(sizes),
            "minimum": min(sizes),
            "maximum": 8192,
        }


def test_prepared_rejects_explicit_generation_defaults_before_work(tmp_path):
    root = tmp_path / "run"
    for option, value in (("--answer-bytes", "0"), ("--batch-size", "16")):
        rejected = subprocess.run(
            [sys.executable, SCRIPT, root, "--prepared", tmp_path, option, value],
            capture_output=True,
        )
        assert rejected.returncode == 2 and b"preapproved" in rejected.stderr
        assert not rejected.stdout and not root.exists()


def test_generated_benchmark_target_is_separate_from_observed_bytes(tmp_path):
    root = tmp_path / "run"
    result = json.loads(
        subprocess.check_output([sys.executable, SCRIPT, root, "--answer-bytes", "512"])
    )
    assert result["answer_bytes_target"] == 512
    assert result["cli_invocations"] == len(result["seconds"]) == 9
    for stage in result["stages"].values():
        observed = stage["final_answer_bytes"]
        assert observed["count"] == 14 and observed["missing"] == 0
        assert observed["minimum"] < 512 == observed["maximum"]
        assert observed["total"] < 512 * observed["count"]


def test_synthetic_width_boundary_precedes_signing(tmp_path):
    for n in (65, 256, 512, 0, True):
        with pytest.raises(ValueError, match="synthetic batch size"):
            generate(tmp_path / "bad", selection=["intake"], batch_size=n)
        assert not (tmp_path / "bad").exists()
    plan, trust, _ = generate(tmp_path / "ok", selection=["intake"], batch_size=64)
    assert (
        workflows.preflight(plan, trust)["deployments"]["subject"]["concurrency"] == 64
    )


def test_synthetic_clis_reject_wide_plans_before_writing(tmp_path):
    root = tmp_path / "bad"
    for script in (SCRIPT, SCRIPT.with_name("generate.py")):
        rejected = subprocess.run(
            [sys.executable, script, root, "--batch-size", "512"],
            capture_output=True,
        )
        assert rejected.returncode == 2 and b"synthetic batch size" in rejected.stderr
        assert not rejected.stdout and not root.exists()


def test_benchmark_rejects_regenerated_inputs_after_preflight(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    source, root = tmp_path / "inputs", tmp_path / "run"
    generate(source, selection=["intake"], scenarios=1)
    initial = read(source / "trust.json")

    def regenerate(args, **kwargs):
        completed = subprocess.run(args, **kwargs)
        if "--preflight" in args:
            source.rename(tmp_path / "first")
            generate(source, selection=["intake"], scenarios=2)
        return completed

    monkeypatch.setattr(benchmark, "subprocess", SimpleNamespace(run=regenerate))
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), str(root), "--prepared", str(source)]
    )
    with pytest.raises(subprocess.CalledProcessError) as failure:
        benchmark.main()
    assert failure.value.returncode == 2
    assert not capsys.readouterr().out
    assert read(root / "trust.json") == initial
    assert not (root / "journal").exists()
    assert not (root / "run-baseline.json").exists()


def test_benchmark_rejects_unrelated_stage_summary(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    root = tmp_path / "run"

    def unrelated(args, *, stdout, **kwargs):
        pins = read(root / "trust.json")
        if "--preflight" not in args:
            pins["plan"] = digest("changed")
        stdout.write(encode(pins))

    monkeypatch.setattr(benchmark, "subprocess", SimpleNamespace(run=unrelated))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(root)])
    with pytest.raises(
        ValueError, match="pause plan differs from original expectations"
    ):
        benchmark.main()


@pytest.mark.parametrize("native_all", [False, True])
def test_benchmark_pins_original_signer_before_collection(
    tmp_path, monkeypatch, capsys, native_all
):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    source, root = tmp_path / "inputs", tmp_path / "run"
    _, trust, key = generate(source, selection=["intake"])
    _, other, replacement = generate(tmp_path / "other", selection=["intake"])
    assert read(trust)["plan"] == read(other)["plan"]
    assert read(trust)["signer"] != read(other)["signer"]

    def replace_snapshot(args, **kwargs):
        if "--preflight" not in args:
            pytest.fail("collection started with a different signer")
        completed = subprocess.run(args, **kwargs)
        other.replace(root / "trust.json")
        replacement.replace(key)
        return completed

    monkeypatch.setattr(benchmark, "subprocess", SimpleNamespace(run=replace_snapshot))
    argv = [str(SCRIPT), str(root), "--prepared", str(source), "--uninterrupted"]
    if native_all:
        argv.append("--native-all")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="trust"):
        benchmark.main()
    assert not capsys.readouterr().out
    assert not (root / "journal").exists()


@pytest.mark.parametrize("combined", [True, False])
def test_recipient_uses_own_working_directory_and_pins(
    tmp_path, monkeypatch, capsys, combined
):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    root = tmp_path / "run"
    target = root / "recipient"
    calls = []

    def observe(args, **kwargs):
        if "--trust-profile" in args:
            calls.append(args[1])
            assert kwargs["cwd"] == target
            trust = args[args.index("--trust-profile") + 1]
            assert trust.parent == target
            assert not trust.samefile(root / "trust.json")
            assert read(trust) == read(root / "trust.json")
            assert args[2] == target / "evidence"
            assert not (target / "signing.pem").exists()
            assert "PYTHONPATH" not in kwargs["env"]
            assert kwargs["env"]["PYTHONNOUSERSITE"] == "1"
        return subprocess.run(args, **kwargs)

    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "operator-only"))
    monkeypatch.setattr(benchmark, "subprocess", SimpleNamespace(run=observe))
    argv = [str(SCRIPT), str(root)]
    if combined:
        argv.extend(["--native-all", "--single-pass-report"])
    monkeypatch.setattr(sys, "argv", argv)
    benchmark.main()
    assert calls == (["verify"] if combined else ["verify", "report"])
    assert json.loads(capsys.readouterr().out)["policy_result"] == "pass"


@pytest.mark.parametrize(
    "fault, message",
    [
        ("inventory", "preflight inventory differs"),
        ("signer", "run-publish signer differs"),
        ("resume", "full baseline completed before the restart"),
        ("stage", "incomplete checks stage"),
        ("recipient", "recipient verification or report mismatch"),
        ("policy", "unexpected synthetic policy outcome"),
    ],
)
def test_benchmark_stops_before_summary_on_inconsistent_output(
    tmp_path, monkeypatch, capsys, fault, message
):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    root = tmp_path / "test"
    pins = {name: digest(name) for name in ("plan", "inventory", "signer")}

    def inputs(root, **kwargs):
        trust = root / "trust.json"
        trust.write_bytes(encode(pins))
        return root / "plan.json", trust, root / "signing.pem"

    def command(args, *, stdout, **kwargs):
        name = Path(stdout.name).stem
        doc = {**pins, "complete": True}
        if name == "preflight":
            doc.update(
                scenarios=1008,
                pairs=2016,
                sessions=4032,
                fixed_scenarios=862,
                tool_scenarios=146,
                tool_variants=292,
                trials=2304,
            )
            if fault == "inventory":
                doc["inventory"] = digest("other")
        elif name == "pause":
            doc["complete"] = fault == "resume"
        elif name == "run-checks":
            doc["complete"] = fault != "stage"
        elif name in {"run-publish", "verify", "report"}:
            doc.update(
                policy_result="regression" if fault == "policy" else "pass",
                verified=True,
            )
            if name == "run-publish":
                (root / "evidence").mkdir()
                if fault == "signer":
                    doc["signer"] = digest("other")
            if name == "report":
                args[args.index("--html") + 1].write_text("<html></html>")
                if fault == "recipient":
                    doc["policy_result"] = "regression"
        stdout.write(encode(doc))

    monkeypatch.setattr(benchmark, "generate", inputs)
    monkeypatch.setattr(benchmark, "subprocess", SimpleNamespace(run=command))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(root), "--full"])
    with pytest.raises(ValueError, match=message):
        benchmark.main()
    assert capsys.readouterr().out == ""


def test_full_checks_each_side_and_both_rating_denominators(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from examples.workflow_review import benchmark

    before = {
        "scenarios": 1008,
        "pairs": 2016,
        "sessions": 4032,
        "fixed_scenarios": 862,
        "tool_scenarios": 146,
        "tool_variants": 292,
        "trials": 2304,
    }
    workflows = []
    for name in benchmark.WORKFLOWS:
        slots = 576 if name in {"synthesis", "writing"} else 0
        counts = {
            "planned": 288,
            "attempted": 288,
            "completed": 288,
            "graded": 288,
            "trials": slots,
            "trial_attempts": slots,
            "graded_trials": slots,
        }
        workflows.append(
            {
                "id": name,
                "scenarios": 144,
                "variant_results": {"matched": 288},
                "counts": {"baseline": counts.copy(), "subject": counts.copy()},
            }
        )
    benchmark.check_full_preflight(before)
    benchmark.check_full_results(workflows)
    for key, value in before.items():
        with pytest.raises(ValueError, match="full"):
            benchmark.check_full_preflight({**before, key: value - 1})
    with pytest.raises(ValueError, match="full"):
        benchmark.check_full_results(workflows[:-1])
    for key, value in (("scenarios", 143), ("variant_results", {"matched": 287})):
        with pytest.raises(ValueError, match="coverage"):
            benchmark.check_full_results([{**workflows[0], key: value}, *workflows[1:]])
    for w in workflows:
        for side in w["counts"].values():
            for field in side:
                side[field] -= 1
                with pytest.raises(ValueError, match=w["id"]):
                    benchmark.check_full_results(workflows)
                side[field] += 1


def test_optimized_full_run_rejects_smoke_inventory(tmp_path):
    # Keep this test small. Request a full run but supply the smoke generator.
    root = tmp_path / "run"
    script = """
import benchmark
from generate import generate
def smoke(path, **kwargs):
    return generate(path, **{**kwargs, "full": False})
benchmark.generate = smoke
benchmark.main()
"""
    result = subprocess.run(
        [sys.executable, "-O", "-c", script, root, "--full", "--native-all"],
        cwd=SCRIPT.parent,
        capture_output=True,
    )
    assert result.returncode and not result.stdout
    assert b"full" in result.stderr
    assert not (root / "journal").exists()


def test_prepared_rejection_distinguishes_skipped_and_failed_ratings(tmp_path):
    source, root = tmp_path / "inputs", tmp_path / "run"
    path, trust, _ = generate(source, selection=["intake", "writing"], reject=True)
    plan = read(path)
    for role, slot in [
        ("subject", "writing/t0-case0/v0"),
        ("judge", "writing/t0-case0/v1/subject/0"),
    ]:
        scripts = source / f"{role}.json"
        replies = read(scripts)
        replies[slot] = [None]
        scripts.write_bytes(encode(replies))
        plan[role]["artifact"] = digest(replies)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    result = json.loads(
        subprocess.check_output(
            [sys.executable, SCRIPT, root, "--prepared", source, "--native-all"]
        )
    )
    assert result["policy_result"] == "regression"
    assert result["trials"]["writing"] == 8
    assert result["trial_attempts"]["writing"] == 6
    assert result["graded_trials"]["writing"] == 5
    assert result["trial_infrastructure_failures"]["writing"] == 1
    assert result["stages"]["subject"]["tokens_per_second"] is None

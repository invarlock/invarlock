"""Offline qualification over signed controls and illustrative operator samples."""

import json
from hashlib import sha256
from itertools import count
from shutil import copytree
from types import SimpleNamespace

import pytest

from examples.workflow_review.admission import (
    Sample,
    _finals,
    _reservations,
    compare,
    main,
    recommend,
)
from invarlock.engine import workflows
from invarlock.runtime_providers import vllm_steps
from invarlock.workflows.contracts import cases, encode, read
from tests.workflows.test_qualification_journey import _panel
from tests.workflows.test_wide_sessions import _install, _plan


@pytest.mark.parametrize("changed", [False, True])
def test_cap_advice_preserves_native_controls(tmp_path, monkeypatch, changed):
    ticks = count()
    monkeypatch.setattr(
        vllm_steps,
        "time",
        SimpleNamespace(monotonic_ns=lambda: next(ticks) * 10_000_000),
    )
    req, runs = _panel(tmp_path, monkeypatch, change_tokens=changed)
    panels = workflows.qualify_schedules(req, runs)
    samples = [
        Sample(panels["reviews"][key]["review"], "subject", "simulated", 896, wall)
        for key, wall in (("serial", 2000), ("batch", 1100))
    ]

    def measured(
        left="serial", right="batch", rows=samples, device="simulated", role="subject"
    ):
        return compare(
            req,
            runs,
            before=left,
            candidate=right,
            role=role,
            device=device,
            samples=rows,
            minimum_free_bytes=128,
        )

    result = measured()
    assert result["schedule"] == ("changed" if changed else "qualified")
    assert result["observed_peak"] == 2
    assert result["measured_gain"] == (None if changed else True)
    assert result["candidate_for_preflight"] is None  # Synthetic worker.
    _, plan, records = workflows.verify_records(
        runs["batch"], runs["batch"].parent / "trust.json"
    )
    model = plan["subject"]
    openings = sorted(
        r["events"][0]["reply"]["input_tokens"] + model["output"]
        for r in records["subject"].values()
    )
    assert result["reservations"]["max_opening_concurrency"] == 2
    assert result["reservations"]["shortest_opening_tokens_at_cap"] == sum(openings[:2])
    assert result["reservations"]["worst_opening_tokens"] == sum(openings[-2:])
    assert result["reservations"]["any_turn_upper_bound"] == 2 * model["context"]
    assert result["synthetic"]
    assert result["turns_with_width"] > result["sessions_per_arm"]
    assert result["turns_without_width"] == 0
    assert 0 < result["turns_at_cap"] <= result["turns_with_width"]
    assert "guard_unknown" in result["withheld"]
    if changed:
        return
    observed = [s._replace(source="operator") for s in samples]
    assert measured(rows=observed)["candidate_for_preflight"] is None
    for i in (0, 1):
        bad_times = observed.copy()
        bad_times[i] = observed[i]._replace(wall_seconds=0.001)
        with pytest.raises(ValueError, match="stage shorter"):
            measured(rows=bad_times)

    serial, _, _ = workflows.verify_records(
        runs["serial"], runs["serial"].parent / "trust.json"
    )
    latencies = [
        v["subject"]["elapsed_ms"] for w in serial["workflows"] for v in w["variants"]
    ]
    assert sum(latencies) > max(latencies)
    with pytest.raises(ValueError, match="stage shorter"):
        measured(
            rows=[observed[0]._replace(wall_seconds=max(latencies) / 1000), observed[1]]
        )

    for bad in (samples[:1], [samples[0]] * 2, samples + [samples[1]]):
        with pytest.raises(ValueError):
            measured(rows=bad)
    for delta in (
        {"wall_seconds": True},
        {"wall_seconds": float("inf")},
        {"wall_seconds": float("nan")},
        {"peak_bytes": 1025},
        {"device": "other"},
        {"role": "baseline"},
        {"review": "other-review"},
        {"source": "inferred"},
        {"guard_stopped": 0},
        {"extra_peak_bytes": True},
        {"extra_peak_bytes": 1025},
    ):
        with pytest.raises(ValueError):
            measured(rows=[samples[0], samples[1]._replace(**delta)])
    with pytest.raises(ValueError):
        measured(device="other")
    with pytest.raises(ValueError):
        measured(role="baseline")
    with pytest.raises(ValueError):
        measured(left="batch")

    assert not measured(rows=[samples[0], samples[1]._replace(wall_seconds=2000)])[
        "measured_gain"
    ]
    assert not measured(rows=[samples[0], samples[1]._replace(peak_bytes=897)])[
        "memory_floor_met"
    ]
    for delta, reason in (
        ({"guard_stopped": True}, "guard_stopped"),
        ({"extra_peak_bytes": 897}, "memory_floor"),
        ({"wall_seconds": 2000}, "not_faster"),
    ):
        assert (
            reason
            in measured(rows=[samples[0], samples[1]._replace(**delta)])["withheld"]
        )
    saved = runs["batch"]
    runs["batch"] = runs["serial"]
    with pytest.raises(ValueError):
        measured()
    runs["batch"] = saved
    wrong = read(req)
    wrong["runs"].pop(0)
    runs.pop("serial")
    req.write_bytes(encode(wrong))
    with pytest.raises(ValueError):
        measured()


def test_operator_stage_must_cover_authenticated_checkpoints(tmp_path, monkeypatch):
    from invarlock.workflows import collection, continuous

    # Keep the simulated session durations below the one-second sample.
    # Real host contention must not trip the session bound before the
    # independent checkpoint check that this test exercises.
    ticks = count(step=1_000_000)
    clock = SimpleNamespace(monotonic_ns=lambda: next(ticks))
    monkeypatch.setattr(continuous, "time", clock)
    monkeypatch.setattr(vllm_steps, "time", clock)
    stamps = count(1_735_000_000_000_000_000, 2_000_000_000)
    monkeypatch.setattr(
        collection, "time", SimpleNamespace(time_ns=lambda: next(stamps))
    )
    req, runs = _panel(tmp_path, monkeypatch)
    result = workflows.qualify_schedules(req, runs)
    first, second = [
        Sample(
            result["reviews"][name]["review"],
            "subject",
            "simulated",
            896,
            seconds,
            source="operator",
            guard_stopped=False,
        )
        for name, seconds in (("serial", 1000), ("batch", 1))
    ]

    def measured(sample):
        return compare(
            req,
            runs,
            before="serial",
            candidate="batch",
            role="subject",
            device="simulated",
            samples=[first, sample],
            minimum_free_bytes=128,
        )

    with pytest.raises(ValueError, match="checkpoint span"):
        measured(second)
    trust = runs["batch"].parent / "trust.json"
    for option in (1, "false", None, 0):
        with pytest.raises(ValueError, match="include_checkpoint_times"):
            workflows.verify_records(
                runs["batch"], trust, include_checkpoint_times=option
            )
    original = workflows.verify_records(runs["batch"], trust)
    enriched = workflows.verify_records(
        runs["batch"], trust, include_checkpoint_times=True
    )
    assert original[:2] == enriched[:2]
    clocks = [row.pop("checkpoint_times") for row in enriched[2]["subject"].values()]
    assert original[2]["subject"] == enriched[2]["subject"]
    span = max(t["ended_ns"] for t in clocks) - min(t["started_ns"] for t in clocks)
    assert span > 1_000_000_000
    with pytest.raises(ValueError, match="checkpoint span"):
        measured(second._replace(wall_seconds=span / 1e9 - 0.001))
    assert measured(second._replace(wall_seconds=span / 1e9))["measured_gain"]


def test_independent_telemetry_cli(tmp_path, monkeypatch, capsys):
    req, runs = _panel(tmp_path, monkeypatch)
    q = workflows.qualify_schedules(req, runs)
    rows = [
        Sample(
            q["reviews"][name]["review"],
            "subject",
            "simulated",
            896,
            seconds,
            guard_stopped=False,
        )._asdict()
        for name, seconds in (("serial", 2), ("batch", 1))
    ]
    rows[1]["extra_peak_bytes"] = 950
    path = tmp_path / "observations.json"
    path.write_bytes(
        encode(
            {
                "before": "serial",
                "candidate": "batch",
                "device": "simulated",
                "role": "subject",
                "minimum_free_bytes": 128,
                "samples": rows,
            }
        )
    )
    pin = sha256(path.read_bytes()).hexdigest()
    args = [str(req), str(path), pin, "--json"]
    for name, root in runs.items():
        args.extend(["--workflow-run", f"{name}={root}"])
    assert main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result == recommend(req, runs, path, pin)
    assert result["sampled_free_bytes"] == 128
    assert result["least_observed_free_bytes"] == 74
    assert result["withheld"] == ["illustration", "memory_floor"]
    assert result["candidate_for_preflight"] is None

    # Keep the approved outer signer and body while replacing only the signature.
    other = copytree(runs["batch"], tmp_path / "other")
    target = other / "workflow.json"
    doc = read(target)
    wrong = read(runs["serial"] / "workflow.json")["signature"]["signature"]["value"]
    for stale in (wrong, wrong[:-4]):
        doc["signature"]["signature"]["value"] = stale
        target.write_bytes(encode(doc))
        alternate = [
            f"batch={other}" if arg.startswith("batch=") else arg for arg in args
        ]
        assert main(alternate) == 4
        assert json.loads(capsys.readouterr().out)["candidate_for_preflight"] is None

    # A duplicate name or altered observation cannot replace the approved control.
    assert main([*args, "--workflow-run", f"serial={runs['serial']}"]) == 4
    assert json.loads(capsys.readouterr().out)["candidate_for_preflight"] is None
    path.write_bytes(path.read_bytes() + b" ")
    assert main(args) == 4
    assert json.loads(capsys.readouterr().out)["candidate_for_preflight"] is None


@pytest.mark.parametrize(
    ("answer", "mechanical", "valid"),
    [(None, 0, False), (" ", 0, False), ("", 1, True), ("incorrect", 0, True)],
)
def test_admission_final_answer_presence(answer, mechanical, valid):
    stop = "answer" if answer is not None else "length"
    records = {"subject": {"slot": {"stop": stop, "answer": answer}}}
    profile = {"workflows": [{"variants": [{"subject": {"mechanical": mechanical}}]}]}
    stops, nonblank, ready = _finals(profile, records, "subject")
    assert stops == {stop: 1}
    assert nonblank == int(bool((answer or "").strip()))
    assert ready is valid


def test_reservations_need_every_opening_and_room_for_output(tmp_path):
    plan = read(_plan(tmp_path, 2, scenarios=1)[0])
    model = plan["subject"]
    room = model["context"] - model["output"]
    first, second = [key for key, *_ in cases(plan)]

    def reservations(count):
        rows = {
            first: {"events": [{"reply": {"input_tokens": 1}}]},
            second: {
                "events": [] if count is None else [{"reply": {"input_tokens": count}}]
            },
        }
        return _reservations(plan, {"subject": rows}, "subject")

    # A small observed sibling cannot stand in for a missing or failed opening.
    assert reservations(None) is None
    assert reservations(0) is None
    assert reservations(room + 1) is None
    exact = reservations(room)
    assert exact["max_opening_concurrency"] == 2
    assert exact["worst_opening_tokens"] == model["context"] + 1 + model["output"]


@pytest.mark.parametrize("complete", [False, True])
def test_admission_text_limits_advice_to_fresh_preflight(monkeypatch, capsys, complete):
    # Isolate presentation. The signed synthetic controls cannot qualify as
    # operator measurements, even when their simulated schedules agree.
    diagnostic = {
        "schedule": "qualified" if complete else "insufficient_evidence",
        "observed_peak": 2,
        "requested": 2,
        "turns_at_cap": 2,
        "turns_with_width": 3 if complete else 2,
        "turns_without_width": 0 if complete else 1,
        "sessions_per_arm": 3,
        "reservations": {
            "max_opening_concurrency": 2,
            "frame_cap": 2,
            "active_token_limit": 8192,
        }
        if complete
        else None,
        "withheld": [] if complete else ["schedule_insufficient_evidence"],
    }
    monkeypatch.setattr(
        "examples.workflow_review.admission.recommend", lambda *args: diagnostic
    )
    code = main(["requirements", "observations", "pin", "--workflow-run", "batch=run"])
    text = capsys.readouterr().out
    if complete:
        assert code == 0
        assert "Opening upper bound 2 with 3 sessions" in text
        assert "fresh preflight before any authorized run" in text
        assert "No recommendation" not in text
    else:
        assert code == 1
        assert "1 lacked a width" in text
        assert "Opening upper bound" not in text
        assert "No recommendation (incomplete control coverage)." in text
        assert "fresh preflight" not in text


@pytest.mark.parametrize(("width", "frame"), [(256, 256), (512, 365)])
def test_short_queue_retains_wide_frame_and_token_limits(
    tmp_path, monkeypatch, width, frame
):
    args = _plan(tmp_path, width, scenarios=3)
    _install(monkeypatch, tmp_path)
    expected = workflows.preflight(*args[:2])["deployments"]["subject"]
    for role in ("baseline", "subject"):
        assert workflows.collect(*args, role)["complete"]
    evidence = tmp_path / "evidence"
    workflows.publish(*args, evidence)
    _, plan, records = workflows.verify_records(evidence, args[1])
    bounds = _reservations(plan, records, "subject")
    assert bounds["frame_cap"] == expected["effective_concurrency"] == frame
    assert bounds["max_opening_concurrency"] == expected["max_opening_concurrency"] == 6
    assert bounds["active_token_limit"] == expected["active_token_limit"]
    assert bounds["shortest_opening_tokens_at_cap"] is None
    assert bounds["worst_opening_tokens"] is None
    assert bounds["any_turn_upper_bound"] is None

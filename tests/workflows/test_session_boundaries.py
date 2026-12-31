import copy
import json
import math

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from typer.testing import CliRunner

from examples.workflow_review.generate import fixture, generate, solution
from invarlock.cli.app import app
from invarlock.evidence_pack_integrity import public_key_fingerprint
from invarlock.workflows import (
    collect,
    expectations,
    preflight,
    publish,
    ratings,
    software,
    verify,
)
from invarlock.workflows.analysis import estimate, paired_summary, precision
from invarlock.workflows.contracts import ROLES, digest, encode, read, signed
from invarlock.workflows.grading import grade
from invarlock.workflows.providers import Scripted
from invarlock.workflows.report import report
from invarlock.workflows.sessions import opening


def approve(path, trust, plan):
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))


def run(plan, trust, key, journal, out):
    for role in ROLES:
        collect(plan, trust, key, journal, role)
    return publish(plan, trust, key, journal, out)


def test_margins_and_patterns():
    for margin, count in [(0.05, 3506), (0.03, 9738)]:
        assert precision(count, 2, 0.05) <= margin < precision(count - 1, 2, 0.05)
    assert 1 - 0.05 ** (1 / 144) == pytest.approx(0.02059, abs=0.00001)
    assert math.ceil(math.log(0.05) / math.log(0.99)) == 299
    left = paired_summary([(0, 1), (1, 0)])
    right = paired_summary([(1, 1), (0, 0)])
    assert left["delta"] == right["delta"] == 0
    assert left["losses"] == 1 and not right["losses"]
    assert paired_summary([(0, 1), (0, 1), (1, 0)])["worst_drop"] == -1
    with pytest.raises(ValueError):
        paired_summary([(2, 3)])
    costs = estimate(
        {
            k: {"baseline": 3600, "subject": 3600, "judge": 900}
            for k in ["low", "central", "high"]
        },
        4,
        setup=0,
        switching=0,
        retries=0,
        idle=900,
        storage=2,
        transfer=3,
    )
    assert costs["estimates"]["central"]["total"] == 15


def test_estimate_snapshots_its_inputs_and_separates_expenses():
    from invarlock.engine import workflows

    seconds = {
        tier: {"baseline": 1800, "subject": 900.5, "judge": 0}
        for tier in ("low", "central", "high")
    }
    report = workflows.estimate(
        seconds,
        8.25,
        setup=30,
        switching=60,
        retries=0,
        idle=9.5,
        storage=1,
        transfer=2,
    )
    seconds["central"]["subject"] = 3600
    cost = report["estimates"]["central"]
    assert cost["deployments"]["subject"] == 900.5
    assert cost["seconds"] == 2800
    assert cost["compute"] == pytest.approx(2800 * 8.25 / 3600)
    assert cost["total"] == pytest.approx(cost["compute"] + 3)


def test_estimate_orders_total_duration_across_scenarios():
    seconds = {
        "high": {"baseline": 9, "subject": 2, "judge": 0},
        "low": {"baseline": 3, "subject": 3, "judge": 0},
        "central": {"baseline": 2, "subject": 4, "judge": 1},
    }
    options = {
        "setup": 0,
        "switching": 0,
        "retries": 0,
        "idle": 0,
        "storage": 0,
        "transfer": 0,
    }
    assert estimate(seconds, 1, **options)["estimates"]["central"]["seconds"] == 7
    seconds["central"]["judge"] = 6
    with pytest.raises(ValueError, match="scenario order"):
        estimate(seconds, 1, **options)


@pytest.mark.parametrize("where", ["hourly_rate", "baseline", "retries", "storage"])
@pytest.mark.parametrize(
    "amount", [False, True, "1", None, 10**400, math.inf, math.nan, -0.1]
)
def test_estimate_rejects_invalid_numbers(where, amount):
    times = {"baseline": 1, "subject": 2, "judge": 0}
    rates = {
        "hourly_rate": 0,
        "setup": 0,
        "switching": 0,
        "retries": 0,
        "idle": 0,
        "storage": 0,
        "transfer": 0,
    }
    (times if where in times else rates)[where] = amount
    with pytest.raises(ValueError):
        estimate(dict.fromkeys(("low", "central", "high"), times), **rates)


@pytest.mark.parametrize(
    ("duration", "rate", "storage"),
    [(1e308, 1, 0), (10**308, 1, 0), (1e307, 1e10, 0), (1, 1, 1e308)],
)
def test_estimate_rejects_overflow(duration, rate, storage):
    times = {"baseline": duration, "subject": duration, "judge": 0.0}
    with pytest.raises(ValueError):
        estimate(
            dict.fromkeys(("low", "central", "high"), times),
            rate,
            setup=0,
            switching=0,
            retries=0,
            idle=0,
            storage=storage,
            transfer=storage,
        )


@pytest.mark.parametrize(
    ("kwargs", "outcome", "exit_code"),
    [
        ({}, "pass", 0),
        ({"reject": True}, "regression", 7),
        ({"missing": True}, "insufficient_evidence", 7),
    ],
)
def test_cli_separates_validity_from_policy(tmp_path, kwargs, outcome, exit_code):
    path, trust, key = generate(tmp_path, selection=["intake"], **kwargs)
    cli = CliRunner()

    def invoke(command, *args, code=0):
        result = cli.invoke(app, [command, *map(str, args), "--json"])
        assert result.exit_code == code, result.output
        return json.loads(result.stdout)

    pack = tmp_path / "evidence"
    assert (
        invoke("evaluate", path, "--workflow-trust", trust, "--preflight")["sessions"]
        == 4
    )
    assert (
        invoke(
            "evaluate",
            path,
            "--workflow-trust",
            trust,
            "--signing-key",
            key,
            "--fail-on-policy",
            code=exit_code,
        )["policy_result"]
        == outcome
    )
    data = invoke("verify", pack, "--trust-profile", trust)
    assert (
        data["verified"]
        and data["policy_result"] == outcome
        and data["owner_decision"] is None
    )
    assert (
        invoke(
            "report", pack, "--trust-profile", trust, "--html", tmp_path / "out.html"
        )
        == data
    )
    with pytest.raises(ValueError):
        report(pack, trust, html=pack / "unsafe.html")
    if kwargs.get("missing"):
        assert data["workflows"][0]["counts"]["subject"]["infrastructure_failures"] == 1
        assert "Missing" in (tmp_path / "out.html").read_text()
    next(pack.glob("subject-*.json")).unlink()
    assert not invoke("verify", pack, "--trust-profile", trust, code=4)["verified"]


def test_critical_loss_blocks_net_improvement(tmp_path):
    path, trust, key = generate(
        tmp_path, selection=["intake"], reject=True, scenarios=3
    )
    plan = read(path)
    script = read(tmp_path / "baseline.json")
    for slot in list(script)[2:]:
        script[slot] = ["{}"]
    (tmp_path / "baseline.json").write_bytes(encode(script))
    plan["baseline"]["artifact"] = digest(script)
    plan["workflows"][0]["policy"].update(role="statistical", maximum_width=2, margin=1)
    approve(path, trust, plan)
    profile = run(path, trust, key, tmp_path / "work", tmp_path / "pack")["workflows"][
        0
    ]
    assert profile["variant_results"]["delta"] > 0
    assert (
        len(profile["critical_failures"]) == 1
        and profile["policy_result"] == "regression"
    )


def test_interrupted_turn_restarts_in_fresh_state(tmp_path, monkeypatch):
    path, trust, key = generate(tmp_path, selection=["actions"], batch_size=1)
    work = tmp_path / "saved"
    plan = read(path)
    a, b = plan["workflows"][0]["scenarios"][0]["variants"]
    assert a["initial"] != b["initial"] and opening("", a) == opening("", b)
    original = Scripted.call

    def interrupt(self, sessions, op):
        if len(sessions[0].events) == 2:
            raise InterruptedError
        return original(self, sessions, op)

    with monkeypatch.context() as m:
        m.setattr(Scripted, "call", interrupt)
        with pytest.raises(InterruptedError):
            collect(path, trust, key, work, "baseline")
    assert not collect(path, trust, key, work, "baseline", max_batches=1)["complete"]
    recovered = run(path, trust, key, work, tmp_path / "pack")
    assert recovered["attempts"]["baseline"]["unresolved"] == 1
    control = run(path, trust, key, tmp_path / "control", tmp_path / "original")
    resumed_variants = copy.deepcopy(recovered["workflows"][0]["variants"])
    assert resumed_variants[0]["baseline"]["attempts"] == 2
    resumed_variants[0]["baseline"]["attempts"] = 1
    assert control["workflows"][0]["variants"] == resumed_variants
    for p in (tmp_path / "pack").glob("*-*.json"):
        assert (
            read(p)["body"]["rows"]
            == read(tmp_path / "original" / p.name)["body"]["rows"]
        )
    p = work / "baseline-000000.json"
    p.write_bytes(b"{")
    with pytest.raises(ValueError):
        collect(path, trust, key, work, "baseline")


@pytest.mark.parametrize("absent", [True, False])
def test_reviewers_abstain_and_adjudicate(tmp_path, absent):
    path, trust, key = generate(tmp_path, selection=["synthesis"])
    plan = read(path)
    plan["judge"] = None
    if absent:
        answers = read(tmp_path / "subject.json")
        answers = dict.fromkeys(answers, [None])
        (tmp_path / "subject.json").write_bytes(encode(answers))
        plan["subject"]["artifact"] = digest(answers)
    panel = []
    for i in range(3):
        person = Ed25519PrivateKey.generate()
        panel.append(public_key_fingerprint(person.public_key()))
        (tmp_path / str(i)).write_bytes(
            person.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    plan["workflows"][0]["rating"].update(reviewers=panel[:2], adjudicator=panel[2])
    approve(path, trust, plan)
    work = tmp_path / "work"
    for role in ("baseline", "subject", "mask"):
        collect(path, trust, key, work, role)
    for n, who in enumerate(panel):
        suffix = who[7:] + ".json"
        task = read(tmp_path / ("tasks-" + suffix))
        assert len(task["items"]) == (2 if absent else 4)
        assert all(item["answer"] is not None for item in task["items"].values())
        assert all(
            set(item) == {"question", "answer", "reference", "rubric"}
            for item in task["items"].values()
        )
        ratings.ballot(
            task,
            tmp_path / str(n),
            dict.fromkeys(task["items"], [None, 0, 1][n]),
            tmp_path / ("ballot-" + suffix),
        )
    result = run(path, trust, key, work, tmp_path / "out")
    assert len(result["workflows"][0]["disputed"]) == 2
    assert result["policy_result"] == ("insufficient_evidence" if absent else "pass")
    extra = report(tmp_path / "out", trust, explain=True).pop("explanation")
    for pair in extra["variants"].values():
        votes = pair["subject"]["ratings"]
        assert votes["source"] == "reviewer_ballots"
        assert votes["primary_disagreement"] is None
        if absent:
            assert votes["primary"] == ["missing_answer"] * 2
            assert votes["adjudication"] == "skipped_missing_answer"
        else:
            assert votes["primary"] == ["ballot_abstention", "numeric"]
            assert votes["adjudication"] == "consulted"
            assert votes["adjudicator"] == "numeric"
    with pytest.raises(ValueError):
        ratings.ballot(task, tmp_path / "0", {}, tmp_path / "bad")


@pytest.mark.parametrize("n", [0, 2, 3])
@pytest.mark.parametrize("fault", [0, 1])
@pytest.mark.parametrize("name", ["identification", "repair"])
def test_software_observations(n, fault, name):
    checks = {}
    v, answers = fixture(name, n, fault, checks)
    rule = v["grade"]
    text = answers[-1]

    def replay(answer):
        obs = software.observe(rule, answer, "synthetic", checks)
        outcome = software.replay(rule, answer, "synthetic", obs)
        if obs["after"]:
            obs["after"].append(obs["after"][0])
            with pytest.raises(ValueError):
                software.replay(rule, answer, "synthetic", obs)
        return outcome

    assert replay(text) == (1, "passed")
    assert replay('{"tests":[]}') == (0, "invalid_submission")
    if name == "repair":
        assert (
            replay(
                json.dumps(
                    {"source": solution(rule["language"], True), "reason": "Looks good"}
                )
            )[0]
            == 0
        )
    elif not fault:
        assert (
            replay('{"fault":true,"example":0,"reason":"looks off"}')[1]
            == "false_alarm"
        )


def test_replay_rejects_altered_events_even_with_authorized_signature(tmp_path):
    path, trust, key = generate(tmp_path, selection=["actions"])
    store = tmp_path / "saved"
    collect(path, trust, key, store, "baseline")
    target = store / "baseline-000000.json"
    clean = read(target)["body"]
    signer = serialization.load_pem_private_key(key.read_bytes(), password=None)
    for mutation in ("swapped", "effects", "order", "receipt", "duplicate"):
        body = copy.deepcopy(clean)
        a, b = body["rows"]
        if mutation == "swapped":
            a["events"][0] = b["events"][0]
        if mutation == "effects":
            a["state"]["confirmed"] = "pending"
        if mutation == "order":
            a["events"].reverse()
        if mutation == "receipt":
            body["receipt"]["model"] = digest("other")
        if mutation == "duplicate":
            body["rows"][1] = a
        target.write_bytes(encode(signed(body, signer)))
        with pytest.raises(ValueError):
            collect(path, trust, key, store, "baseline")


@pytest.mark.parametrize("size", [511, 512, 19600])
def test_replay_preserves_answer_bytes_and_typed_metadata(tmp_path, size):
    path, trust, key = generate(tmp_path, selection=["intake"], answer_bytes=size)
    journal = tmp_path / "journal"
    collect(path, trust, key, journal, "baseline")
    shard = journal / "baseline-000000.json"
    original = read(shard)["body"]
    signer = serialization.load_pem_private_key(key.read_bytes(), password=None)
    assert len(original["rows"][0]["answer"].encode()) == size
    for change in ("missing", "answer", "reply", "turn", "invalid"):
        body = copy.deepcopy(original)
        row = body["rows"][0]
        if change == "missing":
            del row["answer"]
        elif change == "answer":
            row["answer"] = row["answer"][:-1] + "\t"
        elif change == "reply":
            row["events"][0]["reply"]["text"] = row["answer"][:-1] + "\t"
        elif change == "turn":
            row["events"][0]["turn"] = False
        else:
            row["invalid"] = 0
        shard.write_bytes(encode(signed(body, signer)))
        with pytest.raises(ValueError, match="session trace"):
            collect(path, trust, key, journal, "baseline")


def test_scale_grouping_and_family(tmp_path):
    plan_path, trust, _ = generate(
        tmp_path, selection=["writing", "synthesis"], group=True, scenarios=24
    )
    plan = read(plan_path)
    stats = preflight(plan_path, trust)
    assert stats["workflows"][0]["independent_units"] == 2
    plan["family"] = 2
    approve(plan_path, trust, plan)
    with pytest.raises(ValueError):
        preflight(plan_path, trust)


def test_grade_numbers_and_sources():
    numeric = {
        "kind": "numeric",
        "operation": "mean",
        "values": [1.25, 1.25],
        "places": 1,
        "unit": "m",
        "tolerance": 0.01,
    }
    assert grade(numeric, '{"value":1.21,"unit":"m"}', {}) == 1
    assert grade(numeric, '{"value":1.21,"unit":"cm"}', {}) == 0
    assert grade(numeric, '{"value":true,"unit":"m"}', {}) == 0
    rule = {
        "kind": "text",
        "max_words": 2,
        "sources": ["A"],
        "required": ["fact"],
        "forbidden": [],
    }
    assert grade(rule, "fact [A]", {}) == 1
    assert not grade(rule, "fact [B]", {})
    state = {
        "kind": "state",
        "goal": {"x": "done"},
        "required_writes": ["x"],
        "answer": "yes",
    }
    assert not grade(
        state, "yes", {"state": state["goal"], "writes": [], "invalid": False}
    )


def test_linked_rescore_replays_only_complete_inputs(tmp_path):
    from invarlock.workflows import rescore, verify_rescore

    path, trust, key = generate(tmp_path, selection=["analysis"])
    bundle = tmp_path / "pack"
    original = run(path, trust, key, tmp_path / "saved", bundle)
    plan = read(path)
    revised = tmp_path / "policy.json"
    plan["workflows"][0]["policy"]["role"] = "statistical"
    revised.write_bytes(encode(plan))
    out = tmp_path / "linked.json"
    result = rescore(bundle, trust, revised, key, out)
    assert result["profile"]["policy_result"] == "insufficient_evidence"
    assert verify_rescore(bundle, trust, revised, out) == result
    assert verify(bundle, trust) == original
    plan["workflows"][0]["scenarios"][0]["variants"][0]["reference"] = "different"
    revised.write_bytes(encode(plan))
    with pytest.raises(ValueError):
        rescore(bundle, trust, revised, key, tmp_path / "bad")


def test_journal_space_and_interrupted_write(tmp_path, monkeypatch):
    from invarlock.workflows import collection

    path, trust, key = generate(tmp_path, selection=["analysis"])
    work = tmp_path / "saved"
    plan = read(path)
    plan["limits"]["journal_bytes"] = 1024
    approve(path, trust, plan)
    with pytest.raises(ValueError, match="capacity"):
        collect(path, trust, key, work, "baseline")
    assert not list(work.iterdir())
    plan["limits"]["journal_bytes"] = 2**20
    approve(path, trust, plan)
    original = collection.atomic_write

    def full(target, payload):
        if target.suffix == ".json":
            raise OSError(28, "fixture full")
        original(target, payload)

    with monkeypatch.context() as m:
        m.setattr(collection, "atomic_write", full)
        with pytest.raises(OSError):
            collect(path, trust, key, work, "baseline")
    assert len(list(work.iterdir())) == 1
    assert (
        collect(path, trust, key, work, "baseline")["attempts"]["baseline"][
            "unresolved"
        ]
        == 1
    )


@pytest.mark.parametrize("mutation", ["extra", "missing", "modified", "interrupted"])
def test_protected_test_identity_and_interruption(mutation):
    checks = {}
    case, replies = fixture("repair", 0, 1, checks)
    rule, answer = case["grade"], replies[-1]
    obs = software.observe(rule, answer, "synthetic", checks)
    if mutation == "interrupted":
        obs["after"][0] = {"status": "interrupted", "value": None}
        assert software.replay(rule, answer, "synthetic", obs) == (
            None,
            "infrastructure",
        )
        obs["before"][0]["value"] = rule["tests"][0][1]
        with pytest.raises(ValueError, match="contradicts pinned starting behavior"):
            software.replay(rule, answer, "synthetic", obs)
        return
    if mutation == "extra":
        rule["tests"].append([10, 11])
    elif mutation == "missing":
        rule["tests"].pop()
    else:
        rule["tests"][0][1] += 1
    with pytest.raises(ValueError, match="binding"):
        software.replay(rule, answer, "synthetic", obs)


@pytest.mark.parametrize("fault", [0, 1])
def test_partial_starting_behavior(fault):
    checks = {}
    case, replies = fixture("repair", 0, fault, checks)
    rule, answer = case["grade"], replies[-1]
    obs = software.observe(rule, answer, "synthetic", checks)
    obs["before"][0] = {"status": "interrupted", "value": None}
    assert software.replay(rule, answer, "synthetic", obs) == (None, "infrastructure")
    obs["before"][1]["value"] += 1
    if fault:
        assert software.replay(rule, answer, "synthetic", obs) == (
            None,
            "infrastructure",
        )
    else:
        with pytest.raises(ValueError, match="contradicts pinned starting behavior"):
            software.replay(rule, answer, "synthetic", obs)


@pytest.mark.manual
def test_isolated_function_checks():
    import os
    import re

    image = os.getenv("INVARLOCK_FUNCTION_IMAGE")
    if not image:
        pytest.skip("requires an approved local function runner image")
    assert re.fullmatch(r"(?:[a-z0-9./_-]+@)?sha256:[0-9a-f]{64}", image)
    for index in (0, 2, 3):
        for task in ("identification", "repair"):
            for fault in (0, 1):
                case, replies = fixture(task, index, fault, {})
                rule, answer = case["grade"], replies[-1]
                obs = software.observe(rule, answer, image, None)
                assert software.replay(rule, answer, image, obs) == (1, "passed")
                if task == "identification" and not fault:
                    wrong = '{"fault":true,"reason":"suspect zero","example":0}'
                    failure = "false_alarm"
                elif task == "repair" and fault:
                    wrong = json.dumps(
                        {
                            "source": solution(rule["language"], False).replace(
                                "x + 1", "1"
                            ),
                            "reason": "fix zero",
                        }
                    )
                    failure = "functional_failure"
                else:
                    continue
                obs = software.observe(rule, wrong, image, None)
                assert software.replay(rule, wrong, image, obs) == (0, failure)
    assert (
        software._run(image, "python", "def solve(x): return x+", 0)["status"]
        == "invalid"
    )
    assert (
        software._run(
            image,
            "python",
            "def solve(x):\n    import time\n    time.sleep(50)\n    return x + 1",
            0,
        )["status"]
        == "interrupted"
    )


def test_worker_pipe_backpressure_and_cutoff():
    import subprocess
    import sys

    from invarlock.workflows.providers import DockerWorker

    client = object.__new__(DockerWorker)
    client.timeout = 5
    # A slow reader must drain a request larger than the OS pipe. The reply
    # also spans multiple reads, then the worker stops mid-frame.
    program = """
import sys,time
time.sleep(0.05)
sys.stdin.buffer.readline()
sys.stdout.write('{"text":"' + 'x'*200000 + '"}\\n')
sys.stdout.flush()
sys.stdin.buffer.readline()
sys.stdout.write('{')
"""
    client.process = subprocess.Popen(
        [sys.executable, "-I", "-c", program],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    try:
        assert len(client.exchange({"data": "x" * 200000})["text"]) == 200000
        with pytest.raises(ValueError, match="stopped"):
            client.exchange({"data": "test"})
    finally:
        client.close(force=False)


def test_isolated_runner_admission_and_output(monkeypatch):
    from types import SimpleNamespace as NS

    with monkeypatch.context() as patch:
        patch.setattr(software, "shutil", NS(which=lambda command: None))
        with pytest.raises(ValueError, match="unavailable"):
            software._run("runner", "python", "", 0)
    image = "runner@" + digest("fixture")
    calls = []
    removals = []

    def launch(argv, **options):
        assert not any(a.startswith(("--mount", "--volume", "--gpus")) for a in argv)
        assert {
            "--network=none",
            "--read-only",
            "--pull=never",
            "--cap-drop=ALL",
            "--user=65532:65532",
        } <= set(argv)
        assert argv[-5:] == [image, "-I", "/runner.py", "python", "0"]
        calls.append(argv)
        return object()

    monkeypatch.setattr(software, "shutil", NS(which=lambda command: "docker"))
    monkeypatch.setattr(
        software,
        "subprocess",
        NS(PIPE=-1, Popen=launch, run=lambda args, **kw: removals.append(args)),
    )
    v, replies = fixture("repair", 0, 1, {})
    rule = v["grade"]
    rule["tests"] = [[0, 1]]
    outcomes = iter(
        [
            (0, b"2"),
            (0, b"1"),
            (42, b""),
            (43, b""),
            (0, b"{}"),
            (1, b""),
            TimeoutError(),
            InterruptedError(),
        ]
    )

    def respond(process, **options):
        assert (
            options["stdout_limit"] == 8192 and b"def solve" in options["input_bytes"]
        )
        item = next(outcomes)
        if isinstance(item, BaseException):
            raise item
        code, out = item
        return code, out, b""

    monkeypatch.setattr(software, "communicate_bounded", respond)
    record = software.observe(rule, replies[-1], image, None)
    assert software.replay(rule, replies[-1], image, record) == (1, "passed")
    assert calls[0] != calls[1]
    for status in ("invalid", "interrupted", "invalid"):
        assert software._run(image, "python", rule["starting"], 0)["status"] == status
    with pytest.raises(ValueError, match="infrastructure"):
        software._run(image, "python", rule["starting"], 0)
    assert (
        software._run(image, "python", rule["starting"], 0)["status"] == "interrupted"
    )
    with pytest.raises(InterruptedError):
        software._run(image, "python", rule["starting"], 0)
    assert len(removals) == 2 and all(x[:3] == ["docker", "rm", "-f"] for x in removals)
    rule["kind"] = "defect"
    for answer in (
        '{"fault":true,"example":null,"reason":"bad"}',
        '{"fault":false,"reason":"clean","example":null}',
    ):
        assert (
            software.replay(
                rule,
                answer,
                image,
                {
                    **record,
                    "submission": digest(answer),
                    "resulting": digest(software.submission(rule, answer)),
                    "after": []
                    if software.submission(rule, answer) is None
                    else record["before"],
                },
            )[0]
            == 0
        )
    assert (
        software.submission(rule, '{"fault":1,"reason":"bad","example":null}') is None
    )


def test_session_limits_and_invalid_tool_effects():
    from invarlock.workflows.sessions import Session

    variant, replies = fixture("actions", 7, 0, {})
    model = {"provider": "vllm_offline", "context": 1024, "output": 8}

    def start(limits):
        return Session(
            "case",
            variant,
            opening("", variant),
            {
                "turns": 4,
                "calls": 3,
                "seconds": 5,
                "generated": 64,
                "bytes": 500,
                **limits,
            },
            model,
        )

    reply = {
        "text": replies[0],
        "input_tokens": 200,
        "output_tokens": 6,
        "rendered": digest("ids"),
        "finish": "stop",
        "elapsed_ms": 5,
    }
    for limits, fields, reason in [
        ({"calls": 0}, {}, "call_limit"),
        ({"turns": 1}, {}, "turn_limit"),
        ({"generated": 10}, {}, "token_limit"),
        ({}, {"elapsed_ms": 5001}, "timeout"),
        ({}, {"finish": "length"}, "length"),
        ({}, {"finish": "cancelled", "output_tokens": 0, "text": ""}, "cancelled"),
    ]:
        session = start(limits)
        session.apply({**reply, **fields})
        assert session.stop == reason and session.answer is None
        with pytest.raises(ValueError):
            session.apply(reply)
    session = start({})
    session.apply({**reply, "text": '{"call":"set","key":"secret","value":"x"}'})
    assert session.invalid and session.state == variant["initial"]


def test_successful_write_still_needs_answer_and_defects_need_evidence(tmp_path):
    path, trust, key = generate(tmp_path, selection=["actions", "identification"])
    plan = read(path)
    answers = read(tmp_path / "subject.json")
    get_target, get_source, write, _ = answers["actions/t0-case0/v0"]
    answers["actions/t0-case0/v0"] = [
        get_source,
        get_target,
        write,
        get_target,
        get_source,
        write,
    ]
    answers["identification/t0-case0/v0"] = [
        '{"reason":"Incorrect result","fault":true,"example":0}'
    ]
    answers["identification/t0-case0/v1"] = [
        '{"reason":"Incorrect result","fault":true,"example":4}'
    ]
    (tmp_path / "subject.json").write_bytes(encode(answers))
    plan["subject"]["artifact"] = digest(answers)
    approve(path, trust, plan)
    profile = run(path, trust, key, tmp_path / "journal", tmp_path / "export")
    action, defect = profile["workflows"]
    failed, extra_read = [v["subject"] for v in action["variants"]]
    assert failed["stop"] == "call_limit" and failed["score"] == 0
    assert extra_read["score"] == 1
    assert [v["subject"]["status"] for v in defect["variants"]] == [
        "false_alarm",
        "missed_defect",
    ]
    assert all(v["baseline"]["score"] == 1 for v in defect["variants"])
    assert action["policy_result"] == defect["policy_result"] == "regression"


def test_unrated_missing_and_advisory_cases(tmp_path):
    path, trust, key = generate(tmp_path, selection=["synthesis", "writing", "actions"])
    plan = read(path)
    answers = read(tmp_path / "subject.json")
    answers["synthesis/t0-case0/v0"] = [None]
    answers["writing/t0-case0/v0"] = ["promise"]
    answers["actions/t0-case0/v0"] = [
        '{"call":"set","key":"requested","value":"0"}',
        "done",
    ]
    (tmp_path / "subject.json").write_bytes(encode(answers))
    plan["subject"]["artifact"] = digest(answers)
    plan["workflows"][1]["policy"].update(
        subject_bound=0.9, role="statistical", maximum_width=2
    )
    plan["workflows"][2]["policy"]["role"] = "descriptive"
    approve(path, trust, plan)
    profile = run(path, trust, key, tmp_path / "journal", tmp_path / "export")
    missing, writing, action = profile["workflows"]
    assert missing["counts"]["subject"]["graded_trials"] == 2
    assert missing["policy_result"] == "insufficient_evidence"
    assert writing["variants"][0]["subject"]["score"] == 0
    assert action["variants"][0]["subject"]["status"] == "invalid_call"
    assert action["policy_result"] == "regression"
    assert profile["policy_result"] == "regression"
    structured = {
        "kind": "structured",
        "expected": {"x": [1, 1], "z": 2},
        "unordered": ["x"],
    }
    assert not grade(structured, '{"x":[1],"z":2}', {})
    assert not grade(structured, '{"x":[1,1],"z":true}', {})


def test_cli_stage_progress_and_text_review(tmp_path):
    path, trust, key = generate(tmp_path, selection=["analysis"])
    cli = CliRunner()
    command = ["evaluate", str(path), "--workflow-trust", str(trust)]
    assert cli.invoke(app, command).exit_code == 2
    assert (
        cli.invoke(
            app, ["evaluate", str(path), "--workflow-stage", "subject"]
        ).exit_code
        == 2
    )
    assert cli.invoke(app, command + ["--preflight"]).exit_code == 0
    for phase in ("baseline", "subject", "publish"):
        result = cli.invoke(
            app, command + ["--signing-key", str(key), "--workflow-stage", phase]
        )
        assert result.exit_code == 0, result.output
    assert "Owner decision pending" in result.output
    pack = tmp_path / "evidence"
    profile = tmp_path / "profile.json"
    report(pack, trust, insights=profile)
    assert read(profile)["verified"]
    with pytest.raises(ValueError):
        verify(pack, trust, receipt=tmp_path / "receipt")


def test_mixed_length_token_admission(tmp_path):
    from invarlock.workflows.providers import run_batch
    from invarlock.workflows.sessions import Session

    model = {"provider": "synthetic", "output": 4, "context": 24, "batch_tokens": 26}
    script = {str(i): ["answer"] for i in range(4)}
    model["artifact"] = digest(script)
    script_path = tmp_path / "replies.json"
    script_path.write_bytes(encode(script))
    generated = []

    class Worker(Scripted):
        def call(self, sessions, op):
            if op == "generate":
                generated.append([s.identifier for s in sessions])
            return super().call(sessions, op)

    sessions = [
        Session(
            str(i),
            {"initial": {}, "tools": {}},
            [{"role": "user", "content": "word " * n}],
            {"generated": 4, "seconds": 1, "bytes": 100},
            model,
        )
        for i, n in enumerate((13, 16, 1, 21))
    ]
    run_batch(Worker(model, script_path), sessions)
    assert generated == [["0", "2"], ["1"]]
    assert [s.stop for s in sessions] == ["answer", "answer", "answer", "context"]
    assert sessions[3].record()["events"][0]["reply"]["input_tokens"] == 23
    assert sessions[3].answer is None

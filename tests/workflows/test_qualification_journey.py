"""Exercise recipient qualification on signed, simulated continuous runs."""

from types import SimpleNamespace

import pytest

from invarlock.engine import workflows
from invarlock.workflows.contracts import digest, encode, read
from invarlock.workflows.providers import DockerWorker
from tests.workflows.test_continuous import install, invoke, setup_plan


def _simulate(monkeypatch, root, change_tokens):
    # Use the real worker protocol, admission scheduler and token commitments.
    # Only rendering, device discovery and the generation engine are simulated.
    scripts = {
        digest(["subject", slot]): iter(replies)
        for slot, replies in read(root / "subject.json").items()
    }
    target = digest(["subject", "actions/t0-case0/v0"])
    pending = {}

    def step(engine, request):
        for job in request["add"]:
            scope = job["scope"]
            text = next(scripts[scope])
            ids = [*text.encode(), 257]
            if change_tokens and scope == target and text == "done":
                # Two token sequences decode to the same final text.
                ids[0] = 256
            pending[job["id"]] = SimpleNamespace(
                text=text, token_ids=ids, finish_reason="stop"
            )

        def emit():
            # Complete out of order so changing the order also changes peers.
            key = next(reversed(engine.active))
            return [
                SimpleNamespace(
                    request_id=key,
                    prompt_token_ids=engine.active.pop(key)["prompt_token_ids"],
                    finished=True,
                    outputs=[pending.pop(key)],
                )
            ]

        engine.emit = emit

    def render(messages):
        # Keep the long opening in the admission budget of the fake tokenizer.
        return [len(word) for m in messages for word in m["content"].split()]

    machines = install(monkeypatch, step, render=render)
    init = DockerWorker.__init__

    def start(self, model, root, preflight, timeout):
        init(self, model, root, preflight, timeout)
        self.receipt["token_evidence"] = model["settings"]["token_evidence"]
        if "engine_step_tokens" in model["settings"]:
            self.receipt["engine_step_tokens"] = model["settings"]["engine_step_tokens"]

    monkeypatch.setattr(DockerWorker, "__init__", start)
    return machines


def _produce(root, monkeypatch, name, change_tokens=False, family=None, step=None):
    path, trust, key = setup_plan(root)
    plan = read(path)
    cap = 1 if name == "serial" else 2
    plan["run_id"] = f"actions-{name}"
    plan["checkpoint_encoding"] = "replies-v1"
    plan["subject"]["batch_size"] = cap
    plan["subject"]["settings"].update(token_evidence="sha256-v1", stop_ids=[257])
    if step is not None:
        plan["subject"]["settings"]["engine_step_tokens"] = step
    if family:
        # Independently named, simulated checkpoints can use different tokenizers.
        model = plan["subject"]
        model.update(
            model=family, revision=digest(family)[7:47], artifact=digest(family)
        )
        model["settings"].update(
            tokenizer=digest([family, "tokenizer"]),
            chat_template=digest([family, "template"]),
        )
    if name == "reorder":
        plan["workflows"][0]["scenarios"].reverse()
    expected = workflows.expectations(plan, read(trust)["signer"])
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expected))
    with monkeypatch.context() as mp:
        machines = _simulate(mp, root, change_tokens)
        cli = ["evaluate", path, "--workflow-trust", trust]
        assert invoke(*cli, "--preflight")["sessions"] == 12
        cli += ["--signing-key", key, "--workflow-stage"]
        assert invoke(*cli, "baseline")["complete"]
        if name == "restart":
            partial = invoke(*cli, "subject", "--max-batches", "3")
            assert not partial["complete"] and partial["records"] == 3
        final = invoke(*cli, "subject")
        assert final["complete"] and final["records"] == 6
        assert final["scheduler"]["peak_requests"] == cap
        assert len(machines) == (2 if name == "restart" else 1)
        profile = invoke(*cli, "publish")
        assert profile == workflows.verify(root / "evidence", trust)
        assert profile["policy_result"] == "pass"
    return {
        "name": name,
        "kind": "reference" if name == "serial" else name,
        "against": {"serial": None, "batch": "serial"}.get(name, "batch"),
        "trust": expected,
        "limits": {
            "subject": {
                "cap": cap,
                "minimum_peak": cap,
                "worker_sessions": [3, 3] if name == "restart" else [6],
                "minimum_cohort_changes": 0 if name in ("serial", "repeat") else 1,
            }
        },
    }


def _panel(
    tmp_path,
    monkeypatch,
    *,
    extended=False,
    change_tokens=False,
    family=None,
    steps=None,
):
    def offline(*args, **kwargs):
        pytest.fail("qualification tried to load a provider")

    names = ["serial", "batch"]
    if extended:
        names.extend(["repeat", "reorder", "restart"])
    specs = [
        _produce(
            tmp_path / n,
            monkeypatch,
            n,
            change_tokens and n == "batch",
            family,
            (steps or {}).get(n),
        )
        for n in names
    ]
    monkeypatch.setattr(DockerWorker, "__init__", offline)
    requirements = tmp_path / "requirements.json"
    requirements.write_bytes(
        encode(
            {
                "format": "invarlock/workflow-qualification-v1",
                "roles": {
                    "subject": {
                        "torch": "fixture",
                        "cuda": "fixture",
                        "memory": 1024,
                        "minimum_sessions": 6,
                        "minimum_multiturn": 6,
                        "minimum_prompt_tokens": 20_000,
                    }
                },
                "runs": specs,
            }
        )
    )
    return requirements, {n: tmp_path / n / "evidence" for n in names}


def _qualify(requirements, runs, status):
    cli = ["verify", requirements]
    for name, evidence in reversed(runs.items()):
        cli += ["--workflow-run", f"{name}={evidence}"]
    if status == "invalid":
        with pytest.raises(ValueError):
            workflows.qualify_schedules(requirements, runs)
        assert invoke(*cli, code=4)["verified"] is False
        return
    result = workflows.qualify_schedules(requirements, runs)
    assert invoke(*cli, code=0 if status == "qualified" else 1) == result
    assert result["requirements"] == digest(read(requirements))
    assert result["verified"] and result["owner_decision"] is None
    assert result["result"] == result["roles"]["subject"]["result"] == status
    return result["roles"]["subject"]


@pytest.mark.parametrize(
    ("batch_step", "status"),
    [(32768, "qualified"), (49152, "invalid"), (None, "invalid")],
)
def test_signed_step_budget_must_match_between_schedules(
    tmp_path, monkeypatch, batch_step, status
):
    # Each pack verifies independently. Concurrency is the only budget that
    # can differ across the two arms in a single schedule qualification.
    requirements, runs = _panel(
        tmp_path, monkeypatch, steps={"serial": 32768, "batch": batch_step}
    )
    _qualify(requirements, runs, status)


def test_qualify_multiturn_schedules(tmp_path, monkeypatch):
    requirements, runs = _panel(tmp_path, monkeypatch, extended=True)
    role = _qualify(requirements, runs, "qualified")
    assert role["runs"]["restart"]["worker_sessions"] == [3, 3]
    assert role["runs"]["serial"]["peak"] == 1
    assert role["runs"]["batch"]["peak"] == 2
    assert role["runs"]["batch"]["order"] != role["runs"]["reorder"]["order"]
    comparisons = role["comparisons"]
    assert set(comparisons) == {"batch", "repeat", "reorder", "restart"}
    for name, result in comparisons.items():
        assert result["sessions"] == 6 and result["comparable_turns"] == 24
        assert (result["changed_cohorts"] > 0) == (name != "repeat")
        assert not result["changed"] and not result["incomplete"]

    # Keep the same authenticated runs but ask for more coverage than observed.
    spec = read(requirements)
    spec["roles"]["subject"]["minimum_prompt_tokens"] = 25_000
    requirements.write_bytes(encode(spec))
    role = _qualify(requirements, runs, "insufficient_evidence")
    assert all(facts["unmet"] == ["opening"] for facts in role["runs"].values())


def test_token_change_blocks_qualification_even_with_identical_grades(
    tmp_path, monkeypatch
):
    requirements, runs = _panel(tmp_path, monkeypatch, change_tokens=True)
    delta = _qualify(requirements, runs, "changed")["comparisons"]["batch"]
    assert delta["changed_tokens"] == delta["changed_sessions"] == 1
    assert (
        delta["changed_text"]
        == delta["changed_scores"]
        == delta["changed_answers"]
        == 0
    )
    assert delta["differences"][0]["first_divergence"] == 3
    assert delta["differences"][0]["changes"] == ["tokens"]


def test_planned_reorder_alone_cannot_satisfy_admission_requirements(
    tmp_path, monkeypatch
):
    from invarlock.workflows import qualification

    requirements, runs = _panel(tmp_path, monkeypatch, extended=True)
    spec = read(requirements)
    reorder = next(s for s in spec["runs"] if s["kind"] == "reorder")
    reorder["limits"]["subject"]["minimum_cohort_changes"] = 25
    requirements.write_bytes(encode(spec))
    facts = qualification.schedule_facts

    # A scheduler may canonicalize both planned orders into one physical order.
    def canonical(run, role):
        return {**facts(run, role), "order": digest("same order")}

    monkeypatch.setattr(qualification, "schedule_facts", canonical)
    role = _qualify(requirements, runs, "insufficient_evidence")
    assert role["runs"]["reorder"]["unmet"] == ["observed_order", "cohort_changes"]
    assert not role["comparisons"]["reorder"]["changed"]


def test_named_runs_and_signed_token_evidence_are_bound(tmp_path, monkeypatch):
    requirements, runs = _panel(tmp_path, monkeypatch)
    _qualify(
        requirements, {"serial": runs["batch"], "batch": runs["serial"]}, "invalid"
    )
    spec = read(requirements)
    spec["roles"]["subject"]["memory"] += 1
    other = tmp_path / "different-device.json"
    other.write_bytes(encode(spec))
    _qualify(other, runs, "invalid")

    page = runs["batch"] / "subject-000000.json"
    record = read(page)
    reply = record["body"]["rows"][0]["replies"][0]
    reply["tokens"]["sha256"] = digest([42, 257])
    page.write_bytes(encode(record))
    _qualify(requirements, runs, "invalid")


def test_qualification_is_portable_but_results_cannot_cross_deployments(
    tmp_path, monkeypatch
):
    panels = []
    for family in ("fixture-decoder-a", "fixture-decoder-b"):
        with monkeypatch.context() as mp:
            policy, runs = _panel(tmp_path / family, mp, family=family)
            _qualify(policy, runs, "qualified")
            panels.append((read(policy), runs))

    # Even approving both signatures and both plans cannot make this a control
    # for scheduling alone. Both panels returned the same scripted answers.
    (left, first), (right, second) = panels
    left["runs"][1] = right["runs"][1]
    mixed = tmp_path / "mixed.json"
    mixed.write_bytes(encode(left))
    _qualify(mixed, {"serial": first["serial"], "batch": second["batch"]}, "invalid")

"""Keep preflight sizing local to each authenticated read."""

import json

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import contracts, storage
from tests.workflows.test_volumes import repin, volumes


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_expanded_reads_warn_before_collection(tmp_path, version):
    from invarlock.workflows import schedule

    path, trust, _ = generate(tmp_path, selection=["intake"], variants=1)
    plan = contracts.read(path)
    plan["format"] = f"invarlock/workflow-plan-{version}"
    plan["limits"].update(turns=33, calls=32, generated=33792, journal_bytes=223008)
    case = plan["workflows"][0]["scenarios"][0]["variants"][0]
    memo = "x" * 7800
    case["initial"] = {"memo": memo}
    case["tools"] = {"read": ["memo"], "write": []}
    repin(path, trust, plan)
    # A permitted sequence exceeds the entire journal even without signatures.
    (job,) = schedule.jobs(plan, "baseline", {})
    session = schedule.session(plan, "baseline", job)
    for reply in ['{"call":"get","key":"memo"}'] * 32 + ["OK"]:
        session.apply(
            {
                "text": reply,
                "finish": "stop",
                "elapsed_ms": 1,
                "input_tokens": sum(
                    2 + len(m["content"].split()) for m in session.messages
                ),
                "output_tokens": 1,
                "rendered": contracts.digest(session.messages),
            }
        )
    retained = session.record()
    schedule.session(plan, "baseline", job).replay(retained)
    old = storage.project(plan)
    assert (
        old["projected_journal_bytes"]
        < old["journal_limit"]
        < len(contracts.encode(retained))
    )
    for inspect in (workflows.storage_requirements, workflows.preflight):
        result = inspect(path, trust)
        assert result["projected_journal_bytes"] == old["projected_journal_bytes"]
        assert "journal budget" in result["storage_warning"]
    assert not (tmp_path / "journal").exists()
    plan["limits"]["journal_bytes"] = 16 * 1024**2
    repin(path, trust, plan)
    assert workflows.storage_requirements(path, trust)["storage_warning"] is None


def test_expanded_page_advisory_uses_checkpoint_width(tmp_path):
    from typer.testing import CliRunner

    from invarlock.cli.app import app

    path, trust, _ = generate(
        tmp_path, selection=["intake"], scenarios=8, variants=1, batch_size=8
    )
    plan = contracts.read(path)
    plan["limits"].update(turns=45, calls=44, generated=46080, bytes=4096)
    value = "\x01" * 8192
    assert 8 * 44 * len(contracts.encode(value)) > contracts.PAGE_LIMIT
    for _, _, _, case in contracts.cases(plan):
        case["initial"] = {"memo": value}
        case["tools"] = {"read": ["memo"], "write": []}
    repin(path, trust, plan)
    command = [
        "evaluate",
        str(path),
        "--workflow-trust",
        str(trust),
        "--workflow-stage",
        "storage",
        "--json",
    ]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.stdout
    assert "page budget" in json.loads(result.stdout)["storage_warning"]
    for side in contracts.SIDES:
        plan[side]["batch_size"] = 1
    repin(path, trust, plan)
    assert workflows.storage_requirements(path, trust)["storage_warning"] is None


def test_escaped_response_space_is_advisory_and_preserves_reservations(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["intake"], variants=1)
    plan = contracts.read(path)
    plan["limits"].update(bytes=4096, journal_bytes=44000)
    repin(path, trust, plan)
    old = storage.project(plan)
    assert 2 * len(contracts.encode("\x01" * 4096)) > old["journal_limit"]
    assert (
        "journal budget"
        in workflows.storage_requirements(path, trust)["storage_warning"]
    )
    plan["limits"]["journal_bytes"] = old["projected_journal_bytes"] - 1
    repin(path, trust, plan)
    assert (
        workflows.storage_requirements(path, trust)["storage_warning"]
        == "check reservations or split the plan"
    )
    plan["checkpoint_encoding"] = "replies-v1"
    plan["limits"]["journal_bytes"] = 128 * 1024
    repin(path, trust, plan)
    assert workflows.storage_requirements(path, trust)["storage_warning"] is None


def test_expanded_preflight_counts_automated_grades_and_package_limit(tmp_path):
    path, trust, _ = generate(tmp_path, selection=["writing"], variants=1)
    plan = contracts.read(path)
    plan["limits"]["journal_bytes"] = 320000
    repin(path, trust, plan)
    # The two deployment rows fit without the four additional judge rows.
    assert 2 * 12 * plan["limits"]["bytes"] < plan["limits"]["journal_bytes"]
    assert (
        "journal budget"
        in workflows.storage_requirements(path, trust)["storage_warning"]
    )

    path, trust, _ = generate(
        tmp_path / "wide", selection=["intake"], scenarios=17, variants=1, batch_size=1
    )
    plan = contracts.read(path)
    plan["limits"].update(bytes=1024**2, journal_bytes=512 * 1024**2)
    repin(path, trust, plan)
    result = workflows.storage_requirements(path, trust)
    assert result["projected_bytes"] < result["package_limit"]
    assert "package budget" in result["storage_warning"]


@pytest.mark.parametrize(
    "inspect", [workflows.storage_requirements, workflows.preflight]
)
def test_projection_uses_one_canonical_plan_size(tmp_path, monkeypatch, inspect):
    path, trust, _ = generate(tmp_path, compact=True, selection=["intake"])
    plan = contracts.read(path)
    plan["packaging"] = volumes()
    repin(path, trust, plan)
    path.write_text(json.dumps(plan, indent=2))
    expected = storage.project(plan)
    assert expected["plan_bytes"] != path.stat().st_size
    calls = []
    encode = contracts.encode

    def track(value, **options):
        if value == plan:
            calls.append(1)
        return encode(value, **options)

    monkeypatch.setattr(contracts, "encode", track)
    monkeypatch.setattr(storage, "encode", track)
    report = inspect(path, trust)
    assert {key: report[key] for key in expected} == expected
    assert len(calls) == 1
    plan["template"] += " edited"
    path.write_bytes(encode(plan))
    with pytest.raises(ValueError, match="inventory mismatch"):
        inspect(path, trust)


@pytest.mark.parametrize("role", ["baseline", "subject"])
def test_collection_uses_the_canonical_size_from_its_own_read(
    tmp_path, monkeypatch, role
):
    path, trust, key = generate(tmp_path, compact=True, selection=["intake"])
    plan = contracts.read(path)
    plan["packaging"] = volumes()
    # The size field contributes its own decimal digits to the plan size.
    for _ in range(3):
        plan["packaging"]["total_bytes"] = storage.project(plan)["projected_bytes"]
    repin(path, trust, plan)
    path.write_text(json.dumps(plan, indent=2))
    assert path.stat().st_size > len(contracts.encode(plan))
    assert storage.project(plan)["projected_bytes"] == plan["packaging"]["total_bytes"]
    calls = []
    encode = contracts.encode

    def track(value, **options):
        if value == plan:
            calls.append(1)
            # Simulate path replacement after the approved bytes were read.
            if len(calls) == 1:
                path.write_text(json.dumps({**plan, "template": "changed"}))
        return encode(value, **options)

    monkeypatch.setattr(contracts, "encode", track)
    monkeypatch.setattr(storage, "encode", track)
    journal = tmp_path / "journal"
    result = workflows.collect(path, trust, key, journal, role)
    assert result["complete"] and result["plan"] == contracts.read(trust)["plan"]
    assert len(calls) == 1
    with pytest.raises(ValueError, match="inventory mismatch"):
        workflows.collect(path, trust, key, journal, role)

    plan["packaging"]["total_bytes"] -= 1
    repin(path, trust, plan)
    with pytest.raises(ValueError, match="insufficient volume reservation"):
        workflows.collect(path, trust, key, tmp_path / "new", role)
    assert not (tmp_path / "new").exists()

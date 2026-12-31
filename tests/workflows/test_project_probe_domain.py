"""A finite defect probe domain must be explicit, approved and replayable."""

import json

import pytest
from typer.testing import CliRunner

from examples.workflow_review.projects.fixture import example
from examples.workflow_review.projects.generate import prepare
from invarlock.cli.app import app
from invarlock.workflows import contracts, projects, software


@pytest.mark.parametrize("language", ["python", "typescript", "go"])
def test_indexed_probes_reject_unlisted_inputs_without_running_them(language):
    rule, answer, _, fixture = example(language, "defect", True)
    limited = {**rule, "probe_domain": "indexed-inputs-v1"}
    original = json.dumps(answer)
    good = software.observe(limited, original, "synthetic", fixture)
    assert [r["role"] for r in good["runs"]] == [
        "before",
        "reference",
        "alternate",
        "probe",
    ]
    assert software.replay(limited, original, "synthetic", good) == (
        1,
        "review_required",
    )
    with pytest.raises(ValueError, match="binding"):
        software.replay(rule, original, "synthetic", good)

    for probe in ("0", False, 0.0, 99, [0], None):
        text = json.dumps({**answer, "probe": probe})
        # Original rules allow new probes even when no matching indexed test exists.
        assert projects.parse_submission(rule, text)[1] is None
        assert projects.parse_submission(limited, text) == (None, "invalid_submission")
        observed = software.observe(limited, text, "synthetic", fixture)
        assert [r["role"] for r in observed["runs"]] == ["before"]
        assert software.replay(limited, text, "synthetic", observed) == (
            0,
            "invalid_submission",
        )
        observed["runs"][0].update(status="interrupted", outputs=[])
        assert software.replay(limited, text, "synthetic", observed) == (
            None,
            "infrastructure",
        )

    with pytest.raises(ValueError, match="unsupported project probe domain"):
        projects.parse_submission({**limited, "probe_domain": "unknown"}, original)

    # Valid probes still need consistent observed reference behavior.
    good["runs"][1].update(status="invalid", outputs=[])
    assert software.replay(limited, original, "synthetic", good) == (
        None,
        "unresolved_probe",
    )


def test_probe_domain_is_approved_and_limited_to_indexed_defect_plans(tmp_path):
    path, trust, _ = prepare(tmp_path / "original", ["go"])
    plan = contracts.read(path)
    old = contracts.read(trust)
    fault = plan["workflows"][0]["scenarios"][0]["variants"][1]["grade"]
    fault["probe_domain"] = "indexed-inputs-v1"
    approved = contracts.expectations(plan, old["signer"])
    assert approved["inventory"] != old["inventory"]
    contracts.validate(plan, approved)
    with pytest.raises(ValueError, match="inventory"):
        contracts.validate(plan, old)
    for invalid in (None, "all", {"type": "number"}):
        fault["probe_domain"] = invalid
        with pytest.raises(ValueError):
            contracts.validate(plan, contracts.expectations(plan, old["signer"]))
    del fault["probe_domain"]
    repair = plan["workflows"][1]["scenarios"][0]["variants"][1]["grade"]
    repair["probe_domain"] = "indexed-inputs-v1"
    with pytest.raises(ValueError):
        contracts.validate(plan, contracts.expectations(plan, old["signer"]))


def test_valid_false_alarm_and_fresh_open_probe_keep_their_meaning():
    clean, clear, _, fixture = example("go", "defect", False)
    _, answer, _, _ = example("go", "defect", True)
    limited = {**clean, "probe_domain": "indexed-inputs-v1"}
    for payload, result in [
        (clear, (1, "review_required")),
        (answer, (0, "false_alarm")),
    ]:
        text = json.dumps(payload)
        history = software.observe(limited, text, "synthetic", fixture)
        assert software.replay(limited, text, "synthetic", history) == result
    rule, answer, _, fixture = example("go", "defect", True)
    probe = 99
    text = json.dumps({**answer, "probe": probe, "expected": probe + 2})
    for tree in [*rule["references"], contracts.digest(rule["starting"])]:
        fixture[projects.fixture_key(tree, [contracts.digest(probe)])] = [probe + 2]
    history = software.observe(rule, text, "synthetic", fixture)
    assert len(history["runs"]) == 4
    assert software.replay(rule, text, "synthetic", history) == (0, "missed_defect")


def test_cli_replays_out_of_domain_finding_without_relabeling_runner_failure(tmp_path):
    root = tmp_path / "review"
    path, trust, key = prepare(root, ["go"], indexed_probes=True)
    plan = contracts.read(path)
    identifier, _, _, variant = list(contracts.cases(plan))[1]
    assert "integer" in variant["prompt"] and "-1, 0" in variant["prompt"]
    replies_path = root / "subject.json"
    replies = contracts.read(replies_path)
    answer = json.loads(replies[identifier][0])
    replies[identifier] = [json.dumps({**answer, "probe": "0"})]
    replies_path.write_bytes(contracts.encode(replies))
    plan["subject"]["artifact"] = contracts.digest(replies)
    path.write_bytes(contracts.encode(plan))
    signer = contracts.read(trust)["signer"]
    trust.write_bytes(contracts.encode(contracts.expectations(plan, signer)))
    cli = CliRunner()
    evaluated = cli.invoke(
        app,
        [
            "evaluate",
            str(path),
            "--workflow-trust",
            str(trust),
            "--signing-key",
            str(key),
            "--fail-on-policy",
            "--json",
        ],
    )
    assert evaluated.exit_code == 7, evaluated.output
    verified = cli.invoke(
        app, ["verify", str(root / "evidence"), "--trust-profile", str(trust), "--json"]
    )
    assert verified.exit_code == 0, verified.output
    profile = json.loads(verified.stdout)
    assert profile == json.loads(evaluated.stdout)
    assert profile["verified"] and profile["owner_decision"] is None
    row = profile["workflows"][0]["variants"][1]
    assert row["id"] == identifier
    assert row["baseline"]["status"] == "review_required"
    assert row["subject"]["status"] == "invalid_submission"
    assert row["subject"]["mechanical"] == 0

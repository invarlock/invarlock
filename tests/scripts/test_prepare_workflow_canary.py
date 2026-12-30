"""An offline canary draft can never grant launch or evidence approval."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from invarlock.workflows.contracts import (
    cases,
    digest,
    encode,
    expectations,
    inventory,
    read,
    sha256_digest,
    validate,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_workflow_canary.py"


def _draft(tmp_path, *options):
    wheel = tmp_path / "fixture.whl"
    wheel.write_bytes(b"local wheel fixture")
    output = tmp_path / "draft"
    p = subprocess.run(
        [sys.executable, "-I", SCRIPT, output, "--wheel", wheel, *options],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == read(output / "requirements.json")
    return wheel, output


def _bind(tmp_path, *options):
    from scripts.prepare_workflow_canary import main

    return main(
        [
            str(tmp_path / "prepared"),
            "--wheel",
            str(tmp_path / "fixture.whl"),
            "--profiles",
            str(tmp_path / "profiles.json"),
            "--collector-fingerprint",
            digest("collector"),
            *options,
        ]
    )


def pins(output):
    profiles = read(output / "profiles.template.json")
    for role in ("baseline", "subject", "judge"):
        model = profiles[role]
        if model is None:
            continue
        model.update(model=role, revision="a" * 40, artifact=digest(role))
        model["settings"].update(
            image="test/offline@" + digest("image"),
            backend="test",
            device="fixture",
            tokenizer=digest("tokenizer"),
            chat_template=digest("template"),
        )
    if profiles["runner"] is not None:
        profiles["runner"] = digest("runner")
    return profiles


@pytest.mark.parametrize(
    "failure",
    [
        "wrong_wheel",
        "mutable_image",
        "simulated_runner",
        "no_judge",
        "not_strict",
        "no_scheduler",
        "simulated_provider",
        "extra",
    ],
)
def test_reject_unbound_or_mixed_runtime(tmp_path, failure):
    _, out = _draft(tmp_path)
    profiles = pins(out)
    settings = profiles["subject"]["settings"]
    if failure == "wrong_wheel":
        settings["wheel"] = digest("other")
    elif failure == "mutable_image":
        settings["image"] = "test:latest"
    elif failure == "simulated_runner":
        profiles["runner"] = "synthetic"
    elif failure == "no_judge":
        profiles["judge"] = None
    elif failure == "not_strict":
        settings["strict"] = False
    elif failure == "no_scheduler":
        del settings["scheduler"]
    elif failure == "simulated_provider":
        profiles["baseline"].update(provider="synthetic", settings=None)
    else:
        profiles["unexpected"] = True
    (tmp_path / "profiles.json").write_bytes(encode(profiles))
    with pytest.raises(SystemExit) as stop:
        _bind(tmp_path)
    assert stop.value.code == 2
    assert not (tmp_path / "prepared").exists()


def test_draft_is_portable_and_unapproved(tmp_path):
    wheel, root = _draft(tmp_path)
    assert {p.name for p in root.iterdir()} == {
        "plan.draft.json",
        "profiles.template.json",
        "requirements.json",
        "inventory.json",
    }
    info = read(root / "requirements.json")
    assert (info["scenarios"], info["pairs"], info["sessions"], info["trials"]) == (
        7,
        14,
        28,
        16,
    )
    assert info["wheel"] == sha256_digest(wheel.read_bytes())
    assert info["status"] == "draft" and not info["launch_authorized"]
    plan = read(root / "plan.draft.json")
    assert "checks_artifact" not in plan
    assert info["inventory"] == inventory(plan)
    assert [item["id"] for item in read(root / "inventory.json")["cases"]] == [
        i for i, *_ in cases(plan)
    ]
    assert max(len(v["prompt"].split()) for *_, v in cases(plan)) == 20899
    assert all(str(tmp_path).encode() not in p.read_bytes() for p in root.iterdir())
    with pytest.raises(ValueError):
        validate(plan, expectations(plan, digest("collector")))


def test_json_contract_is_visible_only_to_object_workflows(tmp_path):
    _, root = _draft(tmp_path)
    plan = read(root / "plan.draft.json")
    for _, _, _, case in cases(plan):
        prompt = case["prompt"]
        if case["grade"]["kind"] in {"structured", "numeric", "defect", "repair"}:
            assert "one raw JSON object" in prompt
            assert "No Markdown, code fences or surrounding text." in prompt
        else:
            assert "raw JSON" not in prompt
    assert plan["run_id"] == "canary-v4"
    assert plan["dataset"] == "synthetic-functions-v4"
    assert (
        "promise"
        in plan["workflows"][3]["scenarios"][0]["variants"][0]["grade"]["negated_only"]
    )


def test_canary_explains_success_and_evidence_without_disclosing_cases(tmp_path):
    _, root = _draft(tmp_path, "--selection", "actions", "identification")
    plan = read(root / "plan.draft.json")
    left, right, clean, faulty = [v for *_, v in cases(plan)]
    assert left["prompt"] == right["prompt"]
    assert left["initial"] != right["initial"]
    for case in (left, right):
        assert case["initial"]["requested"] not in case["prompt"]
        assert '"ok":true' in case["prompt"] and "null" in case["prompt"]
        assert "stop calling tools" in case["prompt"]
    # The only hint that distinguishes the two reviews is the visible code.
    instructions = [
        v["prompt"].replace(v["grade"]["starting"], "") for v in (clean, faulty)
    ]
    assert instructions[0] == instructions[1]
    assert "each branch" in instructions[0]
    assert "expected and actual" in instructions[0]
    assert "zero" not in instructions[0] and "tests" not in instructions[0]


@pytest.mark.parametrize("selection", [[], ["--selection", "actions", "intake"]])
def test_bound_is_valid_without_trust_or_credentials(tmp_path, selection):
    _, root = _draft(tmp_path, *selection)
    profiles = pins(root)
    (tmp_path / "profiles.json").write_bytes(encode(profiles))
    assert _bind(tmp_path, *selection) == 0
    out = tmp_path / "prepared"
    assert {p.name for p in out.iterdir()} == {
        "plan.json",
        "inventory.json",
        "requirements.json",
    }
    plan = read(out / "plan.json")
    info = read(out / "requirements.json")
    assert (
        info["status"] == "awaiting_independent_approval"
        and not info["launch_authorized"]
    )
    assert info["plan"] == digest(plan)
    assert info["sessions"] == (8 if selection else 28)
    assert read(out / "inventory.json") == read(root / "inventory.json")
    assert plan["baseline"]["settings"]["scheduler"] == "continuous-v1"
    assert (
        plan["baseline"]["settings"]["strict"]
        and not plan["baseline"]["settings"]["cache"]
    )
    validate(plan, expectations(plan, digest("collector")))
    with pytest.raises(SystemExit):
        _bind(tmp_path, *selection)


def test_draft_from_importable_entrypoint(tmp_path):
    from scripts.prepare_workflow_canary import main

    wheel = tmp_path / "candidate.whl"
    wheel.write_bytes(b"fixture")
    root = tmp_path / "draft"
    assert main([str(root), "--wheel", str(wheel), "--selection", "analysis"]) == 0
    info = read(root / "requirements.json")
    assert info["sessions"] == 4 and not info["launch_authorized"]
    assert info["roles"] == ["baseline", "subject"] and info["trials"] == 0
    assert not info["function_image_required"]
    with pytest.raises(SystemExit):
        main([str(root), "--wheel", str(wheel), "--selection", "analysis", "analysis"])

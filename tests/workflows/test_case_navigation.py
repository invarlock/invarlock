"""Workflow case selection is a navigation aid for the complete verified review."""

import json

import pytest
from typer.testing import CliRunner

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.cli.app import app
from invarlock.workflows import evidence, report
from invarlock.workflows.contracts import read


@pytest.fixture
def review(tmp_path):
    path, trust, key = generate(
        tmp_path, selection=["intake", "writing"], missing=True, compact=True
    )
    folder = tmp_path / "review"
    command = [
        "evaluate",
        str(path),
        "--workflow-trust",
        str(trust),
        "--signing-key",
        str(key),
        "--output",
        str(folder),
    ]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.stdout
    return folder, trust, workflows.verify(folder, trust), result.stdout


def test_navigation_keeps_full_decision_and_uses_one_replay(
    review, tmp_path, monkeypatch
):
    folder, trust, profile, _ = review
    intake, writing = profile["workflows"]
    first, other = intake["variants"]
    ids = [writing["variants"][1]["id"], first["id"]]
    command = ["report", str(folder), "--trust-profile", str(trust)]
    selected = ["--case-id", ids[0], "--case-id", ids[1]]
    page, data = tmp_path / "view.html", tmp_path / "report.json"
    html = ["--html", str(page), "--insights", str(data)]
    explanation = workflows.render_report(folder, trust, explain=True)
    replay = evidence._verified
    calls = []

    def track(*args):
        calls.append(args)
        return replay(*args)

    monkeypatch.setattr(evidence, "_verified", track)
    cli = CliRunner()
    plain = cli.invoke(app, [*command, *selected, *html])
    assert plain.exit_code == 0, plain.stdout
    assert len(calls) == 1
    view = read(data)
    selection = view.pop("case_selection")
    assert view == profile
    assert selection == {
        "purpose": "navigation_only",
        "case_ids": ids,
        "selected": 2,
        "selected_missing": 1,
        "total": 4,
        "missing": 1,
    }
    assert "Missing" in plain.stdout
    document = page.read_text()
    assert other["id"] in document
    assert document.count("<details open") == 2
    for i, name in enumerate(ids):
        assert f'href="#selected-{i}">{name}</a>' in document
        assert f'id="selected-{i}"><summary>{name}' in document
    detailed = cli.invoke(app, [*command, *selected, "--explain"])
    assert detailed.exit_code == 0 and len(calls) == 2
    for text in (plain.stdout, detailed.stdout):
        assert all(name in text for name in ids)
        assert other["id"] not in text
        assert "HTML and JSON still include all cases" in text
        assert "Owner decision pending" in text
    full = cli.invoke(app, [*command, *selected, "--explain", "--json"])
    assert full.exit_code == 0 and len(calls) == 3
    assert json.loads(full.stdout) == {**explanation, "case_selection": selection}
    assert workflows.render_report(folder, trust, case_ids=tuple(ids)) == {
        **profile,
        "case_selection": selection,
    }
    assert json.loads(cli.invoke(app, [*command, "--json"]).stdout) == profile


def test_selection_rejects_unknown_repeated_or_tampered_evidence(review, tmp_path):
    folder, trust, profile, _ = review
    slot = profile["workflows"][0]["variants"][0]["id"]
    page, data = tmp_path / "review.html", tmp_path / "review.json"
    command = [
        "report",
        str(folder),
        "--trust-profile",
        str(trust),
        "--html",
        str(page),
        "--insights",
        str(data),
        "--json",
    ]
    cli = CliRunner()

    def reject(ids):
        args = [arg for name in ids for arg in ("--case-id", name)]
        result = cli.invoke(app, [*command, *args])
        assert result.exit_code == 4, result.stdout
        assert json.loads(result.stdout)["verified"] is False
        assert "unavailable-marker" not in result.stdout
        assert not page.exists() and not data.exists()

    reject(["unavailable-marker"])
    reject([slot, slot])
    reject([f"unavailable-marker-{i}" for i in range(51)])
    with pytest.raises(ValueError, match="50 unique"):
        workflows.render_report(
            folder, trust, case_ids=tuple(str(i) for i in range(51))
        )
    shard = next(folder.glob("judge-*.json"))
    shard.write_bytes(shard.read_bytes() + b" ")
    reject([slot])


def test_plain_commands_disclose_synthetic_evidence(review):
    folder, trust, _, evaluation = review
    assert "Synthetic measurements" in evaluation
    for command in ("verify", "report"):
        result = CliRunner().invoke(
            app, [command, str(folder), "--trust-profile", str(trust)]
        )
        assert result.exit_code == 0
        assert "Synthetic measurements" in result.stdout


def test_fifty_selected_rows_keep_an_unselected_critical_failure(tmp_path):
    path, trust, key = generate(
        tmp_path, selection=["intake"], scenarios=26, reject=True, compact=True
    )
    folder, journal = tmp_path / "pack", tmp_path / "journal"
    for role in ("baseline", "subject"):
        workflows.collect(path, trust, key, journal, role)
    profile = workflows.publish(path, trust, key, journal, folder)
    group = profile["workflows"][0]
    failed = group["variants"][0]["id"]
    assert failed in group["critical_failures"]
    selected = [v["id"] for v in group["variants"][2:]]
    assert len(selected) == 50
    args = [arg for name in selected for arg in ("--case-id", name)]
    result = CliRunner().invoke(
        app, ["report", str(folder), "--trust-profile", str(trust), *args]
    )
    assert result.exit_code == 0
    assert "Policy regression" in result.stdout and failed in result.stdout
    assert "Critical failures 1" in result.stdout
    assert "Full review 52" in result.stdout


def test_manual_marks_are_distinct_from_test_results():
    manual = {
        "assessment": {"outcome": "manual"},
        "status": "manual",
        "mechanical": 1,
        "score": 0,
    }
    row = {"baseline": manual, "subject": manual}
    workflow = {"rating": {"reviewers": ["one", "two"]}, "variants": [row]}
    notices = list(report.notices({"synthetic": False, "workflows": [workflow]}))
    assert any("no test result" in note for note in notices)
    assert any("Ballot signatures" in note for note in notices)
    pair = {side: {"issues": []} for side in row}
    for line in report.observation_lines(pair, row):
        assert "Grade 0" in line and "eligible for rating" in line
        assert "checks passed" not in line
    manual.update(mechanical=None, score=None)
    assert "no test result" in report.observation_lines(pair, row)[0]
    manual.update(assessment={"outcome": "execute"}, status="execute")
    assert "execution requested" in report.observation_lines(pair, row)[0]

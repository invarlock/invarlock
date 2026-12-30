"""Keep the complete rendering detached from replay-only payloads."""

import gc
from weakref import ref

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import report
from invarlock.workflows.contracts import ROLES, encode


def test_explanation_releases_replay_before_output(tmp_path, monkeypatch):
    path, trust, key = generate(
        tmp_path,
        selection=["actions", "writing"],
        answer_bytes=8192,
        compact=True,
    )
    journal = tmp_path / "journal"
    for role in ROLES:
        assert workflows.collect(path, trust, key, journal, role)["complete"]
    evidence = tmp_path / "evidence"
    workflows.publish(path, trust, key, journal, evidence)
    key.unlink()
    page = tmp_path / "explain.html"
    insights = tmp_path / "explain.json"
    expected = workflows.render_report(evidence, trust, explain=True)
    verify_records = report.verify_records
    write_outputs = report.write_outputs
    refs = []

    class Replay(dict):
        pass

    def observe(*args):
        profile, plan, records = verify_records(*args)
        plan, records = Replay(plan), Replay(records)
        refs.extend((ref(plan), ref(records)))
        return profile, plan, records

    def write(*args):
        gc.collect()
        assert len(refs) == 2 and all(item() is None for item in refs)
        write_outputs(*args)

    monkeypatch.setattr(report, "verify_records", observe)
    monkeypatch.setattr(report, "write_outputs", write)
    profile = workflows.render_report(
        evidence, trust, html=page, insights=insights, explain=True
    )
    assert profile == expected
    assert page.read_bytes() == report.render(expected, evidence, page).encode()
    assert insights.read_bytes() == encode(expected)

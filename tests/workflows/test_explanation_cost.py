"""Keep explanations aligned with verified marks without a second scoring pass."""

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import diagnostics, report
from invarlock.workflows.contracts import ROLES, digest, encode, read


def test_explanation_reuses_exact_trial_results(tmp_path, monkeypatch):
    path, trust, key = generate(tmp_path, selection=["writing"], variants=1)
    plan = read(path)
    script = tmp_path / "judge.json"
    votes = read(script)
    for name in votes:
        if name.endswith("/subject/1"):
            votes[name] = ['{"rating":0.99999999999999999}']
    script.write_bytes(encode(votes))
    plan["judge"]["artifact"] = digest(votes)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal, evidence = tmp_path / "journal", tmp_path / "pack"
    try:
        for role in ROLES:
            workflows.collect(path, trust, key, journal, role)
        workflows.publish(path, trust, key, journal, evidence)
    finally:
        key.unlink()

    def redundant(*args, **kwargs):
        raise AssertionError("rescored a verified trial")

    monkeypatch.setattr(diagnostics, "trial_score", redundant)
    profile = workflows.render_report(evidence, trust, explain=True)
    row = profile["workflows"][0]["variants"][0]
    assert row["subject"]["rating_values"] == [1.0, 1.0]
    pair = profile["explanation"]["variants"][row["id"]]
    assert pair["subject"]["ratings"]["primary_disagreement"] is True
    assert pair["baseline"]["ratings"]["primary_disagreement"] is False
    lines = report.observation_lines(pair, row)
    assert "99999999999999999/100000000000000000" in lines[1]


def test_exact_endpoints_skip_fraction_parsing(monkeypatch):
    def redundant(*args, **kwargs):
        raise AssertionError("parsed an unambiguous endpoint")

    monkeypatch.setattr(report, "Fraction", redundant)
    assert report._value(0.0, "0") == "0"
    assert report._value(1.0, "1") == "1"

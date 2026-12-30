"""Offline workflow HTML preserves the text view without assembling it first."""

import sys

import pytest

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows import report
from invarlock.workflows.contracts import ROLES, encode, read


def test_html_output_matches_text_without_materializing_it(tmp_path, monkeypatch):
    path, trust, key = generate(
        tmp_path, selection=["intake", "writing"], missing=True, compact=True
    )
    plan = read(path)
    plan["workflows"][0]["meaning"] = 'Équipe 東京 🧭 <desk> & "notes"\u202e'
    hidden = "Référence privée 📌"
    plan["workflows"][1]["scenarios"][0]["variants"][1]["reference"] = hidden
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    journal = tmp_path / "journal"
    evidence = tmp_path / "résumé & notes"
    try:
        for role in ROLES:
            workflows.collect(path, trust, key, journal, role)
        workflows.publish(path, trust, key, journal, evidence)
    finally:
        key.unlink()
    # Workflow HTML needs shared formatting and assets only.
    monkeypatch.setitem(sys.modules, "invarlock._report.html", None)
    for explain in (False, True):
        profile = workflows.render_report(evidence, trust, explain=explain)
        folder = tmp_path / "details" if explain else tmp_path
        folder.mkdir(exist_ok=True)
        page = folder / "review.html"
        insights = page.with_suffix(".json")
        expected = report.render(profile, evidence, page)
        # Long scores can make the table wider than a tablet viewport.
        assert (
            '<div class="scroll" tabindex="0" role="region" aria-label="Workflow decisions"><table>'
            in expected
        )
        assert '<th scope="col">Change</th>' in expected
        assert 'data-label="Change"' in expected
        assert "Équipe 東京 🧭 &lt;desk&gt; &amp; &quot;notes&quot;\\u202e" in expected
        assert hidden not in expected and "\u202e" not in expected
        prefix = "../" if explain else ""
        assert f'href="{prefix}r%C3%A9sum%C3%A9%20%26%20notes/' in expected
        with monkeypatch.context() as patch:
            patch.setattr(
                report, "render", lambda *_: pytest.fail("assembled full text")
            )
            report.write_outputs(profile, evidence, page, insights)
        assert page.read_bytes() == expected.encode()
        assert insights.read_bytes() == encode(profile)

    # An encoding error after several complete variants cannot publish a prefix.
    profile["workflows"][-1]["meaning"] = "\ud800"
    failed = tmp_path / "partial.html"
    with pytest.raises(UnicodeEncodeError):
        report.write_outputs(profile, evidence, failed, None)
    assert not failed.exists()

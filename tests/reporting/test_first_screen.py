"""Opening views should give a usable next action for this evidence."""

from pathlib import Path

from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.client_review import build_client_review
from tests._evaluation_support import write_snapshot
from tests.evidence_sets.test_verification import fixture, write
from tests.reporting.test_case_diagnostics import changed_pack
from tests.reporting.test_client_handoff import context

ROOT = Path(__file__).resolve().parents[2]
HOSTED = ROOT / "examples/hosted-service/references/mistral-7b-http/evidence"


def test_lead_and_case_action_precede_detail_in_default_views(tmp_path):
    page = tmp_path / "index.html"
    result = CliRunner().invoke(app, ["report", str(HOSTED), "--html", str(page)])
    assert result.exit_code == 0
    text = " ".join(result.stdout.splitlines()[:20])
    assert "Next step" in text and "punctuation" in text
    assert result.stdout.count("reverses the observed change") == 1
    html = page.read_text()
    assert html.index("reverses the observed change") < html.index(
        '<figure class="boundary '
    )
    assert 'href="#case-shortlist-' in html
    assert "Inspect cases in this report" in html
    assert "Explore cases" not in html
    assert "Copy ID" in html


def test_unsigned_guidance_is_local_across_report_and_package(tmp_path):
    root = tmp_path / "evidence"
    write_snapshot(root, changed_pack())
    page, md = tmp_path / "report.html", tmp_path / "report.md"
    result = CliRunner().invoke(
        app, ["report", str(root), "--html", str(page), "--markdown", str(md)]
    )
    assert result.exit_code == 0, result.output
    first = " ".join(result.stdout.splitlines()[:18])
    assert (
        "Unsigned local evidence" in first
        and "Next step" in first
        and "6 of 6" in first
    )
    for output in (result.stdout, page.read_text(), md.read_text()):
        assert "Verify independently if" not in output
        assert "Use invarlock verify" not in output
        assert "--signing-key" in output
    package = tmp_path / "handoff"
    build_client_review(root, context_path=context(tmp_path), output=package)
    for ext in ("html", "md"):
        guide = (package / f"verification.{ext}").read_text()
        assert "Unsigned" in guide and "--signing-key" in guide
        assert "invarlock verify ./evidence" not in guide
    assert "Unsigned" in (package / "brief.html").read_text()


def test_signed_handoff_retains_verification_and_consistent_navigation(tmp_path):
    package = tmp_path / "handoff"
    build_client_review(HOSTED, context_path=context(tmp_path), output=package)
    guide = (package / "verification.html").read_text()
    assert "invarlock verify ./evidence" in guide and "Copy command" in guide
    for name in (
        "technical-report",
        "verification",
        "policy",
        "brief",
        "changes",
        "review",
    ):
        page = (package / f"{name}.html").read_text()
        assert f'href="{name}.html" aria-current="page"' in page
        assert 'href="#top"' in page


def test_unsigned_component_prevents_verification_instructions_for_whole_set(tmp_path):
    import json

    from invarlock.captured_contracts import sha

    root, _ = fixture(tmp_path)
    envelope = root / "judge/envelope.json"
    value = json.loads(envelope.read_text())
    value.update(signer=None, signature=None)
    write(envelope, value)
    index = json.loads((root / "evidence-set.json").read_text())
    index["members"]["judge"]["statement_sha256"] = sha(envelope.read_bytes())
    write(root / "evidence-set.json", index)
    result = CliRunner().invoke(app, ["report", str(root)])
    assert result.exit_code == 0, result.output
    assert (
        "Unsigned local evidence" in result.stdout and "--signing-key" in result.stdout
    )
    package = tmp_path / "combined"
    build_client_review(root, context_path=context(tmp_path), output=package)
    for guide in ("verification.html", "verification.md"):
        text = (package / guide).read_text()
        assert "Every component" in text and "invarlock verify ./evidence" not in text
    assert "Signed manifest verified" in (package / "technical-report.html").read_text()
    assert (
        package / "evidence/judge/envelope.json"
    ).read_bytes() == envelope.read_bytes()

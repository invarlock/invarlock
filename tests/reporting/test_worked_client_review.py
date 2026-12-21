"""Complete worked scenarios preserve the source pack and exported commentary."""

import hashlib
import json
import os
import re
import runpy
import subprocess
from html import unescape
from pathlib import Path
from typing import Any, NamedTuple
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/client-review"


class _Pages(NamedTuple):
    brief: str
    review: str
    technical: str


def _read_pages(directory: Path, suffix: str) -> _Pages:
    return _Pages(
        (directory / f"brief.{suffix}").read_text(),
        (directory / f"review.{suffix}").read_text(),
        (directory / f"technical-report.{suffix}").read_text(),
    )


def _assert_original_files(
    source: Path, destination: Path, inventory: dict[str, str]
) -> None:
    originals = [p for p in (source / "evidence").rglob("*") if p.is_file()]
    assert originals
    for original in originals:
        relative = original.relative_to(source)
        data = original.read_bytes()
        assert (destination / relative).read_bytes() == data
        assert inventory[str(relative)] == hashlib.sha256(data).hexdigest()

    with ZipFile(destination.parent / f"{destination.name}.zip") as archive:
        for member, expected in inventory.items():
            assert hashlib.sha256(archive.read(member)).hexdigest() == expected
        for page in ("review", "brief", "technical-report"):
            for suffix in ("html", "md"):
                member = f"{page}.{suffix}"
                assert archive.read(member) == (destination / member).read_bytes(), (
                    member
                )


def _assert_decision_text(
    pages: _Pages, scenario: dict[str, Any], *, adverse: bool
) -> None:
    brief, review, technical = pages
    for page in (brief, review):
        assert scenario["label"] in page
        assert scenario["byline"] in page
        assert scenario["next_action"] in page
        text = unescape(page)
        for _, value in scenario["summary"]:
            assert value in text
    assert scenario["decision"] in review
    assert "Decision owner and recommendation: Not supplied" not in review
    assert "Organizational approval: Not recorded by this report" not in review
    assert "evidence/reports/evaluation.report.json#/metrics/0" in review
    for report in pages:
        text = unescape(report)
        assert scenario["intended_use"] in text
        assert scenario["decision_state"] + ". Authored statement" in report
        assert scenario["excluded_uses"] in text
        assert scenario["decision_conditions"] in text
        if adverse:
            assert "Outside limit" in report and "4.806 pp" in report
        else:
            assert "Inside limit" in report and "0.5562 pp" in report
    assert "13 matches gained and 9 lost" not in technical
    if adverse:
        assert "400 unchanged" not in technical
        assert "400 paired likelihoods" in technical


def _assert_html_layout(pages: _Pages, *, adverse: bool) -> None:
    html_brief, full, appendix = pages
    assert "<summary>Test record and decision checks</summary>" in full
    assert ('<details class="support print-open" open>' in full) == adverse
    assert "<summary>Baseline and candidate identities</summary>" in appendix
    assert appendix.count('id="decision-checks"') == 1
    assert appendix.index('href="#decision-checks"') < appendix.index(
        'id="decision-checks"'
    )
    for page in (full, html_brief):
        assert page.count('class="action"') == 1
        assert (
            page.index("<h1>")
            < page.index('class="action"')
            < page.index('class="recipient"')
            < page.index('aria-label="Recorded policy result"')
            < page.index("Owner scope")
        )
    assert "<summary>Compare recorded fields and changes</summary>" in appendix
    if adverse:
        for page in (full, appendix):
            assert page.index('<th scope="row">Maximum NLL ratio') < page.index(
                "<summary>Passed checks (3)</summary>"
            )
    else:
        assert "<summary>Passed checks (4)</summary>" in appendix
        assert "<summary>Passed checks" not in full


def _assert_hosted_changes(pages: _Pages, brief_md: str) -> None:
    html_brief, full, appendix = pages
    for result in (html_brief, full, appendix, brief_md):
        assert "reverses the observed change from +4 to -14" in result
        assert "11 of 13 gains" in result and "Latency" in result
    assert 'href="technical-report.html#case-review"' in html_brief
    assert 'id="case-review"' in appendix
    assert "<summary>9 matches lost</summary>" in html_brief
    assert "<summary>13 matches gained</summary>" in html_brief
    assert "lambada-openai-0671" in html_brief and "lambada-openai-0379" in html_brief
    assert "ultrasound" not in html_brief


def _assert_evidence_links(destination: Path, scenario: dict[str, Any]) -> None:
    links = re.findall(
        r"((?:evidence/|verification\.)[\w/.-]+\.json)#(/[^\s.]+)",
        json.dumps(scenario),
    )
    assert links
    for path, pointer in links:
        node = json.loads((destination / path).read_text())
        for key in pointer.rstrip('"').split("/")[1:]:
            node = node[int(key)] if isinstance(node, list) else node[key]


def test_worked_examples_keep_original_evidence_and_populate_the_review(
    tmp_path: Path,
) -> None:
    build = runpy.run_path(str(EXAMPLE / "build.py"))["build"]
    output = tmp_path / "worked"
    inventories = build(output)
    scenarios = json.loads((EXAMPLE / "scenarios.json").read_text())
    index = (output / "index.html").read_text()
    assert {"hosted-pass", "likelihood-adverse"} <= scenarios.keys()
    for name, scenario in scenarios.items():
        destination = output / name
        assert scenario["byline"] == "Release manager"
        assert scenario["label"] in index
        assert "release manager" in scenario["next_action"]
        assert "Authorship" not in dict(scenario["basis"])
        for filename in ("review-context.json", "authored-scenario.json"):
            context = json.loads((destination / filename).read_text())
            assert context["byline"] == scenario["byline"]
            assert context["label"] == scenario["label"]
        _assert_original_files(
            ROOT / scenario["reference"], destination, inventories[name]
        )
        _assert_evidence_links(destination, scenario)

        html = _read_pages(destination, "html")
        markdown = _read_pages(destination, "md")
        adverse = name == "likelihood-adverse"
        for pages in (html, markdown):
            _assert_decision_text(pages, scenario, adverse=adverse)
        _assert_html_layout(html, adverse=adverse)
        brief_md = markdown.brief
        assert (
            brief_md.index(scenario["decision"])
            < brief_md.index(scenario["next_action"])
            < brief_md.index("Recorded policy result")
            < brief_md.index("Recipient verification")
            < brief_md.index("## Results at a glance")
        )
        assert brief_md.count(scenario["next_action"]) == 1
        assert brief_md.count(scenario["decision"]) == 1
        if name == "hosted-pass":
            _assert_hosted_changes(html, brief_md)
        else:
            assert "matches lost" not in html.brief
    with pytest.raises(FileExistsError):
        build(output)


def test_worked_case_illustrations_match_retained_outputs_and_selection_rule():
    scenario = json.loads((EXAMPLE / "scenarios.json").read_text())["hosted-pass"]
    root = ROOT / scenario["reference"] / "evidence/records"
    baseline = json.loads((root / "baseline.json").read_text())["records"]
    candidate = json.loads((root / "subject.json").read_text())["records"]
    assert [row["id"] for row in baseline] == [row["id"] for row in candidate]
    pairs = [
        (b["output"] == b["expected"], c["output"] == c["expected"])
        for b, c in zip(baseline, candidate, strict=True)
    ]
    assert len(pairs) == 400
    assert sum(b for b, _ in pairs) == 20
    assert sum(c for _, c in pairs) == 24
    assert pairs.count((False, True)) == 13
    assert pairs.count((True, False)) == 9
    assert pairs.count((True, True)) == 11
    assert pairs.count((False, False)) == 367
    assert "13 matches gained and 9 lost" in scenario["summary"][1][1]
    for index, expected, old, new, outcome in (
        (34, "ultrasound", "ultrasound.", "ultrasound", (False, True)),
        (56, "Hank", "Hank", "a", (True, False)),
    ):
        assert pairs.index(outcome) == index
        assert baseline[index]["expected"] == candidate[index]["expected"] == expected
        assert baseline[index]["output"] == old and candidate[index]["output"] == new
        illustration = next(
            value for _, value in scenario["basis"] if f"#/records/{index}" in value
        )
        assert baseline[index]["id"] in illustration
        for word in (expected, old, new):
            assert f"“{word}”" in illustration


@pytest.mark.manual
@pytest.mark.parametrize("name", ["likelihood-adverse", "hosted-pass"])
@pytest.mark.parametrize("paper", ["A4", "Letter"])
def test_worked_review_context_survives_actual_print(tmp_path, name, paper):
    module = os.environ.get("INVARLOCK_REPORT_PLAYWRIGHT_MODULE")
    pdf_python = os.environ.get("INVARLOCK_REPORT_PDF_PYTHON")
    if not module or not pdf_python:
        pytest.skip("Set the report browser and PDF reader paths for this check")
    build = runpy.run_path(str(EXAMPLE / "build.py"))["build"]
    output = tmp_path / "worked"
    build(output)
    root = output / name
    pdf = root / "review.pdf"
    subprocess.run(
        ["node", str(EXAMPLE / "print.cjs"), module, str(root), paper],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    for filename in (pdf, root / "brief.pdf"):
        subprocess.run(
            [
                pdf_python,
                "-c",
                "from pypdf import PdfReader; import sys; doc = PdfReader(sys.argv[1]); "
                "assert doc.trailer['/Root']['/StructTreeRoot']; assert doc.outline",
                str(filename),
            ],
            check=True,
            timeout=30,
        )
    result = subprocess.run(
        [
            pdf_python,
            "-c",
            "from pypdf import PdfReader; import json,sys; print(json.dumps([p.extract_text() for p in PdfReader(sys.argv[1]).pages]))",
            str(pdf),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    pages = json.loads(result.stdout)
    scenario = json.loads((root / "authored-scenario.json").read_text())

    def compact(text):
        return re.sub(r"\s+", "", text).casefold()

    assert compact(scenario["decision"]) in compact(pages[0])
    body = compact(
        " ".join(
            re.sub(r"Page \d+ of \d+|InvarLock · Model change review", "", page)
            for page in pages
        )
    )
    values = [
        scenario[key]
        for key in ("label", "byline", "recommendation", "decision", "next_action")
    ]
    values.extend(
        value
        for _, value in scenario["context"] + scenario["basis"] + scenario["summary"]
    )
    for value in values:
        assert compact(value) in body, value
    assert "Decisionownerandrecommendation:Notsupplied".casefold() not in body

    brief_result = subprocess.run(
        [
            pdf_python,
            "-c",
            "from pypdf import PdfReader; import json,sys; print(json.dumps([p.extract_text() for p in PdfReader(sys.argv[1]).pages]))",
            str(root / "brief.pdf"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    brief_pages = json.loads(brief_result.stdout)
    assert len(brief_pages) == 1
    assert "recipient verification" in brief_pages[0].casefold()
    assert compact(scenario["decision"]) in compact(brief_pages[0])
    gap = "4.806 pp" if name == "likelihood-adverse" else "0.5562 pp"
    assert compact(gap) in compact(" ".join(brief_pages))
    for field in ("intended_use", "excluded_uses", "decision_conditions"):
        assert compact(scenario[field]) in body
        assert compact(scenario[field]) in compact(" ".join(brief_pages))
    brief_text = compact(" ".join(brief_pages))
    for _, value in scenario["summary"]:
        assert compact(value) in brief_text
    for value in (
        scenario["decision"],
        scenario["next_action"],
        "Recorded policy result",
        "Not performed for this recipient",
        "Decision rationale",
        "Use the companion package",
        "Evidence statement",
        "Report snapshot",
    ):
        assert compact(value) in brief_text
    for value in (
        "In plain language",
        "Summary by the review author",
        "See result 1:",
        "Navigation labels",
        "Verify this package",
    ):
        assert compact(value) not in brief_text
        assert compact(value) not in body
    manifest = json.loads((root / "package-manifest.json").read_text())
    for field in ("evidence_statement_sha256", "snapshot_sha256"):
        assert compact(manifest[field]) in brief_text
        assert compact(manifest[field]) in body
    assert compact("Test record") in body
    assert compact("Complete paired results") in body
    assert compact("Interval width") in body
    assert compact("Review basis") in body

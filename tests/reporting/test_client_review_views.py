"""Reader-specific review pages preserve scoring, recipient status and privacy."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from typer.testing import CliRunner

from invarlock.cli.app import app
from invarlock.client_review import build_client_review

ROOT = Path(__file__).resolve().parents[2]
HOSTED = ROOT / "examples/hosted-service/references/mistral-7b-http"
CONTEXT = ROOT / "examples/client-review/context.example.json"


@pytest.mark.parametrize("with_changes", [False, True])
def test_every_review_page_keeps_the_same_navigation_and_current_page(
    tmp_path, with_changes
):
    ref = (
        HOSTED
        if with_changes
        else ROOT / "examples/captured-results/references/mistral-7b-likelihood"
    )
    out = tmp_path / "review"
    build_client_review(ref / "evidence", output=out, context_path=CONTEXT)
    pages = [
        ("brief", "Release decision"),
        ("policy", "Policy check"),
        ("verification", "Verification"),
        ("review", "Full review"),
        ("technical-report", "Technical appendix"),
    ]
    if with_changes:
        pages.insert(1, ("changes", "Changed answers"))
    for current, _ in pages:
        page = (out / f"{current}.html").read_text()
        nav = page.split('aria-label="Review views">', 1)[1].split("</nav>", 1)[0]
        expected = []
        for target, label in pages:
            active = ' aria-current="page"' if current == target else ""
            expected.append(f'<a href="{target}.html"{active}>{label}</a>')
        assert nav == "".join(expected)
    assert "<dt>Candidate</dt>" in (out / "technical-report.html").read_text()
    assert "| Baseline | Candidate |" in (out / "technical-report.md").read_text()


@pytest.mark.parametrize("reveal", [False, True])
def test_scored_answers_require_an_explicit_package_option(tmp_path, reveal):
    out = tmp_path / "review"
    result = CliRunner().invoke(
        app,
        [
            "report",
            str(HOSTED / "evidence"),
            "--package",
            str(out),
            "--review-context",
            str(CONTEXT),
            *(["--include-scored-answers"] if reveal else []),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["recipient_verification"] == "not_performed"
    with ZipFile(out / "handoff.zip") as archive:
        for name in ("brief", "changes", "policy", "verification"):
            page = archive.read(name + ".html").decode()
            assert f'href="{name}.html" aria-current="page"' in page
            assert "default-src 'none'" in page and "<script" not in page
            assert ("ultrasound" in page) == (reveal and name == "changes")
    brief = (out / "brief.html").read_text()
    assert "missed 376 of 400" in brief
    assert "No minimum accuracy required" in brief
    assert '<figure class="case-grid">' not in brief
    changes = (out / "changes.html").read_text()
    assert "11 of 13 gains" in changes
    assert changes.count('type="radio"') == 4
    assert changes.count('class="case-id"') == 22
    assert "lambada-openai-4108" in changes
    assert ("ultrasound<mark>.</mark>" in changes) == reveal
    assert ("Scored text omitted" in changes) != reveal
    policy = (out / "policy.html").read_text()
    assert "0.5562 pp" in policy and "-1.444" in policy and "+3.526" in policy
    assert 'href="technical-report.html#metric-result-1"' in policy
    assert "An improvement remains uncertain" in policy
    guide = (out / "verification.html").read_text()
    assert "No historical receipt supplied" in guide
    assert "Not performed for this recipient" in guide
    assert "The policy was not replayed" in guide


def test_failed_likelihood_has_no_invented_answers(tmp_path):
    ref = ROOT / "examples/captured-results/references/mistral-7b-likelihood"
    out = tmp_path / "review"
    build_client_review(
        ref / "evidence",
        output=out,
        context_path=CONTEXT,
        retained_receipt=ref / "verification.receipt.json",
    )
    assert not (out / "changes.html").exists()
    policy = (out / "policy.html").read_text()
    assert "changes.html" not in policy
    assert "Maximum NLL ratio" in policy and "Outside limit" in policy
    assert "4.806 pp" in policy and "Policy not met" in policy
    for name in ("brief", "review", "policy"):
        page = (out / f"{name}.html").read_text()
        chart = page.split('class="plot outside"', 1)[1].split("</article>", 1)[0]
        assert 'aria-label="Maximum NLL ratio"' in chart
        assert "Upper bound on loss change +9.806%" in chart
        assert "Maximum +5%" in chart and "Outside limit 4.806 pp" in chart
    guide = (out / "verification.html").read_text()
    assert "unverified attachment" in guide and "Policy not met" in guide


def test_empty_one_sided_and_long_answers_keep_the_recorded_counts():
    from dataclasses import replace

    from invarlock.client_review import _view
    from invarlock.client_review_answers import answer_matrix
    from invarlock.report_cases import with_match_changes

    view, _, _ = _view(HOSTED / "evidence")
    metric = replace(view.metrics[0], match_changes=None)
    view = replace(view, metrics=(metric,))
    rows = [
        {"id": f"<row{i:02}>", "expected": "<word>", "output": "<word>"}
        for i in range(25)
    ]
    outputs = ["", "<script>", "hidden" * 30] + ["other"] * 22
    inputs = {
        "baseline": {"records": rows},
        "subject": {
            "records": [
                dict(row, output=t) for row, t in zip(rows, outputs, strict=True)
            ]
        },
        "policy": {"metrics": [{"name": metric.name, "kind": "exact_match"}]},
        "report": {
            "metrics": [
                {
                    "name": metric.name,
                    "slice": "overall",
                    "missing_ids": [],
                    "count": len(rows),
                    "aggregation": "mean",
                    "baseline_mean": 1,
                    "subject_mean": 0,
                }
            ]
        },
    }

    def page():
        changes = (
            with_match_changes(view, inputs, include_scored_answers=True)
            .metrics[0]
            .match_changes
        )
        assert changes and changes.lost + changes.gained == len(rows)
        return answer_matrix(changes)

    result = page()
    assert "First 20 of 25 cases" in result
    assert "25 of 25 losses" in result
    assert result.count('type="radio"') == 1 and 'id="wl"' in result
    assert "<script>" not in result and "&lt;script&gt;" in result
    assert "&lt;row00&gt;" in result and "<row00>" not in result
    assert "<bdi></bdi>" in result and "Scored text omitted for length" in result
    assert "hidden" not in result
    inputs["subject"]["records"][0]["output"] = "<word>?”"
    assert "24 of 25 losses" in page()

    inputs["subject"]["records"][0]["output"] = ""
    inputs["baseline"], inputs["subject"] = inputs["subject"], inputs["baseline"]
    inputs["report"]["metrics"][0].update(baseline_mean=0, subject_mean=1)
    gained = page()
    assert "Which answers changed match status?" in gained
    assert 'aria-controls="rows-wg" checked>' in gained


def test_policy_view_preserves_order_scope_and_unavailable_results():
    from dataclasses import replace

    from invarlock.client_review import _view
    from invarlock.client_review_presentation import policy_page

    view, _, _ = _view(HOSTED / "evidence")
    metric = view.metrics[0]
    unavailable = replace(
        metric,
        interval=None,
        decision="unavailable",
        explanation="<missing>",
        checks=(),
    )
    page = policy_page(
        replace(
            view,
            decision="fail",
            metrics=(metric, replace(unavailable, required=False), unavailable),
        )
    )
    assert (
        page.index("#metric-result-3")
        < page.index("#metric-result-2")
        < page.index("#metric-result-1")
    )
    assert "&lt;missing&gt;" in page and "<missing>" not in page
    assert "No metric results supplied" in policy_page(replace(view, metrics=()))


def test_answer_flag_cannot_publish_in_standalone_mode():
    result = CliRunner().invoke(
        app, ["report", str(HOSTED / "evidence"), "--include-scored-answers"]
    )
    assert result.exit_code == 2 and "--package" in result.output


@pytest.mark.parametrize("reveal", [False, True])
def test_sharing_warning_follows_the_evidence_not_the_answer_display(tmp_path, reveal):
    result = CliRunner().invoke(
        app,
        [
            "report",
            str(HOSTED / "evidence"),
            "--package",
            str(tmp_path / "handoff"),
            "--review-context",
            str(CONTEXT),
            *(["--include-scored-answers"] if reveal else []),
        ],
    )
    assert result.exit_code == 0, result.output
    with ZipFile(tmp_path / "handoff/handoff.zip") as z:
        assert b"ultrasound" in z.read("evidence/records/subject.json")
        assert (b"ultrasound" in z.read("changes.html")) == reveal
        for text in (result.output, z.read("README.txt").decode()):
            message = " ".join(text.split())
            assert "handoff.zip contains the original evidence" in message
            assert "authorized recipients" in message


@pytest.mark.parametrize(
    "decision,gains,punctuation,other,selected,finding",
    [
        ("regression", 13, 13, 7, "pl", "13 of 20 losses"),
        ("regression", 13, 2, 18, "wl", "18 of 20 losses"),
        ("regression", 3, 0, 1, "wl", "The candidate lost one match."),
        (
            "regression",
            1,
            1,
            0,
            "pl",
            "Only punctuation changed in the one lost match.",
        ),
        ("regression", 1, 1, 1, "pl", "1 of 2 losses"),
        ("regression", 1, 0, 0, "pg", "1 of 1 gain"),
        ("pass", 13, 2, 7, "pg", "13 of 13 gains"),
        ("pass", 1, 0, 2, "wl", "2 of 2 losses"),
    ],
)
def test_changed_answers_focus_on_relevant_examples(
    decision, gains, punctuation, other, selected, finding
):
    from dataclasses import replace

    from invarlock.client_review import _view
    from invarlock.client_review_presentation import answer_page
    from invarlock.report_presentation import AnswerGroup, MatchChanges

    view, _, _ = _view(HOSTED / "evidence")
    changes = MatchChanges(
        lost=punctuation + other,
        gained=gains,
        both_matched=10,
        both_missed=30,
        groups=(
            AnswerGroup(True, True, gains, (("gain", None),)),
            AnswerGroup(False, True, punctuation, (("punct", None),)),
            AnswerGroup(True, False, 0, ()),
            AnswerGroup(False, False, other, (("other", None),)),
        ),
    )
    metric = replace(view.metrics[0], decision=decision, match_changes=changes)
    unrelated = replace(metric, name="other", decision="regression", match_changes=None)
    html = answer_page(
        replace(view, decision="regression", metrics=(unrelated, metric)), changes
    )
    assert finding in html.split("<h1>")[1].split("</h1>")[0]
    assert html.count(" checked>") == 1
    assert f'aria-controls="rows-{selected}" checked>' in html
    panel = html.split(f'id="rows-{selected}"')[1].split("</div>")[0]
    assert {"pg": "gain", "pl": "punct", "wl": "other"}[selected] in panel

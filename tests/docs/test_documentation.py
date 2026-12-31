from __future__ import annotations

import ast
import builtins
import json
import re
import shlex
import subprocess
import symtable
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import jsonschema
import markdown
import yaml
from markdown_it import MarkdownIt

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DOCS = (
    "README.md",
    "docs/README.md",
    "docs/user-guide/getting-started.md",
    "docs/reference/cli.md",
    "docs/reference/architecture.md",
)
JOURNEY_COMMANDS = (
    "invarlock evaluate",
    "invarlock verify",
    "invarlock report",
)
AUXILIARY_DOCS = (
    "SUPPORT.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    ".github/WORKFLOWS.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
    "examples/README.md",
    "public_evidence/README.md",
    "requirements/README.md",
    "scripts/README.md",
    "tests/README.md",
)
EXPECTED_DOC_PAGES = {
    "README.md",
    "assurance/acceptance-checklist.md",
    "assurance/assurance-case.md",
    "assurance/decision-semantics.md",
    "assurance/glossary.md",
    "assurance/pairing-and-replay.md",
    "assurance/reproducibility.md",
    "reference/api-guide.md",
    "reference/acceptance-attestations.md",
    "reference/architecture.md",
    "reference/artifacts.md",
    "reference/cli.md",
    "reference/compatibility.md",
    "reference/contracts.md",
    "reference/evaluation-records.md",
    "reference/evaluation-capacity.md",
    "reference/evaluator-qualification.md",
    "reference/environment.md",
    "reference/lifecycle.md",
    "reference/release-verification.md",
    "reference/reports.md",
    "reference/judge-measurements.md",
    "reference/evidence-sets.md",
    "reference/policy-engine-interop.md",
    "reference/runtime-security.md",
    "reference/runtime-providers.md",
    "reference/documentation.md",
    "security/best-practices.md",
    "security/dependency-audit.md",
    "security/threat-model.md",
    "security/trust-model.md",
    "user-guide/diagnostics.md",
    "user-guide/ci-integration.md",
    "user-guide/change-scenarios.md",
    "user-guide/evaluation-request.md",
    "user-guide/evidence-and-verification.md",
    "user-guide/public-evidence.md",
    "user-guide/getting-started.md",
    "user-guide/captured-results.md",
    "user-guide/client-handoff.md",
    "user-guide/hosted-service-requalification.md",
    "user-guide/key-management.md",
    "user-guide/modelkit-handoff.md",
    "user-guide/runtime-providers.md",
    "user-guide/schedule-and-policy.md",
    "user-guide/workflow-review.md",
    "user-guide/troubleshooting.md",
    "user-guide/verification-failure-lab.md",
}
DOCUMENT_TYPE_CONTRACTS = {
    "user-guide": (
        "> **User guide**",
        ("**Outcome:**", "**Audience:**", "**Prerequisites:**"),
    ),
    "assurance": (
        "> **Assurance note**",
        (
            "**In plain language:**",
            "**Question:**",
            "**Decision use:**",
            "**Evidence:**",
        ),
    ),
    "reference": (
        "> **Reference**",
        ("**Surface:**", "**Stability:**", "**Use this page when:**"),
    ),
    "security": (
        "> **Security guidance**",
        (
            "**In plain language:**",
            "**Objective:**",
            "**Assets or boundary:**",
            "**Use this page when:**",
        ),
    ),
}


def _read(relative: str) -> str:
    return REPO_ROOT.joinpath(relative).read_text(encoding="utf-8")


def _declared_dependency_names(relative: str, *, extra: str | None = None) -> set[str]:
    project = tomllib.loads(_read(relative))["project"]
    requirements = (
        project["dependencies"]
        if extra is None
        else project["optional-dependencies"][extra]
    )
    return {
        re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement).group(0).lower()
        for requirement in requirements
    }


def _code_table_names(section: str) -> set[str]:
    return {
        match.group(1).lower()
        for match in re.finditer(r"^\| `([^`]+)` \|", section, re.MULTILINE)
    }


def test_core_docs_present_the_three_transaction_journey() -> None:
    for relative in CORE_DOCS:
        text = _read(relative)
        missing = [command for command in JOURNEY_COMMANDS if command not in text]
        assert missing == [], f"{relative} misses {missing}"


def test_readme_repository_resources_are_relative_and_exist() -> None:
    readme = _read("README.md")
    embedded_urls = re.findall(r'\b(?:href|src|srcset)="([^"]+)"', readme)
    markdown_urls = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme)
    resource_urls = embedded_urls + markdown_urls

    assert resource_urls
    repository_prefixes = (
        "https://github.com/invarlock/invarlock/blob/",
        "https://github.com/invarlock/invarlock/tree/",
        "https://raw.githubusercontent.com/invarlock/invarlock/",
    )
    assert not any(url.startswith(repository_prefixes) for url in resource_urls)
    relative_urls = [
        url for url in resource_urls if not url.startswith(("https://", "mailto:"))
    ]
    assert relative_urls
    for url in relative_urls:
        assert not url.startswith("/"), url
        assert REPO_ROOT.joinpath(urlsplit(url).path).exists(), url


def test_readme_logo_preserves_dark_source_and_light_fallback() -> None:
    rendered = MarkdownIt("commonmark").render(_read("README.md"))
    start = rendered.index("<picture>")
    end = rendered.index("</picture>", start) + len("</picture>")
    picture = ElementTree.fromstring(rendered[start:end])
    assert [node.tag for node in picture] == ["source", "source", "img"]
    dark, light, fallback = picture
    assert dark.get("media") == "(prefers-color-scheme: dark)"
    assert dark.get("srcset") == "docs/assets/invarlock-logo-dark.svg"
    assert light.get("media") == "(prefers-color-scheme: light)"
    assert (
        light.get("srcset") == fallback.get("src") == "docs/assets/invarlock-logo.svg"
    )
    assert fallback.get("alt") == "InvarLock"


def test_readme_ci_badge_tracks_main_pushes() -> None:
    workflow = "ci.yml"
    assert (REPO_ROOT / ".github/workflows" / workflow).is_file()
    url = f"https://github.com/invarlock/invarlock/actions/workflows/{workflow}"
    images = [
        ElementTree.fromstring(tag)
        for tag in re.findall(r'<img alt="CI" [^>]+/>', _read("README.md"))
    ]
    assert [image.get("src") for image in images] == [
        f"{url}/badge.svg?branch=main&event=push"
    ]


def test_readme_links_to_the_schema_valid_public_request() -> None:
    readme = _read("README.md")
    request_url = "[import request](examples/request.yaml)"

    assert request_url in readme
    guide = "docs/user-guide/getting-started.md"
    assert f"({guide}#secondary-offline-import-smoke)" in readme
    # This bookmark is also used by the release-tagged package description.
    assert 'id="secondary-offline-import-smoke"' in _read(guide)
    example = _read(guide).split("## Try an offline import", 1)[1].split("\n## ", 1)[0]
    assert "invarlock evaluate request.yaml" in example
    assert "--runtime-image" not in example
    request = yaml.safe_load(_read("examples/request.yaml"))
    schema = json.loads(_read("contracts/evaluation_request.schema.json"))
    jsonschema.Draft202012Validator(schema).validate(request)


def test_readme_leads_with_a_runnable_workflow_and_scoped_capabilities() -> None:
    readme = _read("README.md")
    intro, quickstart = readme.split("## Quickstart", 1)
    quickstart, preview = quickstart.split("## Read the report", 1)
    preview, rest = preview.split("## Compare workflows", 1)
    comparison, rest = rest.split("## Mistral case study", 1)
    worked, workflows = rest.split("## Choose a workflow", 1)
    assert "git clone" in quickstart and "cd invarlock" in quickstart
    assert "python -m pip install ." in quickstart
    assert "cd examples\npython quickstart/run.py" in quickstart
    assert "--fixture acceptance-handoff/golden" in " ".join(
        quickstart.replace("\\\n", " ").split()
    )
    assert "makes no new model calls" in quickstart
    assert (
        "PASS signed evidence verified" in quickstart and "Decision: pass" in quickstart
    )
    assert 'src="docs/assets/quickstart-report.png"' in preview
    assert "verification.receipt.json" in preview and "evidence.html" in preview
    assert "Mistral" not in intro + quickstart + preview
    assert "[12-second demo](#compare-workflows)" in intro
    for anchor in (
        "worked-example",
        "inspect-real-retained-examples",
        "mistral-example",
    ):
        assert f'id="{anchor}"' in comparison
    assert "docs/user-guide/workflow-review.md#try-a-small-review" in comparison
    assert "--reject" in comparison
    assert 'media="(prefers-reduced-motion: reduce)"' in comparison
    assert 'srcset="docs/assets/workflow-review.png"' in comparison
    demo = comparison.split("<details>", 1)[1].split("</details>", 1)[0]
    assert "12 seconds" in demo
    assert 'src="docs/assets/workflow-review.gif"' in demo
    assert "docs/assets/workflow-review.mp4?raw=true" in comparison
    assert "mistral-review.gif" not in readme
    assert "<details>" not in worked and "<img" not in worked
    assert "](docs/assets/mistral-review.mp4?raw=true)" in worked
    assert "](examples/hosted-service/references/mistral-7b-http/README.md)" in worked
    assert "](examples/client-review/README.md#look-past-the-average)" in worked
    assert (
        "docs/user-guide/captured-results.md#use-the-three-built-in-scorers"
        in workflows
    )
    guide = _read("docs/user-guide/captured-results.md")
    for metric in ("exact_match", "normalized_nll_per_utf8_byte", "judge"):
        assert f"`{metric}`" in guide
    assert "An aggregate score cannot substitute" in workflows
    assert "Verifying old evidence does not measure" in workflows
    boundary = " ".join(
        workflows.split("## What verification establishes", 1)[1].split()
    )
    assert "without rerunning the original model" in boundary
    assert "recipient's current policy" in boundary
    assert "comparison-report-v3" in boundary
    assert "docs/reference/compatibility.md" in boundary


def test_native_verification_guide_tracks_accepted_formats_and_regeneration() -> None:
    from invarlock.evidence_pack_contract import (
        COMPARISON_REPORT_FORMAT,
        EVIDENCE_PACK_FORMAT,
    )
    from invarlock.evidence_receipt import (
        SIGNED_RECEIPT_FORMAT_V1,
        SIGNED_RECEIPT_FORMAT_V2,
    )

    guide = _read("docs/reference/compatibility.md")
    for identifier in (
        EVIDENCE_PACK_FORMAT,
        COMPARISON_REPORT_FORMAT,
        SIGNED_RECEIPT_FORMAT_V1,
        SIGNED_RECEIPT_FORMAT_V2,
    ):
        assert identifier in guide
    assert "--expected-request-digest" in guide
    assert "../user-guide/evaluation-request.md#import-mode" in guide
    assert "invarlock/comparison-report-v1" not in _read("docs/reference/contracts.md")
    assert "invarlock/comparison-report-v2" not in _read("docs/reference/contracts.md")


def test_readme_first_run_commands_track_checked_in_surfaces() -> None:
    readme = _read("README.md")
    makefile = _read("Makefile")
    evidence_root = REPO_ROOT / "public_evidence/evidence/mistral-7b-weight-scale-hf"

    assert "(examples/quickstart/README.md)" in readme
    assert "python run.py --fixture golden" in _read("examples/quickstart/README.md")
    assert "\nexample-quickstart:" in makefile
    assert REPO_ROOT.joinpath("examples/quickstart/run.py").is_file()
    assert REPO_ROOT.joinpath(
        "examples/acceptance-handoff/golden/technical-anchors.json"
    ).is_file()

    report_path = "public_evidence/evidence/mistral-7b-weight-scale-hf/evidence"
    receipt_path = (
        "public_evidence/evidence/mistral-7b-weight-scale-hf/verification.receipt.json"
    )
    assert "[Native model and runtime comparisons](public_evidence)" in readme
    assert REPO_ROOT.joinpath(report_path).is_dir()
    assert REPO_ROOT.joinpath(receipt_path).is_file()
    assert evidence_root.joinpath("evidence/manifest.json").is_file()
    assert evidence_root.joinpath("verification.receipt.json").is_file()


def test_public_docs_describe_the_release_assurance_surface() -> None:
    text = " ".join(
        "\n".join(_read(relative) for relative in CORE_DOCS).lower().split()
    )
    for phrase in (
        "baseline",
        "subject",
        "dataset",
        "runtime",
        "policy",
        "provider abi",
        "canonical evidence",
        "signed verification receipt",
        "hugging face",
        "gguf",
        "tensorrt-llm",
        "observation-only",
    ):
        assert phrase in text


def test_auxiliary_docs_track_the_product_and_release_surface() -> None:
    text_by_path = {relative: _read(relative) for relative in AUXILIARY_DOCS}
    all_text = "\n".join(text_by_path.values())

    assert "invarlock --version" in text_by_path["SUPPORT.md"]
    assert "signed verification receipt" in text_by_path["SUPPORT.md"]
    assert "invarlock --version" in text_by_path[".github/ISSUE_TEMPLATE/bug_report.md"]

    workflows = text_by_path[".github/WORKFLOWS.md"]
    notices = text_by_path["THIRD_PARTY_NOTICES.md"]
    distributions = {"invarlock"}
    for distribution in distributions:
        assert distribution in workflows
        assert distribution in notices
    assert "EleutherAI/LAMBADA OpenAI" in notices
    assert "Software Copyright (c) 2019 OpenAI" in notices
    assert "evaluator qualification profiles" in notices
    assert "shared MMLU-Pro semantic artifact" in notices

    core_section = notices.split("## Core distribution", maxsplit=1)[1].split(
        "## Hugging Face runtime group", maxsplit=1
    )[0]
    hf_section = notices.split("## Hugging Face runtime group", maxsplit=1)[1].split(
        "## Optional runtime features", maxsplit=1
    )[0]
    assert _code_table_names(core_section) == _declared_dependency_names(
        "pyproject.toml"
    )
    assert _code_table_names(hf_section) == {
        re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement).group(0).lower()
        for requirement in tomllib.loads(_read("pyproject.toml"))["dependency-groups"][
            "hf"
        ]
    }

    scripts = text_by_path["scripts/README.md"]
    for argument in (
        "--release-sha",
        "--expected-version",
        "--hash-manifest",
    ):
        assert argument in scripts

    for retired in (
        "invarlock doctor",
        "invarlock version",
        "events.jsonl",
        "tests/adapters",
        "tests/calibration",
        "tests/edits",
        "tests/guards",
        "tests/plugins",
        "reports/eval/",
    ):
        assert retired not in all_text


def test_runtime_qualification_docs_use_authenticated_candidate_wheels() -> None:
    reference = _read("docs/reference/runtime-providers.md")
    assert "scripts/qualification_candidate_wheels.py" in reference
    assert "CANDIDATE_WHEEL_MANIFEST" in reference
    assert "third-party dependency environment" in reference

    guide = _read("docs/user-guide/runtime-providers.md")
    assert "scripts/qualification_candidate_wheels.py" in guide
    assert "--wheel dist/invarlock-*.whl" in guide

    assert reference.count("--wheel dist/invarlock-*.whl") == 1


def test_runtime_and_report_references_track_current_closed_contracts() -> None:
    runtime_reference = _read("docs/reference/runtime-providers.md")
    for setting in (
        "cpu_threads",
        "prompt_batch_size",
        "prompt_microbatch_size",
        "processor_metadata_sha256",
    ):
        assert f"`{setting}`" in runtime_reference

    gguf_guide = _read("docs/user-guide/runtime-providers.md")
    for fragment in (
        "cpu_threads=16",
        "prompt_batch_size=512",
        "prompt_microbatch_size=512",
    ):
        assert fragment in gguf_guide

    contracts = _read("docs/reference/contracts.md")
    assert "invarlock/comparison-report-v3" in contracts
    assert "| Behavioral schedule | `format_version`, `task`," in contracts
    assert "`minimum_side_accuracy`" in contracts

    cli = _read("docs/reference/cli.md")
    assert "[--json]" in cli.split("## `report`", maxsplit=1)[1]
    assert "invarlock/evidence-report-v2" in cli

    api = _read("docs/reference/api-guide.md")
    assert "expected_request_digest: str | None = None" in api


def test_documentation_lint_discovers_maintained_markdown_surfaces() -> None:
    makefile = _read("Makefile")
    assert makefile.count("git ls-files -z -- ':(icase,glob)**/*.md'") == 2
    assert makefile.count("xargs -0") == 2
    assert "scripts/checks/check_public_text.py" in makefile


def test_docs_describe_the_narrow_engine_and_embedding_facade() -> None:
    text = "\n".join(
        _read(path).lower()
        for path in (
            "README.md",
            "docs/README.md",
            "docs/reference/architecture.md",
            "docs/reference/api-guide.md",
        )
    )
    for required in (
        "invarlock.engine",
        "invarlock evaluate",
        "invarlock verify",
        "invarlock report",
        "runtime provider",
        "signed evidence",
    ):
        assert required in text


def test_acceptance_docs_state_the_external_policy_engine_boundary() -> None:
    text = " ".join(
        "\n".join(
            _read(path)
            for path in (
                "docs/reference/acceptance-attestations.md",
                "docs/reference/policy-engine-interop.md",
                "examples/acceptance-handoff/README.md",
            )
        )
        .lower()
        .split()
    )

    assert "open policy agent" in text
    assert "cue" in text
    assert "without an invarlock service or policy-engine plugin" in text
    assert "standalone verifier" in text
    assert "do not themselves perform raw ed25519 verification" in text


def test_navigation_uses_each_page_title_once() -> None:
    overview, *sections = yaml.safe_load(_read("mkdocs.yml"))["nav"]
    assert overview == {"Overview": "README.md"}
    pages = ["README.md"]
    for section in sections:
        assert len(section) == 1
        label, entries = next(iter(section.items()))
        directory = label.lower().replace(" ", "-")
        assert directory in DOCUMENT_TYPE_CONTRACTS
        for entry in entries:
            # A path uses the page heading. A mapping overrides it with a second title.
            assert isinstance(entry, str), entry
            assert Path(entry).parts[0] == directory, entry
            pages.append(entry)
    assert sorted(pages) == sorted(EXPECTED_DOC_PAGES)


def test_docs_tree_has_only_the_documented_pages() -> None:
    actual = {
        path.relative_to(REPO_ROOT / "docs").as_posix()
        for path in (REPO_ROOT / "docs").rglob("*.md")
    }
    assert actual == EXPECTED_DOC_PAGES


def _check_opener(contract: str, directory: str, source: Path) -> None:
    marker, fields = DOCUMENT_TYPE_CONTRACTS[directory]
    assert all(
        line == ">" or line.startswith("> ") for line in contract.splitlines()
    ), source
    paragraphs = contract.split("\n>\n")
    assert paragraphs[0] == marker, source
    assert len(paragraphs) == 1 + len(fields), f"unexpected fields in {source}"
    for field, paragraph in zip(fields, paragraphs[1:], strict=True):
        prefix = f"> {field} "
        assert paragraph.startswith(prefix), f"expected {field} in {source}"
        assert paragraph.removeprefix(prefix).strip(), f"empty {field} in {source}"

    # Check the type and each field as separate paragraphs in both renderers.
    expected = [marker.removeprefix("> ").strip("*")]
    expected.extend(field.strip("*") for field in fields)
    for html in (
        MarkdownIt("commonmark").render(contract),
        markdown.markdown(contract, extensions=["admonition", "tables"]),
    ):
        assert html.count("<blockquote>") == 1 and "<pre>" not in html, source
        assert html.count("<p>") == len(expected), source
        assert re.findall(r"<strong>([^<]+)</strong>", html) == expected, source


def test_typed_docs_declare_their_reader_contract() -> None:
    parser = MarkdownIt("commonmark")
    markers = {marker for marker, _ in DOCUMENT_TYPE_CONTRACTS.values()}
    titles: dict[str, Path] = {}
    for directory in DOCUMENT_TYPE_CONTRACTS:
        pages = sorted(REPO_ROOT.joinpath("docs", directory).rglob("*.md"))
        assert pages, f"no pages found for {directory}"
        for page in pages:
            text = page.read_text(encoding="utf-8")
            lines = text.splitlines()
            tokens = parser.parse(text)
            previous = 0
            for token in tokens:
                if token.type == "heading_open":
                    level = int(token.tag[1:])
                    assert level <= previous + 1, f"skipped heading level in {page}"
                    assert not (level == 1 and previous), f"second title in {page}"
                    previous = level

            # A fenced example is not a second opener.
            openers = [
                token.map
                for token in tokens
                if token.type == "blockquote_open"
                and token.map
                and lines[token.map[0]] in markers
            ]
            assert len(openers) == 1, page
            start, end = openers[0]
            _check_opener("\n".join(lines[start:end]), directory, page)
            assert lines[0].startswith("# ") and lines[1:start] == [""], page
            # Ignore the optional bookmark for a previous title.
            title = lines[0][2:].partition("<span ")[0].strip().casefold()
            assert title, page
            assert title not in titles, f"duplicate title in {page} and {titles[title]}"
            titles[title] = page


def test_documentation_examples_cover_each_page_type() -> None:
    guide = REPO_ROOT / "docs/reference/documentation.md"
    examples = [
        token.content.strip()
        for token in MarkdownIt("commonmark").parse(guide.read_text(encoding="utf-8"))
        if token.type == "fence" and token.info == "markdown"
    ]
    for directory, (marker, _) in DOCUMENT_TYPE_CONTRACTS.items():
        matches = [example for example in examples if example.startswith(marker)]
        assert len(matches) == 1, f"expected one {directory} opener in {guide}"
        _check_opener(matches[0], directory, guide)


def test_workflow_diagram_tracks_current_transactions() -> None:
    svg = _read("docs/assets/evaluation-verification-flow.svg")
    diagram = svg.lower()
    for phrase in (
        "native run or import",
        "captured records",
        "hosted-service runs",
        "frozen answers",
        "workflow plan",
        "invarlock evaluate",
        "exact match · normalized nll · judge",
        "native, captured and judge evidence keep their own contracts",
        "independent recipient trust inputs",
        "invarlock verify",
        "authenticate, bind and replay offline",
        "optional signed receipt",
        "invarlock report",
        "a report does not replace verification",
        "explicit unsigned evaluation is local",
        "deployment remains your decision",
    ):
        assert phrase in diagram
    for stale in (
        "canonical evidence directory",
        "native pack v1 · captured pack v2",
        "paired comparison and interval",
    ):
        assert stale not in diagram

    pairing_svg = _read("docs/assets/user-guide-pairing-contract.svg")
    assert "Newcombe v2" in pairing_svg
    guide = _read("docs/user-guide/schedule-and-policy.md")
    assert "../assets/user-guide-pairing-contract.svg" in guide
    for field in (
        "newcombe_hybrid_score_paired_v2",
        "delta_min_pp",
        "minimum_record_count",
        "maximum_interval_width_pp",
    ):
        assert field in guide

    readme = _read("README.md")
    architecture = _read("docs/reference/architecture.md")
    assert 'src="docs/assets/evaluation-verification-flow.svg"' in readme
    assert "../assets/evaluation-verification-flow.svg" in architecture


def test_diagrams_have_accessible_names_and_descriptions() -> None:
    for filename in (
        "evaluation-verification-flow.svg",
        "evidence-signer-verifier-trust.svg",
        "reference-evidence-dependency.svg",
        "user-guide-pairing-contract.svg",
    ):
        svg = ElementTree.parse(REPO_ROOT / "docs/assets" / filename).getroot()
        assert svg.get("role") == "img", filename
        labels = svg.attrib["aria-labelledby"].split()
        for tag in ("title", "desc"):
            element = svg.find(f"{{*}}{tag}")
            assert element is not None and element.get("id") in labels, filename
            assert (element.text or "").strip(), filename


def test_native_diagrams_show_both_request_digest_requirements() -> None:
    for filename in (
        "evidence-signer-verifier-trust.svg",
        "reference-evidence-dependency.svg",
    ):
        svg = ElementTree.parse(REPO_ROOT / "docs/assets" / filename)
        labels = " ".join(t.text or "" for t in svg.findall(".//{*}text"))
        description = svg.findtext("{*}desc", default="")
        for text in (labels, description):
            assert "request digest" in text.lower(), filename
            assert "llama.cpp" in text and "offline vLLM" in text, filename


def test_native_inventory_diagram_matches_contract_and_fixture() -> None:
    from invarlock.evidence_pack_contract import (
        EVIDENCE_PATHS,
        INPUT_ROLES,
        MAX_OBSERVATIONS,
    )

    pack = REPO_ROOT / "examples/acceptance-handoff/golden/evidence"
    inputs = {f"inputs/{role}.json" for role in INPUT_ROLES}
    payload = inputs | set(EVIDENCE_PATHS.values()) | {"records/paired-records.json"}
    bindings = {"checksums.sha256", "manifest.json", "manifest.signature.json"}
    assert {p.relative_to(pack).as_posix() for p in pack.rglob("*") if p.is_file()} == (
        payload | bindings
    )
    svg = ElementTree.parse(REPO_ROOT / "docs/assets/reference-evidence-dependency.svg")
    labels = [t.text for t in svg.findall(".//{*}text")]
    assert f"{len(payload)} required payload files" in labels
    assert f"{len(bindings)} files bind the inventory" in labels
    assert bindings <= set(labels)
    assert str(len(inputs)) in labels and str(len(EVIDENCE_PATHS)) in labels
    assert f"Plus up to {MAX_OBSERVATIONS} optional diagnostic observations." in labels


def test_example_request_conforms_to_the_closed_schema_surface() -> None:
    request = yaml.safe_load(_read("examples/request.yaml"))
    schema = json.loads(_read("contracts/evaluation_request.schema.json"))
    jsonschema.Draft202012Validator(schema).validate(request)
    assert request["format_version"] == "invarlock/evaluation-request-v1"
    assert set(request) == {"format_version", "comparison", "execution", "output"}
    assert request["execution"]["mode"] == "import"
    assert request["execution"]["records"] == "import/paired-records.json"
    assert request["execution"]["schedule"] == "inputs/schedule.json"
    assert request["comparison"]["dataset"] == "inputs/schedule.json"
    assert request["comparison"]["policy"] == "policy/acceptance.json"
    assert request["comparison"]["baseline"]["runtime"]["provider"] == (
        "hf_transformers"
    )
    assert request["comparison"]["subject"]["runtime"]["provider"] == (
        "hf_transformers"
    )


def test_released_quickstarts_match_installed_version_without_branch_fallback() -> None:
    assert "archive/refs/heads/" not in _read("README.md")
    text = _read("examples/quickstart/README.md")
    assert 'from importlib.metadata import version; print(version("invarlock"))' in text
    assert 'archive/refs/tags/v${INVARLOCK_VERSION}.tar.gz" &&' in text
    assert "invarlock-${INVARLOCK_VERSION}/examples/quickstart" in text
    assert "invarlock-${INVARLOCK_VERSION}/examples/acceptance-handoff/golden" in text
    assert "archive/refs/heads/" not in text
    assert "invarlock==0.15.0" not in text
    assert "local build" in text.lower()


def test_judge_collection_guides_list_the_pinned_http_clients() -> None:
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    extra = project["optional-dependencies"]["judge"]
    clients = [pin for pin in extra if pin.startswith(("httpx==", "httpx2=="))]
    assert len(clients) == 2
    for path in (
        "docs/reference/judge-measurements.md",
        "examples/judge-measurements/README.md",
        "examples/judge-measurements/collection.md",
        "examples/native-judge/README.md",
    ):
        guide = _read(path)
        for pin in clients:
            assert f"`{pin}`" in guide, (path, pin)


def test_native_judge_starter_links_to_request_and_recipient_sections() -> None:
    guide = _read("examples/native-judge/README.md")
    reference = "docs/reference/judge-measurements.md"
    url = f"https://github.com/invarlock/invarlock/blob/main/{reference}"
    for section in (
        "Frozen-answer requests and preflight",
        "Replay, authentication and acceptance",
    ):
        assert f"## {section}\n" in _read(reference)
        fragment = section.lower().replace(",", "").replace(" ", "-")
        assert f"]({url}#{fragment})" in guide


def test_captured_guide_describes_the_actual_trust_and_json_cutover() -> None:
    guide = _read("docs/user-guide/captured-results.md")
    for phrase in (
        "--trust-profile",
        "invarlock/trust-inputs-v2",
        "baseline_run_digest",
        "subject_run_digest",
        "request_digest",
        "signing_key_path",
        "--unsigned",
        "--fail-on-policy",
        "--max-bootstrap-draws",
        "requested_outputs",
        "written_outputs",
        "failed_output",
        "invarlock/evidence-pack-v2",
        "invarlock/evidence-verification-receipt-v3",
        "captured_comparison",
        "native-only",
        "exit `6`",
    ):
        assert phrase in guide


def test_public_example_includes_every_required_input_and_verify_anchor() -> None:
    for relative in (
        "examples/inputs/schedule.json",
        "examples/policy/acceptance.json",
        "examples/generate_keys.py",
    ):
        assert REPO_ROOT.joinpath(relative).is_file(), f"missing {relative}"

    example = _read("examples/README.md")
    for fragment in (
        "make example-hf-transformers",
        "make example-hf-vision-text",
        "make example-peft-lora",
        "make example-evidence-handoff",
        "caller-owned evidence and verifier",
        "evidence report",
    ):
        assert fragment in example
    assert re.search(r"signed evidence\s+pack", example)

    policy = json.loads(_read("examples/policy/acceptance.json"))
    assert policy == {
        "resolved_policy": {
            "metrics": {
                "exact_match": {
                    "delta_min_pp": -10.0,
                    "maximum_interval_width_pp": 20.0,
                    "minimum_record_count": 50,
                }
            }
        }
    }
    handoff = _read("examples/run_trust_boundary_demo.py")
    assert 'expected_policy_verdict="fail"' in handoff
    assert "tampered_report.write_bytes" in handoff
    makefile = _read("Makefile")
    handoff_recipe = makefile.split("example-evidence-handoff:", 1)[1].split("\n\n", 1)[
        0
    ]
    assert "rm -rf" not in handoff_recipe


def test_model_change_guide_preserves_the_external_artifact_boundary() -> None:
    guide = _read("docs/user-guide/change-scenarios.md")
    for phrase in (
        "trained",
        "pruned",
        "quantization",
        "GGUF",
        "TensorRT-LLM",
        "Vision-text",
        "harness",
        "endpoint",
    ):
        assert phrase in guide
    assert "use 400" in guide
    assert "make example-peft-lora" in guide
    assert re.search(r"remains responsible for creating that\s+artifact", guide)
    assert "InvarLock does not rebuild it" in guide


def test_complete_docs_cover_current_assurance_and_claim_limits() -> None:
    text = "\n".join(
        _read(path)
        for path in (
            "docs/assurance/assurance-case.md",
            "docs/assurance/decision-semantics.md",
            "docs/assurance/pairing-and-replay.md",
            "docs/assurance/reproducibility.md",
            "docs/security/trust-model.md",
            "docs/security/threat-model.md",
            "docs/reference/contracts.md",
        )
    ).lower()
    for phrase in (
        "exact_match",
        "normalized_nll_per_utf8_byte",
        "fixed schedule",
        "population inference",
        "execution attestation",
        "representative",
        "paired-records-v1",
        "comparison-report-v3",
        "runtime-side-report-v1",
        "minimum_record_count",
        "minimum_side_accuracy",
        "maximum_interval_width_pp",
        "maximum_interval_width_ratio",
        "normalized-request digest",
        "verification receipt",
    ):
        assert phrase in text


def test_preflight_docs_name_current_format_and_pending_precision() -> None:
    text = "\n".join(
        _read(path)
        for path in (
            "docs/reference/api-guide.md",
            "docs/reference/cli.md",
            "docs/security/best-practices.md",
        )
    )
    assert "invarlock/evaluation-preflight-v2" in text
    assert "pending_execution" in text
    assert "invarlock/evaluation-preflight-v1" not in text


def test_api_guide_examples_define_their_own_inputs_and_imports() -> None:
    guide = _read("docs/reference/api-guide.md")
    for block in MarkdownIt("commonmark").parse(guide):
        if block.type != "fence" or block.info != "python":
            continue
        # Signature listings use type names from the surrounding reference.
        if block.content.lstrip().startswith("def "):
            continue
        table = symtable.symtable(block.content, "api-guide.md", "exec")
        missing = {
            symbol.get_name()
            for symbol in table.get_symbols()
            if symbol.is_referenced()
            and not symbol.is_imported()
            and not symbol.is_assigned()
            and not hasattr(builtins, symbol.get_name())
        }
        assert not missing, (block.map, missing)


def test_receipt_examples_keep_checks_under_optimized_python() -> None:
    for guide in (
        "reference/api-guide.md",
        "user-guide/evidence-and-verification.md",
        "user-guide/key-management.md",
        "user-guide/verification-failure-lab.md",
    ):
        for block in MarkdownIt("commonmark").parse(_read(f"docs/{guide}")):
            if block.type != "fence" or block.info != "python":
                continue
            if "verify_signed_" in block.content:
                tree = ast.parse(block.content)
                assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), (
                    guide,
                    block.map,
                )


def test_receipt_reader_example_does_not_self_authorize_the_verifier() -> None:
    api_guide = _read("docs/reference/api-guide.md")
    assert "expected_verifier_fingerprint=verifier_fingerprint" in api_guide
    assert 'verification.payload["verifier_fingerprint"]' not in api_guide


def test_operational_guides_pin_current_failure_publication_and_release_paths() -> None:
    failure_lab = _read("docs/user-guide/verification-failure-lab.md")
    for fragment in (
        "tampered-evidence/reports/evaluation.report.json",
        "chmod u+w tampered-evidence/reports/evaluation.report.json",
        "chmod u+w extra-file-evidence",
        'expected_verifier_fingerprint="sha256:" + "0" * 64',
    ):
        assert fragment in failure_lab
    assert "tampered-evidence/report.json" not in failure_lab

    publication = _read("docs/user-guide/public-evidence.md")
    for fragment in (
        "public_evidence/evidence_index.json",
        '"external_asset"',
        "make public-evidence-sync",
        "make public-evidence-audit",
    ):
        assert fragment in publication

    ci_integration = _read("docs/user-guide/ci-integration.md")
    assert "pip install --require-hashes" in ci_integration
    assert "invarlock==$INVARLOCK_VERSION" not in ci_integration
    assert "INVARLOCK_POLICY_SHA256" in ci_integration
    assert "acceptance policy digest mismatch" in ci_integration

    release = _read("docs/reference/release-verification.md")
    for fragment in (
        "make dist-check",
        "make release-preflight",
        "make release-reference-journey",
        '--hash-manifest "$HASH_MANIFEST"',
        "scripts/release/make_offline_bundle.sh",
        "fix forward under a new version",
    ):
        assert fragment in release

    security = _read("docs/security/best-practices.md")
    for fragment in (
        "single orchestrating process",
        "does not currently expose a KMS, HSM, or remote-signer interface",
        "Data handling and retention",
    ):
        assert fragment in security


def test_changelog_has_one_section_per_kind_of_unreleased_change() -> None:
    changelog = _read("CHANGELOG.md")
    sections = re.split(r"^## \[([^\]]+)\].*$", changelog, flags=re.MULTILINE)
    assert sections[1] == "Unreleased"
    assert re.fullmatch(r"\d+\.\d+\.\d+", sections[3])
    headings = re.findall(r"^### (.+)$", sections[2], flags=re.MULTILINE)
    assert len(headings) == len(set(headings))
    assert set(headings) <= {
        "Added",
        "Changed",
        "Deprecated",
        "Removed",
        "Fixed",
        "Security",
    }


def test_evaluator_docs_preserve_qualification_and_integration_depth() -> None:
    text = _read("docs/reference/evaluator-qualification.md")
    normalized = " ".join(text.split())

    assert "Adapter support" in text
    assert "Replay authority" in text
    assert "Signed OCI-journey maturity" in text
    assert "LM Evaluation Harness" in text
    assert "every retained independently replayable import" in normalized
    assert "102-record" in text
    assert "102 shared outputs" in text
    assert "Retained (2 signed transactions, 400 records each)" in text
    assert "agree on every baseline and subject output" in text
    assert "does not assign one cumulative" in text
    assert "retained current-model OCI journeys" in normalized
    assert "without claiming a native signed journey" in normalized
    assert "maximum 10-percentage-point paired interval width" in normalized
    assert "600 records" not in normalized
    assert "Benchmark harnesses" in text
    assert "Application evaluation SDKs" in text
    assert "Evaluation and observability platforms" in text
    assert "Microsoft PromptFlow" in text
    assert "Azure AI Evaluation" in text
    assert "Only LM Evaluation Harness" not in text
    assert "remains the only evaluator example" not in text


def test_evaluator_documentation_matrix_matches_retained_manifests() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(
                REPO_ROOT
                / "examples"
                / "evaluator-qualification"
                / "render_docs_matrix.py"
            ),
            "--check",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_documented_case_freeze_command_writes_schema_valid_setup_result(
    tmp_path, monkeypatch
) -> None:
    from typer.testing import CliRunner

    from invarlock.cli.app import app

    monkeypatch.chdir(tmp_path)
    cases = {
        "format": "invarlock/evaluation-case-set-v1",
        "cases": [
            {"id": "b", "input": "second", "expected": "yes", "metadata": {}},
            {"id": "a", "input": "first", "expected": "no", "metadata": {}},
        ],
    }
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    command = next(
        line
        for line in _read("docs/reference/cli.md").splitlines()
        if line.startswith("invarlock evaluate --freeze-cases ")
    )
    result = CliRunner().invoke(app, shlex.split(command)[1:])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    schema = json.loads(_read("contracts/evaluation_setup_result.schema.json"))
    jsonschema.Draft202012Validator(schema).validate(payload)
    assert payload["format_version"] in _read("docs/reference/cli.md")
    assert payload["action"] == "freeze_cases"
    assert payload["details"]["case_count"] == 2
    output = json.loads((tmp_path / "frozen-cases.json").read_text(encoding="utf-8"))
    assert [case["id"] for case in output["cases"]] == ["a", "b"]
    assert (tmp_path / "cases.json").read_text(encoding="utf-8") == json.dumps(cases)
    assert {path.name for path in tmp_path.iterdir()} == {
        "cases.json",
        "frozen-cases.json",
    }

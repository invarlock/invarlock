"""Installed, no-execution starter material for evaluation setup."""

from __future__ import annotations

from copy import deepcopy
from importlib import resources

NATIVE_STARTER_FILES = ("request.yaml", "judge-policy.json", "cases.jsonl", "README.md")


def starter_artifacts(example: str) -> dict[str, bytes]:
    """Load native starter resources or build the synthetic captured examples."""
    if example == "native-judge":
        root = resources.files("invarlock").joinpath(
            "_data", "examples", "native-judge"
        )
        return {name: root.joinpath(name).read_bytes() for name in NATIVE_STARTER_FILES}
    if example not in {"classification", "extraction", "judge", "review"}:
        raise ValueError(
            "example must be classification, extraction, judge (recorded ratings), review or native-judge"
        )
    from invarlock.evaluation_records.templates import example_project
    from invarlock.evidence_pack_contract import canonical_json_bytes

    baseline, subject, policy = example_project(
        "classification" if example == "review" else example
    )
    if example == "review":
        # A passing comparison with several individual losses and a slower tail.
        for run in (baseline, subject):
            records = run["records"]
            for row in records:
                row["metadata"]["workflow"] = "Synthetic classification"
            for i, row in enumerate(deepcopy(records), start=len(records)):
                row.update(id=f"case-{i}", input=f"Synthetic classification case {i}")
                records.append(row)
        for i in (1, 3, 5, 7, 9, 12, 14):
            baseline["records"][i]["output"] = "hold"
        for i, row in enumerate(subject["records"]):
            if i in (0, 2, 4):
                row["output"] = "unresolved"
            row["scores"]["latency_ms"] = 158 if i % 12 == 0 else 99 + i % 8
    request = {
        "format_version": "invarlock/evaluation-request-v2",
        "execution": {"mode": "captured"},
        "comparison": {
            "baseline": {
                "path": "inputs/baseline.json",
                "adapter": "invarlock",
            },
            "subject": {
                "path": "inputs/subject.json",
                "adapter": "invarlock",
            },
            "policy": "policy.json",
        },
        "output": {"evidence": "artifacts/evidence"},
    }
    readme = (
        "# InvarLock captured evaluation example\n\n"
        "The JSON inputs are synthetic captured results. Replace them "
        "with independently produced records before relying on a decision.\n"
        "Run these commands from this directory to review the result locally.\n\n"
        "invarlock evaluate request.yaml --unsigned\n"
        "invarlock report artifacts/evidence --html artifacts/report.html\n\n"
        "Open artifacts/report.html. For automation, use the following commands "
        "instead in a fresh example directory. Existing outputs are preserved.\n\n"
        "invarlock evaluate request.yaml --unsigned --json\n"
        "invarlock report artifacts/evidence --html artifacts/report.html "
        "--markdown artifacts/summary.md --junit artifacts/junit.xml --explain\n"
        "\nUnsigned reports are local, not independent verification or native "
        "acceptance. For a signed handoff use --signing-key and a new --output, then verify with "
        "a recipient-owned --trust-profile (invarlock/trust-inputs-v2) and "
        "--receipt outside the pack. See docs/user-guide/captured-results.md.\n"
        "Add --fail-on-policy to evaluate for a local gate: 0 pass, 7 adverse "
        "decision, 2 input/work-budget failure. Report only a newly published "
        "pack. Commands default to text; --json emits captured evaluation/"
        "verification/report v2 results. Report output maps are requested_outputs "
        "and written_outputs, with failed_output and errors on write failure.\n"
    )

    if example == "review":
        readme += (
            "\nThe candidate gains seven matches and loses three on exception cases. "
            "Check the repeated answer, then compare mean latency with the slowest cases. "
            "Use the regression test shortlist for targeted checks and keep all 80 pairs for the policy.\n"
        )
    if example == "judge":
        readme += (
            "\nThis starter compares recorded ratings. It does not call a judge. "
            "Use --example native-judge for native model answer generation followed "
            "by a configured judge measurement.\n"
        )
    return {
        "request.yaml": canonical_json_bytes(request),
        "inputs/baseline.json": canonical_json_bytes(baseline),
        "inputs/subject.json": canonical_json_bytes(subject),
        "policy.json": canonical_json_bytes(policy),
        "README.txt": readme.encode("utf-8"),
    }

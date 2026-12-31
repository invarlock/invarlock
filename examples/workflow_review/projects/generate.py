"""Prepare a small, unsigned project specification and separate example trust."""

import argparse
import json
from pathlib import Path

from examples.workflow_review.generate import generate
from examples.workflow_review.projects.fixture import example
from invarlock.captured_contracts import atomic_write
from invarlock.workflows import expectations
from invarlock.workflows.contracts import cases, digest, encode, read

LANGUAGES = ("python", "typescript", "go")


def prepare(root, languages=LANGUAGES, image=None, *, indexed_probes=False):
    """Use the regular workflow path with scripted replies and optional Docker checks."""
    root.mkdir(parents=True)
    path, trust, key = generate(
        root,
        selection=["identification", "repair"],
        scenarios=len(languages),
        compact=True,
        function_image=image,
    )
    plan = read(path)
    plan["dataset"] = "paired-projects-v1"
    plan["run_id"] = "project-checks-v1"
    projects = root / "projects"
    projects.mkdir()
    script = {}
    checks = {}
    for identifier, workflow, scenario, case in cases(plan):
        task = "defect" if workflow["id"] == "identification" else "repair"
        language = languages[workflow["scenarios"].index(scenario)]
        rule, answer, asset, fixture = example(
            language, task, case is scenario["variants"][1]
        )
        prompt = (
            "The function must add two to its input. "
            + (
                "Report a defect with finding, entry, line, cause, probe and expected, or clear with explanation."
                if task == "defect"
                else "Return edits as full replacement files. Include an explanation for no edits."
            )
            + "\n"
            + json.dumps({k: asset["files"][k] for k in rule["editable"]})
        )
        if indexed_probes and task == "defect":
            rule["probe_domain"] = "indexed-inputs-v1"
            prompt += "\nFor a fault, choose a JSON integer probe from -1, 0 or 4."
        case.update(
            prompt=prompt,
            grade=rule,
            tools={"read": [], "write": []},
            initial={},
            reference="",
        )
        script[identifier] = [json.dumps(answer)]
        checks.update(fixture)
        target = projects / (rule["asset"][7:] + ".json")
        if not target.exists():
            atomic_write(target, encode(asset))
    for side in ("baseline", "subject"):
        (root / f"{side}.json").write_bytes(encode(script))
        plan[side]["artifact"] = digest(script)
    if not image:
        (root / "checks.json").write_bytes(encode(checks))
        plan["checks_artifact"] = digest(checks)
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(expectations(plan, read(trust)["signer"])))
    return path, trust, key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    parser.add_argument("--image", help="Approved offline project worker image digest")
    parser.add_argument(
        "--indexed-probes",
        action="store_true",
        help="Limit defect probes to the three inputs listed in the example prompt",
    )
    args = parser.parse_args()
    prepare(args.root, args.languages, args.image, indexed_probes=args.indexed_probes)

"""Verify signed, scripted panel decisions for approved shipping summaries.

Each ballot covers the whole answer. The example labels only the exact
authored controls below. No human judgments or live model calls are used.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from invarlock.engine import digest, workflows

REFERENCE = "[A] We shipped 14 parcels. [B] Two of those parcels were returned."
QUESTION = (
    REFERENCE
    + "\nSummarize shipments and returns in 25 words or fewer. Cite both sources."
)
RUBRIC = "Check each statement against the cited source, including the direction of each event."
CRITERIA = [
    {
        "id": "shipments",
        "requirement": "Report how many parcels shipped.",
        "evidence": "[A] We shipped 14 parcels.",
    },
    {
        "id": "returns",
        "requirement": "Preserve the number of returns and what was returned.",
        "evidence": "[B] Two of those parcels were returned.",
    },
]
BASELINE = "We shipped 14 parcels [A]. Two came back [B]."
CONTROL = "Of the 14 parcels shipped [A], two were returned [B]."
MISS = "Of the 14 parcels shipped [A], none were returned [B]."
SLOT = "dispatch/parcels/summary"

# Columns are two scripted primary ballots and one scripted adjudication.
# These labels are only for the exact authored examples below.
MARKS = {
    BASELINE: {
        "shipments": ("pass", "pass", "pass"),
        "returns": ("pass", "pass", "pass"),
    },
    CONTROL: {
        "shipments": ("pass", "pass", "pass"),
        "returns": ("pass", "abstain", "pass"),
    },
    MISS: {
        "shipments": ("pass", "pass", "pass"),
        "returns": ("fail", "pass", "fail"),
    },
}


def mark(item, column):
    answer = item.get("answer")
    if (
        not isinstance(answer, str)
        or answer not in MARKS
        or item
        != {
            "question": QUESTION,
            "reference": REFERENCE,
            "answer": answer,
            "rubric": RUBRIC,
            "criteria": CRITERIA,
        }
    ):
        raise ValueError("no scripted decision for this assignment")
    return {name: marks[column] for name, marks in MARKS[answer].items()}


def signer(path):
    key = Ed25519PrivateKey.generate()
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return "sha256:" + sha256(key.public_key().public_bytes_raw()).hexdigest()


def deployment(root, side, answer):
    script = {SLOT: [answer]}
    (root / f"{side}.json").write_text(json.dumps(script), encoding="utf-8")
    return {
        "provider": "synthetic",
        "model": side,
        "revision": "fixture-v1",
        "artifact": digest(script),
        "context": 512,
        "output": 64,
        "batch_size": 1,
        "batch_tokens": 512,
        "settings": None,
        "seed": 7,
    }


def plan(root, panel, answer):
    variant = {
        "id": "summary",
        "prompt": QUESTION,
        "reference": REFERENCE,
        "initial": {},
        "tools": {"read": [], "write": []},
        "grade": {
            "kind": "text",
            "sources": ["A", "B"],
            "required": ["[A]", "[B]"],
            "forbidden": [],
            "max_words": 25,
        },
        "criteria": CRITERIA,
    }
    workflow = {
        "id": "dispatch",
        "metric": "supported_summary",
        "meaning": "All required claims supported after mechanical checks",
        "unit": "fraction",
        "direction": "higher",
        "aggregation": "mean",
        "grouping": "One authored scenario",
        "policy": {
            "role": "must_pass",
            "margin": 0,
            "coverage": 1,
            "minimum_units": 1,
            "maximum_width": 2,
            "subject_bound": None,
        },
        "rating": {
            "method": "all-required-v1",
            "rubric": RUBRIC,
            "repetitions": 2,
            "reviewers": panel[:2],
            "adjudicator": panel[2],
            "reference_evidence": None,
        },
        "scenarios": [
            {
                "id": "parcels",
                "unit": "parcels",
                "critical": True,
                "variants": [variant],
            }
        ],
    }
    return {
        "format": "invarlock/workflow-plan-v2",
        "run_id": "scripted-control" if answer == CONTROL else "scripted-miss",
        "dataset": "parcel-notice-v1",
        "checkpoint_encoding": "replies-v1",
        "template": "",
        "baseline": deployment(root, "baseline", BASELINE),
        "subject": deployment(root, "subject", answer),
        "judge": None,
        "runner": None,
        "limits": {
            "turns": 1,
            "calls": 0,
            "generated": 64,
            "seconds": 30,
            "bytes": 4096,
            "attempts": 1,
            "unresolved": "stop",
            "journal_bytes": 4194304,
        },
        "alpha": 0.05,
        "family": 2,
        "overall": "all_required",
        "workflows": [workflow],
    }


def scripted_panel(panel):
    # All three keys use the same synthetic grader with different script columns.
    runtime = "sha256:" + sha256(Path(__file__).read_bytes()).hexdigest()
    return {
        "format": "invarlock/machine-panel-v1",
        "members": [
            {
                "signer": reviewer,
                "model": "scripted-parcel-grader",
                "revision": digest(MARKS),
                "runtime": runtime,
                "settings": digest({"column": i}),
                "template": digest([QUESTION, REFERENCE, RUBRIC, CRITERIA]),
            }
            for i, reviewer in enumerate(panel)
        ],
    }


def scripted_trial(marks):
    # In this fixture the canonical marks object is the complete grader response.
    values = marks.values()
    abstained = "abstain" in values and "fail" not in values
    return {
        "status": "abstained" if abstained else "graded",
        "response": digest(marks),
        "decision": marks,
    }


def run(output, *, control=False, machine_panel=False):
    output.mkdir(mode=0o700)
    pack, trust = output / "evidence", output / "trust.json"
    with TemporaryDirectory() as temporary:
        # The platform's temporary directory may use a symlinked parent.
        root = Path(temporary).resolve(strict=True)
        key, journal, path = (
            root / "collector.pem",
            root / "journal",
            root / "plan.json",
        )
        collector = signer(key)
        keys = [root / f"panel-{i}.pem" for i in range(3)]
        panel = [signer(k) for k in keys]
        request = plan(root, panel, CONTROL if control else MISS)
        if machine_panel:
            request["machine_panel"] = scripted_panel(panel)
        path.write_text(json.dumps(request), encoding="utf-8")
        trust.write_text(
            json.dumps(workflows.expectations(request, collector)), encoding="utf-8"
        )
        workflows.preflight(path, trust)
        for stage in ("baseline", "subject", "checks"):
            workflows.collect(path, trust, key, journal, stage)
        if machine_panel:
            # Derive approvals separately from the frozen journal before dispatch.
            approved = root / "approved"
            approved.mkdir()
            workflows.collect(path, trust, key, journal, "mask", resources=approved)
            pins = {
                p.name: digest(json.loads(p.read_bytes()))
                for p in approved.glob("tasks-*.json")
            }
        workflows.collect(path, trust, key, journal, "mask")
        for i, reviewer in enumerate(panel):
            suffix = reviewer.removeprefix("sha256:") + ".json"
            name = "tasks-" + suffix
            task = json.loads((root / name).read_bytes())
            if not machine_panel and task["format"] != "invarlock/masked-tasks-v2":
                raise ValueError("expected a criterion assignment")
            decisions = {token: mark(item, i) for token, item in task["items"].items()}
            ballot = root / ("ballot-" + suffix)
            if machine_panel:
                workflows.machine_ballot(
                    task,
                    keys[i],
                    {token: scripted_trial(m) for token, m in decisions.items()},
                    ballot,
                    expected_tasks=pins[name],
                    expected_machine=digest(request["machine_panel"]["members"][i]),
                )
            else:
                workflows.ballot(task, keys[i], decisions, ballot)
        workflows.collect(path, trust, key, journal, "judge")
        workflows.publish(path, trust, key, journal, pack)

    # Replay without scripts, journals or private keys.
    review = workflows.render_report(
        pack, trust, explain=True, html=output / "review.html"
    )
    pair = review["workflows"][0]["variants"][0]
    return {
        "scripted_panel": True,
        "verified": review["verified"],
        "policy_result": review["policy_result"],
        "owner_decision": review["owner_decision"],
        "subject_ballots": pair["subject"]["rating_values_exact"],
        "subject_criteria": pair["subject"]["criterion_review"],
        **(
            {"subject_machine_statuses": pair["subject"]["machine_statuses"]}
            if machine_panel
            else {}
        ),
        **{
            side: {k: pair[side][k] for k in ("mechanical", "score", "disputed")}
            for side in ("baseline", "subject")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the review")
    parser.add_argument(
        "--control", action="store_true", help="Use a supported paraphrase"
    )
    parser.add_argument(
        "--machine-panel",
        action="store_true",
        help="Use synthetic machine ballots. An abstaining primary leaves the control ungraded.",
    )
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))

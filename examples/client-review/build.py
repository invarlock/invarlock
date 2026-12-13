"""Build the worked scenarios through the installed client-handoff API, offline."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from html import escape
from pathlib import Path

from invarlock.engine import CLIENT_REVIEW_CONTEXT_FORMAT_V2, build_client_review

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = Path(__file__).with_name("scenarios.json")


def build(output: Path) -> dict[str, dict[str, str]]:
    """Keep reference originals; clients use the same builder with their own context."""
    output.mkdir(parents=True, exist_ok=False)
    scenarios = json.loads(SCENARIOS.read_text())
    inventory = {}
    for name, scenario in scenarios.items():
        reference = ROOT / scenario["reference"]
        destination = output / name
        attachments = {
            "source-reference.json": reference / "reference.json",
            "source-reference.md": reference / "README.md",
        }
        attachments.update(
            {path.name: path for path in sorted(reference.glob("*.pem"))}
        )
        for suffix in ("html", "md", "xml"):
            path = reference / f"report.{suffix}"
            if path.exists():
                attachments[f"retained-report.{suffix}"] = path
        with tempfile.TemporaryDirectory(prefix="client-review-context-") as directory:
            temporary = Path(directory).resolve()
            scenario_path = temporary / "authored-scenario.json"
            scenario_path.write_text(
                json.dumps(scenario, indent=2, ensure_ascii=False) + "\n"
            )
            attachments["authored-scenario.json"] = scenario_path
            context = {
                key: value for key, value in scenario.items() if key != "reference"
            }
            context.update(
                format=CLIENT_REVIEW_CONTEXT_FORMAT_V2,
                review_date="2026-10-24",
                title="Mistral-7B-v0.1 → Mistral-7B-Instruct-v0.1",
            )
            context_path = temporary / "context.json"
            context_path.write_text(json.dumps(context, ensure_ascii=False))
            build_client_review(
                reference / "evidence",
                context_path=context_path,
                output=destination,
                retained_receipt=reference / "verification.receipt.json",
                supporting_files=attachments,
                include_scored_answers=name == "hosted-pass",
            )
        inventory[name] = json.loads(
            (destination / "original-file-hashes.json").read_text()
        )
        shutil.copyfile(destination / "handoff.zip", output / f"{name}.zip")
    links = "".join(
        f"<section><p>{'Text completion' if name == 'likelihood-adverse' else 'Service handover'}</p>"
        f'<h2><a href="{name}/brief.html">{escape(scenario["decision"])}</a></h2>'
        f'<nav aria-label="{escape(name)}">'
        f'<a href="{name}/brief.html">Decision brief</a>'
        + (
            f'<a href="{name}/changes.html">Changed answers</a>'
            if (output / name / "changes.html").is_file()
            else ""
        )
        + f'<a href="{name}/policy.html">Policy check</a>'
        f'<a href="{name}/review.html">Full review</a>'
        f'<a href="{name}/technical-report.html">Technical appendix</a>'
        f'<a href="{name}/verification.html">Verification</a>'
        f'<a href="{name}.zip">Package ZIP</a></nav></section>'
        for name, scenario in scenarios.items()
    )
    (output / "index.html").write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>InvarLock client review examples</title>
<style>
body{font:16px/1.5 system-ui;max-width:900px;margin:3vh auto;padding:20px;color:#231f25;background:#fcf9f3;overflow-wrap:anywhere}
h1,h2{font:normal 1em/1.13 Georgia,serif;letter-spacing:-.035em}h1{font-size:clamp(36px,6vw,60px);margin:36px 0 10px}
h2{font-size:clamp(24px,4vw,32px);margin:6px 0 20px}h2 a{color:inherit;text-decoration:none}
p{color:#62585a;margin:0}section{padding:28px 0;border-top:1px solid #231f25;margin-top:24px}
nav{display:flex;flex-wrap:wrap;gap:10px 22px;font-size:14px}section p,b{color:#942640;font:600 13px/1.6 ui-monospace,monospace;letter-spacing:.05em;text-transform:uppercase}a{color:#204e94;text-underline-offset:4px}
a:hover{text-decoration:underline}a:focus-visible{outline:3px solid #204e94;outline-offset:4px}
</style><main><b>InvarLock</b><h1>Model change reviews</h1>
<p>Start with the owner’s decision. Inspect the checks or download the evidence for offline verification. Both decisions are fictional and use retained measurements.</p>"""
        + links
        + "</main></html>\n"
    )
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.output.resolve())
    print(args.output / "index.html")

"""Write a native verification summary without exposing original case data."""

import json
import os
from pathlib import Path


def summary() -> str:
    from invarlock.engine import render_evidence

    status = os.environ.get("INVARLOCK_VERIFY_EXIT_CODE")
    if status not in {"0", "7"}:
        return "Verification did not establish integrity. Check the verifier result and approved inputs."
    result = json.loads(Path(os.environ["INVARLOCK_ACTION_VERIFY_OUTPUT"]).read_bytes())
    expected = "pass" if status == "0" else "fail"
    if (
        result.get("format_version") != "invarlock/evidence-pack-verify-v1"
        or result.get("integrity_ok") is not True
        or result.get("policy_verdict") != expected
        or result.get("ok") is not (status == "0")
    ):
        return "Verification status is inconsistent. Inspect the verifier result."
    review = render_evidence(Path(os.environ["INVARLOCK_ACTION_EVIDENCE"]))
    if review.kind != "runtime" or review.pack_manifest_digest != result.get(
        "pack_manifest_digest"
    ):
        return "Evidence changed or its identity is unavailable. Repeat independent verification."
    data = review.insights
    if data["decision"] != expected:
        return "Report and verification decisions differ. Inspect both records."

    # Only fixed native labels and formatted numeric values enter the job summary.
    def code(value: str) -> str:
        return "`" + " ".join(value.replace("`", "").split())[:128] + "`"

    lines = [f"**Integrity verified · Policy {expected}**", ""]
    for metric in data["metrics"]:
        lines.append(
            f"- Baseline {code(metric['baseline'])} → Candidate {code(metric['candidate'])} · Change {code(metric['change'])}"
        )
        for c in metric["checks"]:
            if c["passed"] is not True:
                lines.append(
                    f"- Unmet or unresolved {code(c['name'])} · Observed {code(c['observed'])} · Required {code(c['required'])}"
                )
    lines.append("")
    if data["retest"]:
        lines.append(
            f"Review {len(data['retest'])} suggested cases in the local report. Retest the full schedule before a release decision."
        )
    elif expected == "pass":
        lines.append(
            "Keep the signed receipt. Confirm the intended use before release."
        )
    else:
        lines.append("Review the unmet requirements before considering release.")
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        print(summary())
    except (OSError, ValueError, RuntimeError, ImportError, AttributeError):
        print(
            "Summary unavailable. Inspect the verification output and original receipt."
        )

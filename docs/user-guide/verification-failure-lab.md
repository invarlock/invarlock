# Diagnose verification failures<span id="verification-failure-lab"></span>

> **User guide**
>
> **Outcome:** Reproduce a policy rejection, damaged evidence and trust
> mismatches. Use the exit code and JSON to tell them apart.
>
> **Audience:** Reviewers and CI authors handling failed checks.
>
> **Prerequisites:** A matching checkout and installed core package, Bash,
> `mktemp` and a writable temporary directory. The lab runs offline without a
> model.

Start with a known passing pack. Then change one input at a time. A policy
failure means the verifier completed replay. An input or integrity error
means you have no verified policy result for that attempt.

## Create a test pack with disposable keys<span id="create-a-disposable-valid-transaction"></span>

Start a fresh Bash session in the repository root. Run the Bash blocks in order
in that session. Stop on any unexpected failure. The example uses disposable
keys and a native pack built from recorded results. It never runs a model.
In production, obtain the expected identities and policy [independently](evidence-and-verification.md#prepare-independent-verification-inputs).

```bash
set -eu
WORK_DIR="$(mktemp -d)"
cp -R examples/{inputs,import,policy,trusted-inputs} "$WORK_DIR/"
cp examples/{generate_keys.py,request.yaml,rejected-request.yaml} "$WORK_DIR/"
cd "$WORK_DIR"

python generate_keys.py --output-dir .keys
invarlock evaluate request.yaml --signing-key .keys/evidence-signer.pem

EVIDENCE_SIGNER_FINGERPRINT="$(tr -d '\n' < .keys/evidence-signer.fingerprint)"
BASELINE_ARTIFACT="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["baseline_artifact"])')"
SUBJECT_ARTIFACT="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["subject_artifact"])')"
SCHEDULE="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["canonical_schedule"])')"
BASELINE_RUNTIME='sha256:1111111111111111111111111111111111111111111111111111111111111111'
SUBJECT_RUNTIME='sha256:2222222222222222222222222222222222222222222222222222222222222222'

shared_args=(
  --policy policy/acceptance.json
  --expected-baseline-artifact "$BASELINE_ARTIFACT"
  --expected-subject-artifact "$SUBJECT_ARTIFACT"
  --expected-schedule "$SCHEDULE"
  --expected-subject-runtime "$SUBJECT_RUNTIME"
  --verifier-signing-key .keys/verifier.pem
  --verifier-identity failure-lab-verifier
)

invarlock verify artifacts/evidence "${shared_args[@]}" \
  --expected-baseline-runtime "$BASELINE_RUNTIME" \
  --expected-signer "$EVIDENCE_SIGNER_FINGERPRINT" \
  --receipt accepted.receipt.json --json
```

Confirm that verification exits `0` with `ok: true`, `integrity_ok: true`,
`authenticity: pinned` and `policy_verdict: pass`. Check for a new
`accepted.receipt.json` outside the evidence directory. Keep this control
pack unchanged. Use a fresh workspace to repeat the lab.

## Check the reason for rejection

Define this helper once. It prints the command's JSON and checks both the
[exit code](../reference/cli.md#exit-and-write-behavior) and the reason.
A setup error such as an existing receipt must stop the exercise. The error
fragments below identify these particular fixtures. For production automation,
require successful verification and [inspect the structured result](evidence-and-verification.md#read-the-verification-result).

```bash
expect_rejection() {
  local expected=$1 reason=$2 status=0 result
  shift 2
  result=$("$@" --json) || status=$?
  printf '%s\n' "$result"
  if [ "$status" -ne "$expected" ]; then
    printf 'Expected exit %s, got %s\n' "$expected" "$status" >&2
    return 1
  fi
  python -c '
import json, sys

try:
    result = json.load(sys.stdin)
except json.JSONDecodeError:
    raise SystemExit("Expected a JSON result")
reason = sys.argv[1]
if result["ok"] is not False:
    raise SystemExit("Expected a rejection")
if reason == "policy":
    if result["integrity_ok"] is not True or result["policy_verdict"] != "fail":
        raise SystemExit("Expected intact evidence and a failed policy")
elif not any(reason in error for error in result["errors"]):
    raise SystemExit("Unexpected rejection reason")
' "$reason" <<< "$result"
}
```

## Reproduce each failure

### A verified policy rejection<span id="authentic-policy-rejection"></span>

The candidate misses one of 50 cases. Its accuracy drops from 100% to 98%.
The paired interval's lower bound is about −10.4954 percentage points, below
the allowed −10. The minimum count and interval width checks both pass.

```bash
invarlock evaluate rejected-request.yaml --signing-key .keys/evidence-signer.pem
expect_rejection 7 policy invarlock verify artifacts/rejected-evidence \
  "${shared_args[@]}" \
  --expected-baseline-runtime "$BASELINE_RUNTIME" \
  --expected-signer "$EVIDENCE_SIGNER_FINGERPRINT" \
  --receipt policy-rejected.receipt.json
```

Evaluation publishes the evidence and exits `0`. Verification exits `7`.
Check both `integrity_ok: true` and `policy_verdict: fail`. The signed
receipt in `policy-rejected.receipt.json` records the rejection.

### Wrong evidence signer anchor

```bash
WRONG_SIGNER='sha256:0000000000000000000000000000000000000000000000000000000000000000'
expect_rejection 6 "signer mismatch" invarlock verify artifacts/evidence \
  "${shared_args[@]}" \
  --expected-baseline-runtime "$BASELINE_RUNTIME" \
  --expected-signer "$WRONG_SIGNER" \
  --receipt wrong-signer.receipt.json
```

The signer differs from the required fingerprint. Verification exits `6`
with `authenticity: mismatch`, `integrity_ok: false` and no policy verdict.
The signed receipt records rejection.

### Changed authenticated bytes

```bash
cp -R artifacts/evidence tampered-evidence
chmod u+w tampered-evidence/reports/evaluation.report.json
printf '\n' >> tampered-evidence/reports/evaluation.report.json
expect_rejection 2 "checksum mismatch" invarlock report tampered-evidence
```

Reporting stops before rendering. The changed report no longer matches
its recorded digest. Leave the manifest and checksums intact.

### Extra file in the closed bundle

```bash
cp -R artifacts/evidence extra-file-evidence
chmod u+w extra-file-evidence
touch extra-file-evidence/unexpected.txt
expect_rejection 2 "extra files" invarlock report extra-file-evidence
```

Reporting also exits `2` here, but the error identifies a file outside the
signed inventory. Keep receipts and HTML outside the evidence directory.

### Wrong runtime anchor

```bash
WRONG_RUNTIME='sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff'
expect_rejection 6 "baseline runtime identity does not match caller runtime anchor" \
  invarlock verify artifacts/evidence "${shared_args[@]}" \
  --expected-baseline-runtime "$WRONG_RUNTIME" \
  --expected-signer "$EVIDENCE_SIGNER_FINGERPRINT" \
  --receipt wrong-runtime.receipt.json
```

The signer is still pinned and the pack bytes are unchanged. The recorded
baseline runtime differs from the one the reviewer expects. Verification
exits `6` with `integrity_ok: false`, `assurance_status: not_verified` and
`policy_verdict: null`. The receipt records rejection. Check the independent
runtime identity before retrying. Never copy the pack's digest into the
reviewer's configuration to make the check pass.

### Unauthorized receipt signer

The accepted receipt includes the verifier's public key. Check it against
a deliberately incorrect expected fingerprint. Start Python in the same
working directory and run the block below. It completes silently only if
the reader detects the expected mismatch.

```python
import json
from pathlib import Path

from invarlock.engine import verify_signed_verification_receipt

anchors = json.loads(Path("trusted-inputs/input-digests.json").read_text())
result = verify_signed_verification_receipt(
    Path("accepted.receipt.json"),
    Path("artifacts/evidence"),
    policy_path=Path("policy/acceptance.json"),
    expected_artifact_digests={
        "baseline": anchors["baseline_artifact"],
        "subject": anchors["subject_artifact"],
    },
    expected_schedule_digest=anchors["canonical_schedule"],
    expected_runtime_digests={
        "baseline": "sha256:" + "1" * 64,
        "subject": "sha256:" + "2" * 64,
    },
    expected_pack_signer_fingerprint=Path(
        ".keys/evidence-signer.fingerprint"
    ).read_text(encoding="utf-8").strip(),
    expected_verifier_identity="failure-lab-verifier",
    expected_verifier_fingerprint="sha256:" + "0" * 64,
)
expected = "receipt verifier key does not match caller expectation"
if result.ok or expected not in result.errors:
    raise SystemExit(f"Expected a verifier key mismatch, got {result.errors}")
```

The receipt signature can be valid while authorization fails. Get the expected
verifier fingerprint from a separate trust registry before relying on a receipt.

## Interpret the outcomes

| Input | Check | Expected result |
| --- | --- | --- |
| Control | `verify` exits `0` | Integrity verified and policy passed |
| Exact-match regression | `verify` exits `7` | Integrity verified and policy failed |
| Wrong signer | `verify` exits `6` | Signer mismatch, integrity false, verdict null |
| Wrong runtime | `verify` exits `6` | Signer pinned, integrity false, verdict null |
| Changed report bytes | `report` exits `2` | Checksum mismatch and no report output |
| Extra file | `report` exits `2` | File outside the signed inventory and no report output |
| Wrong receipt key | Python reader returns `ok=False` | Verifier fingerprint mismatch |

The two `report` checks exercise the renderer's input checks. They do not
replay policy. The two `verify` checks that exit `6` show why a matching
signer alone cannot establish integrity. Each signed rejection records a
failed check and cannot authorize acceptance.

Delete the disposable `WORK_DIR` after review. Never run tamper exercises on a
published pack or overwrite a signed receipt that has been distributed.

Continue with [Verify evidence and receipts](evidence-and-verification.md) for the
full trust model and [Troubleshoot a comparison](troubleshooting.md) for production
recovery.

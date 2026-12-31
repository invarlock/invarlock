# Verify evidence and receipts<span id="evidence-and-verification"></span>

> **User guide**
>
> **Outcome:** Verify the evidence, check a signed receipt and render a
> report.
>
> **Audience:** Verifiers and decision owners reviewing a comparison.
>
> **Prerequisites:** The complete evidence directory and independent trust
> inputs for its format. To issue a receipt, use a separate verifier identity
> and key.

Obtain the signed evidence directory from the evaluator. Get the trust
inputs independently. The verifier checks the evidence and can issue a signed
receipt. The HTML report helps you read the result.

Choose the verification procedure by the evidence you received.

| Evidence | What to check |
| --- | --- |
| [Native pack v1](https://github.com/invarlock/invarlock/blob/main/contracts/evidence_pack.schema.json) for exact match, NLL or a deterministic extension | Follow this guide for the artifact, schedule and runtime bindings. |
| [Captured pack v2](captured-results.md#signed-handoff) | Use the captured run and request pins and the corresponding receipt. |
| [Judge evidence](../reference/judge-measurements.md#replay-authentication-and-acceptance) | Use the judge recipient policy for native, captured and frozen-answer requests. Native evidence also retains the runtime capture. |

The steps below apply to native packs from `run` or `import`. A judge
receipt or captured receipt cannot authorize native pack acceptance.
For a required judge on the same captured answers, use the
[combined evidence checks](../reference/evidence-sets.md).

## Follow the evidence from evaluation to review<span id="artifact-lifecycle-at-a-glance"></span>

| Role | What to keep |
| --- | --- |
| Evaluator | The complete signed `evidence/` directory. Send it unchanged. |
| Verifier | A separate signed `verification.receipt.json` tied to the pack, independent inputs and decision. |
| Reader | The original evidence and receipt. Regenerate `evidence.html` when you want a readable summary. |

You can render a report without issuing a receipt. When you need a
recipient's decision, verify the evidence or check that recipient's receipt.

## Inspect the evidence directory<span id="canonical-evidence-layout"></span>

Use the [native file inventory](../reference/artifacts.md#directory-layout)
to locate the evidence. Start with these files.

| To inspect | Open |
| --- | --- |
| Claimed contents and signer | `manifest.json` and `manifest.signature.json` |
| Evaluation intent | `request.json` and the identity files in `inputs/` |
| Cases and expected answers | `schedule/runtime-behavioral-schedule.json` |
| What each provider recorded | The two sets of files in `providers/` and side reports in `runs/` |
| Paired scores and outcome | `records/paired-records.json` and `reports/evaluation.report.json` |

The verifier checks the entire inventory, including `checksums.sha256`
and any declared observations. Extra files, missing entries, altered
bytes and symbolic links can invalidate the pack. Recover the original
instead of editing a signed file.

## What the signature proves<span id="evidence-signature"></span>

The evidence signature proves that one Ed25519 key signed the manifest and that
the manifest binds the bundle bytes. It does not establish that the signer was
authorized, that a runtime actually executed as described, or that submitted
measurements are true. Those questions require independent trust anchors,
provider controls, and review.

The fingerprint combines a literal `sha256:` prefix with the 64 lowercase
hexadecimal digits of the digest of the raw public key.

```text
"sha256:" + sha256(raw_ed25519_public_key_bytes).hexdigest()
```

It is not the hash of a PEM or DER file. Obtain the expected fingerprint from a
trusted key registry or authenticated handoff, never from the submitted bundle.

## Prepare independent verification inputs<span id="independent-verification-inputs"></span>

Use the [independent sources below](#obtain-each-anchor-independently)
for the policy, both artifact identities, both runtime digests, the schedule
and the evidence signer. If either side uses `llama_cpp` or `vllm_offline`,
include the normalized-request digest with `--expected-request-digest`.
A request pin is optional for other providers.

Use a stable verifier identity, a separate Ed25519 signing key and a
new receipt path outside the evidence directory.

Run this example from `examples/` after signing the bundled import. The
artifact and schedule digests come from `trusted-inputs/input-digests.json`.
Set `EVIDENCE_SIGNER_FINGERPRINT` from the signer's trusted public key.

```bash
invarlock verify artifacts/evidence/ \
  --policy policy/acceptance.json \
  --expected-baseline-artifact sha256:a42368dfc967f48cebd2e05805e0d6f3467be592257c1e4a41608f405872557e \
  --expected-subject-artifact sha256:d5581534ea53bc92c68c48aa69ea2f9bd316d300074f46cdbdc3cdd3d67d3e37 \
  --expected-schedule sha256:adf6af826b0a72ee32a9d5a156144d716afe93bb280a763a56076f1554e223bf \
  --expected-baseline-runtime sha256:1111111111111111111111111111111111111111111111111111111111111111 \
  --expected-subject-runtime sha256:2222222222222222222222222222222222222222222222222222222222222222 \
  --expected-signer "$EVIDENCE_SIGNER_FINGERPRINT" \
  --receipt verification.receipt.json \
  --verifier-signing-key .keys/verifier.pem \
  --verifier-identity local-example-verifier
```

Equivalent environment variables exist for the policy, artifact, schedule,
runtime, evidence-signer, verifier-key, and verifier-identity inputs. Supplying
explicit arguments makes a recorded invocation easier to review. `--receipt`
is kept explicit because its output is transaction-specific.

For routine use, place the same independent values in a closed
`invarlock/trust-inputs-v1` profile and replace the explicit trust options with
`--trust-profile trust/trust-inputs.json`. Environment variables cannot
override a profile, and the signed receipt records its canonical digest.

### Obtain each anchor independently

| Verify input | Good source | Circular source to avoid |
| --- | --- | --- |
| Policy file | Authorized configuration or immutable policy distribution | `inputs/policy.json` copied from the submitted pack |
| Artifact-identity digests | Approved build or artifact-registry record over the canonical provider identity bytes | Baseline or subject digest read from the submitted manifest |
| Canonical schedule digest | Approved evaluation-plan record over the exact canonical schedule bytes | Dataset digest read from the submitted manifest |
| Runtime digests | Pinned image build or deployment record | Runtime manifest inside the pack |
| Normalized-request digest (required for `llama_cpp` or `vllm_offline`) | Independently reviewed normalized request or approved preflight record | Request digest copied from the submitted pack |
| Evidence-signer fingerprint | Authorized signer registry or authenticated handoff | Public key embedded in the pack signature |
| Verifier key and identity | Verifier-owned configuration | Values proposed by the evidence signer |

Independent does not necessarily mean a different storage product. It means
the submitter cannot rewrite both the evidence and the value intended to check
it as one transaction.

## What verification replays

The verifier takes a snapshot before replay. It checks the inventory,
canonical JSON, checksums and signature, then compares the signer,
identities, schedule, runtime digests, policy and any required request
digest with independent inputs.

The verifier reconstructs scores from both observations. For an authorized
deterministic extension it runs the scorer twice and compares the results.
It rebuilds the report, including all configured count, interval and
accuracy checks, and signs the result together with the supplied anchors.

Multiple verifiers may independently obtain the same policy bytes bound into
the pack and issue receipts under their own verifier identities and keys. If a
verifier's policy digest does not equal the policy bound into this evidence
version, verification rejects the bundle instead of silently reinterpreting it.
Applying different policy bytes requires a new evidence transaction.

## Read the verification result

Text output separates evidence integrity from the policy decision. A replayed
policy rejection includes observed and required values for failed checks and
the signed receipt path. Evidence, receipt and HTML paths remain complete
logical lines even on narrow terminals.

Use `--json` in automation. A successful result includes the core verifier
fields plus the receipt path and verifier identity. Check the structured
fields instead of matching fragments of terminal output:

```json
{
  "ok": true,
  "integrity_ok": true,
  "reports_verified": true,
  "verification_scope": "paired_comparison",
  "assurance_status": "verified",
  "policy_verdict": "pass",
  "authenticity": "pinned",
  "signed_receipt": "verification.receipt.json",
  "verifier_identity": "local-example-verifier"
}
```

The example omits format, anchor, warning and error details. Interpret the
status and fields together.

| Native result | Next action |
| --- | --- |
| Exit `0`, intact evidence, signer pinned and policy passed | Validate and retain the signed receipt. Review whether the schedule fits the release. |
| Exit `7`, `integrity_ok: true` and `policy_verdict: fail` | Preserve the verified rejection. Read the observed and required values of each failed check. |
| Integrity failure | Set the submission aside. Diagnose the first failed check. There may be a signed rejection receipt. |
| Verification stopped before signing | Correct the input or structural problem. Choose a fresh receipt path for the next attempt. |

An existing receipt alone cannot tell you whether this attempt succeeded.

## Read the signed receipt<span id="signed-receipt"></span>

The signed statement binds the pack manifest digest to the independent
policy, artifact, schedule, runtime and evidence-signer expectations. It also
records the integrity and policy outcomes, verifier identity and verifier-key
fingerprint. The signature includes the verifier public key.

When you pin the request, the native receipt uses v2 and includes that
anchor. Otherwise it uses v1. A recorded trust-profile digest is a separate
field in either version.

The receipt destination must be outside the evidence directory and must not
already exist. It is written read-only. A failed verification can still produce
a valid rejection receipt. The command then exits nonzero.
Validate the verifier fingerprint independently before relying on the receipt.

### Validate a receipt<span id="validate-a-received-receipt"></span>

Use the Python API to authenticate the receipt against your own trust inputs.
This example covers a native v1 receipt issued without a trust profile.
For v2 or a trust profile, include the additional digests described below.

```python
from pathlib import Path

from invarlock.engine import verify_signed_verification_receipt

verification = verify_signed_verification_receipt(
    Path("verification.receipt.json"),
    Path("evidence"),
    policy_path=Path("trusted/acceptance.json"),
    expected_artifact_digests={
        "baseline": "sha256:" + "5" * 64,
        "subject": "sha256:" + "6" * 64,
    },
    expected_schedule_digest="sha256:" + "7" * 64,
    expected_runtime_digests={
        "baseline": "sha256:" + "1" * 64,
        "subject": "sha256:" + "2" * 64,
    },
    expected_pack_signer_fingerprint="sha256:" + "3" * 64,
    expected_verifier_identity="release-verifier",
    expected_verifier_fingerprint="sha256:" + "4" * 64,
)

if not verification.ok or verification.statement is None:
    raise RuntimeError(verification.errors)
if not verification.statement["verdict"]["ok"]:
    raise SystemExit("authenticated receipt records a rejection")
```

The placeholders must come from independently maintained trust configuration.
The function binds the receipt to the supplied pack manifest, policy bytes,
artifact and schedule digests, runtime digests, evidence-signer fingerprint,
verifier identity, and verifier fingerprint. It does not discover authorization
from the receipt itself. Its `ok` authenticates the statement, including an
authentic rejection; separately require `statement.verdict.ok` for acceptance.

Supply `expected_request_digest` for every v2 native receipt. Omit it
for v1. When receipt issuance used a trust profile, also supply its
independently obtained `expected_trust_profile_digest`. Omitting that argument
expects a receipt with no recorded profile digest, as produced with explicit
trust options; it does not disable the profile check.

## Generate and interpret the report<span id="report-semantics"></span>

```bash
invarlock report artifacts/evidence/
invarlock report artifacts/evidence/ --html evidence.html --explain
```

Start with the policy result. In HTML, compare each limit with its observed
value. Check both sample requirements if present. Exact match can also
require minimum accuracy on both sides. Expand the details to inspect
the scorer, paired interval, observed losses, input identities and
policy digest.

The report checks the pack and its embedded signature. The individual
render command above does not pin the signer to your authorized list or
read a nearby receipt. Display rounding, case suggestions and exploratory
scores leave the verdict unchanged.

For individual native and captured outputs, `report --json` returns
`invarlock/evidence-report-v2` and identifies requested, written and failed
files. A successful render exits `0` even for a failed policy. Package mode
has a separate result and can include a supplied receipt snapshot.
See [reporting and acceptance](../reference/reports.md#report-rendering-and-recipient-acceptance)
and the [CLI output rules](../reference/cli.md#report).

## Store and transfer the evidence<span id="store-and-transfer"></span>

Keep the immutable records together:

```text
review/
├── evidence/                    # signed canonical evidence bundle
├── verification.receipt.json   # verifier-signed decision and anchors
└── evidence.html               # optional, regenerable view
```

Transfer the evidence and public anchors, never either private key. Preserve the
directory structure and file bytes. Archive transport hashes if your storage
system supplies them, but do not substitute a transport archive hash for
InvarLock's internal verification.

### Handoff checklist

- [ ] Send the intact pack and its comparison or release identifier.
- [ ] Check that the transfer includes no private keys or unintended sensitive data.
- [ ] Obtain the [independent inputs](#obtain-each-anchor-independently).
      A verifier also needs a new receipt destination.
- [ ] For a received receipt, obtain the expected verifier identity and
      fingerprint. Include the request digest for v2 and the profile digest
      if the verifier used a trust profile.
- [ ] Validate the received bytes again after transfer and read the signed
      verdict before acting.

## Recover from verification failures<span id="failure-and-recovery-rules"></span>

- **Never patch a signed bundle.** Recover the original immutable copy or
  produce a new transaction.
- **Never reuse a receipt path.** Signed acceptance and rejection records are
  no-clobber.
- **Never substitute embedded anchors.** Fix the external configuration or
  reject the submission.
- **Never apply a new policy to an old report.** A policy change requires new
  evidence because the policy identity and canonical report are bound.
- **Never hide a failed attempt by overwriting it.** Follow the review process
  for retention and record each attempt, even if the comparison ID repeats.
- **Never put HTML or receipts inside evidence.** Extra files make the closed
  inventory fail.

## Acceptance checklist

Before relying on a result, confirm:

- the command exited with the expected status;
- a signed receipt exists outside the bundle;
- the receipt verifier identity and fingerprint match an independent registry;
- policy, artifact, schedule, and both runtime anchors came from the decision
  authority;
- the evidence-signer fingerprint was pinned independently;
- no verification error was waived;
- the metric and threshold match the intended claim; and
- the report's scope is not being generalized beyond this schedule, artifacts,
  runtimes, and policy.

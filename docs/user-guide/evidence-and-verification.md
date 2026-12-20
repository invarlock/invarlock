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

The steps below apply to native packs from `run` or `import`. A judge receipt
or captured receipt cannot authorize native pack acceptance.

## Follow the evidence from evaluation to review<span id="artifact-lifecycle-at-a-glance"></span>

```text
closed request
    |
    | evaluate + evidence-signing key
    v
immutable evidence/  ----------------------+
    |                                       |
    | verify + independent anchors          | report
    v                                       v
verification.receipt.json               evidence.html
```

The evidence directory is the only signed evaluation artifact. The receipt is a
separate verifier statement. HTML is a reproducible view.

## Inspect the evidence directory<span id="canonical-evidence-layout"></span>

A completed bundle contains fixed roles similar to:

```text
evidence/
├── manifest.json
├── checksums.sha256
├── manifest.signature.json
├── request.json
├── inputs/
│   ├── baseline.json
│   ├── subject.json
│   ├── baseline_runtime.json
│   ├── subject_runtime.json
│   ├── dataset.json
│   └── policy.json
├── schedule/
│   └── runtime-behavioral-schedule.json
├── providers/
│   ├── baseline/...
│   └── subject/...
├── runs/
│   ├── baseline/report.json
│   └── subject/report.json
├── records/
│   └── paired-records.json
└── reports/
    └── evaluation.report.json
```

The schema pins the allowed paths. The signed manifest binds the normalized
request, every input identity, schedule, policy, provider material, paired
records, canonical report, and checksum inventory. Unexpected, missing,
non-canonical, changed, or symbolic-link-backed files fail verification.

For the exact file-by-file contract, see
[Evidence artifacts](../reference/artifacts.md). A normal user should not
construct or repair this directory by hand; `evaluate` creates and signs it.

## What the signature proves<span id="evidence-signature"></span>

The evidence signature proves that one Ed25519 key signed the manifest and that
the manifest binds the bundle bytes. It does not establish that the signer was
authorized, that a runtime actually executed as described, or that submitted
measurements are true. Those questions require independent trust anchors,
provider controls, and review.

The evidence-signer fingerprint is:

```text
sha256(EVIDENCE_SIGNER_PUBLIC_KEY_RAW_ED25519_BYTES)
```

It is not the hash of a PEM or DER file. Obtain the expected fingerprint from a
trusted key registry or authenticated handoff, never from the submitted bundle.

## Prepare independent verification inputs<span id="independent-verification-inputs"></span>

The verifier supplies all acceptance authority from outside the evidence:

1. exact policy bytes;
2. expected baseline artifact-identity digest;
3. expected subject artifact-identity digest;
4. expected canonical schedule digest;
5. expected baseline runtime digest;
6. expected subject runtime digest;
7. expected evidence-signer fingerprint;
8. expected normalized-request digest when either side uses `llama_cpp`;
9. a new receipt destination;
10. an independent Ed25519 verifier key; and
11. a stable verifier identity.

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
| Normalized-request digest (required for GGUF) | Independently reviewed normalized request or approved preflight record | Request digest copied from the submitted pack |
| Evidence-signer fingerprint | Authorized signer registry or authenticated handoff | Public key embedded in the pack signature |
| Verifier key and identity | Verifier-owned configuration | Values proposed by the evidence signer |

Independent does not necessarily mean a different storage product. It means
the submitter cannot rewrite both the evidence and the value intended to check
it as one transaction.

## What verification replays

The verifier:

- snapshots the evidence without trusting manifest-controlled paths;
- validates the closed manifest and signature structures;
- pins the evidence-signing public key to the external fingerprint;
- verifies checksums, inventory, canonical JSON, and signature bytes;
- compares both artifact identities and the canonical schedule to external
  digests;
- compares exact external policy bytes to the bound policy digest;
- compares both provider runtime identities to external runtime digests;
- validates artifact, provider, observation, schedule, and report cross-bindings;
- re-derives every built-in paired score from typed observation facts or,
  when selected, replays an explicitly authorized deterministic scorer twice;
- recomputes the metric, its paired interval, threshold comparison, optional
  count/width and exact-match side-accuracy qualification, and report; and
- signs the complete result and caller-supplied anchors with the verifier key.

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

The real output contains additional format, anchor, warning, error, and signer
details. Treat the example as a field guide, not a replacement schema.

| Exit/result | Interpretation | Action |
| --- | --- | --- |
| Exit `0`, `ok: true`, integrity true, policy pass, signer pinned | Scoped verification passed | Validate and retain the signed receipt. |
| Nonzero, integrity true, policy fail | Evidence replayed, but the finite-schedule acceptance rule failed | Retain rejection when useful; do not call it an accepted result. |
| Nonzero, integrity false | Bundle or semantic binding could not be trusted | Quarantine the submission and diagnose the earliest integrity error. |
| Receipt exists but command failed | The verifier may have signed a rejection | Validate the receipt and inspect its signed verdict; existence alone is not success. |
| Command failed before receipt exists | Verification did not reach a signable result | Fix the structural or input problem and use a new receipt path. |

## Read the signed receipt<span id="signed-receipt"></span>

The receipt is canonical JSON containing:

- the evidence manifest digest;
- external policy digest;
- baseline and subject artifact anchors and canonical schedule anchor;
- baseline and subject runtime anchors;
- expected evidence-signer fingerprint;
- the normalized-request anchor when either side uses `llama_cpp`;
- verifier identity and verifier-key fingerprint;
- integrity and policy verdicts; and
- an Ed25519 signature plus the verifier public key.

The receipt destination must be outside the evidence directory and must not
already exist. It is written read-only. A failed verification can still produce
a valid receipt that records the rejection; the command then exits nonzero.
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

Supply `expected_request_digest` when validating a v2 native receipt, including
GGUF evidence. When receipt issuance used a trust profile, also supply its
independently obtained `expected_trust_profile_digest`. Omitting that argument
expects a receipt with no recorded profile digest, as produced with explicit
trust options; it does not disable the profile check.

## Generate and interpret the report<span id="report-semantics"></span>

```bash
invarlock report artifacts/evidence/
invarlock report artifacts/evidence/ --html evidence.html --explain
```

`report` authenticates the bundle's internal integrity and embedded evidence
signature before rendering. It shows:

- comparison identifier, built-in metric or scorer identity, and record count;
- baseline and subject means;
- exact-match delta, normalized-NLL ratio, or scorer-extension delta;
- the metric-specific paired interval;
- paired exact-match regressions, improvements, exact McNemar probability, and
  Newcombe 95% interval when exact match is selected;
- sample qualification showing the required and observed paired count and
  interval width when the policy enables those coupled controls;
- side-accuracy qualification showing the required floor and both observed
  exact-match means when the policy enables that independent control;
- a token-weighted perplexity interpretation when normalized-NLL tokenizer and
  token-count facts are comparable;
- the scorer binding and deterministic per-side replay when a scorer extension
  is selected;
- policy limit and the verdict formed from the conservative bound plus any
  configured count, precision, and side-accuracy requirements;
- policy digest; and
- evidence-signer fingerprint.

The HTML starts with the recorded policy decision and named baseline and
subject. Each configured check shows its own status; expandable sections hold
exact values, identities and technical details. Display rounding does not
change the underlying evidence. The self-contained report works offline.
`report --json` returns `invarlock/evidence-report-v2` for every native and
captured output selection, including default and HTML-only calls, with requested,
written and failed output details. All destinations are no-clobber
and must remain outside evidence. A successful render exits `0` for both
passing and failing recorded policies. See the
[report reference](../reference/reports.md) for output contracts and partial-write
recovery.

Use the report to inspect the comparison and verification to establish
acceptance under independent anchors. Reporting checks the embedded signature
without pinning the signer to an independent allowlist or validating a receipt.
See [rendering and recipient acceptance](../reference/reports.md#report-rendering-and-recipient-acceptance)
for the distinction.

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

The evaluation handoff contains:

- the complete immutable evidence directory;
- the comparison or release identifier needed by the decision process; and
- no private signing key.

The verifier obtains elsewhere:

- the policy file;
- expected baseline and subject artifact-identity digests;
- expected canonical schedule digest;
- expected baseline and subject runtime digests;
- expected evidence-signer fingerprint;
- expected normalized-request digest when either side uses `llama_cpp`;
- its own identity and private key; and
- a new receipt destination.

The receipt verifier obtains elsewhere:

- expected verifier identity and fingerprint;
- the same policy, artifact, schedule, runtime, and evidence-signer anchors
  named by the receipt; and
- the request anchor for a v2 native receipt and, when required, the expected
  verifier trust-profile digest.

After transport, rerun receipt validation against the received evidence and
anchors. Do not rely solely on a successful check performed before transfer.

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
  for retention, classification, and a new comparison identifier.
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

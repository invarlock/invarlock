# Verify evidence in CI<span id="ci-integration"></span>

> **User guide**
>
> **Outcome:** Gate a GitHub Actions job on independent verification of a
> native `invarlock/evidence-pack-v1` directory.
>
> **Audience:** Release engineers and verifier operators.
>
> **Prerequisites:** The pack, a matching InvarLock installation, an
> independent policy and trust anchors, and a verifier key kept outside the
> pack.

Use the InvarLock evidence gate to check a native evidence pack against
verifier-controlled inputs. A successful check produces a signed receipt
and an HTML report. A failed check follows a separate upload path.

The action runs the same public transactions documented by the
[CLI reference](../reference/cli.md):

1. `invarlock verify EVIDENCE` authenticates and replays the bundle using the
   supplied artifact identities, schedule, policy, runtime digests, and
   evidence-signer fingerprint plus the normalized-request digest required for
   GGUF evidence, then writes a verifier-signed receipt.
2. Only after verification exits `0`, `invarlock report EVIDENCE --html PATH --explain`
   renders the report without changing the evidence.
3. The action selects the [upload contents](#check-the-outputs-and-status) by verifier
   exit status. It never uploads the verifier private key.

The job summary separates integrity from the policy decision. After a completed
verification (exit 0 or 7), the action checks that the report still identifies
the verified manifest. It shows the baseline, candidate, change, unresolved
checks and a suggested next step. It omits individual answers and case IDs.
When verification cannot establish integrity, start with the verifier output.
The summary never changes the exit status or substitutes for the signed receipt.

This action and its deployment consumer are native pack-v1 integrations.
Captured packs and judge evidence use different trust and receipt contracts;
use the [captured CI workflow](captured-results.md#run-preflight-and-local-ci-checks) or
[judge recipient workflow](../reference/judge-measurements.md) for those families.

## Read job summaries for other evidence types<span id="summaries-for-captured-comparisons-judges-and-evidence-sets"></span>

Run `invarlock verify` with the usual independent inputs in GitHub Actions.
The CLI appends a summary to the runner's step summary file automatically,
including when you use `--json`. It separates integrity, replay, policy and
recipient acceptance. A verified regression still exits 7. A passing
advisory judge alone does not establish acceptance.

After a completed verification, the summary checks the reported evidence
identity and decision against the verification result. It shows up to six
results in report order with recognized numeric changes and unmet or
unresolved checks. Open the local report for names, custom units and
individual cases. The summary omits submitted labels, answers, case IDs,
paths and raw errors. If the runner's summary file is unavailable, the
verification output, receipt and exit status still apply.

## Set the action inputs<span id="inputs"></span>

Every trust input must come from verifier-controlled configuration rather than
from the submitted evidence directory.

| Input | Required | Purpose |
| --- | --- | --- |
| `evidence` | Yes | Immutable `invarlock/evidence-pack-v1` directory to review |
| `policy` | Yes | Independently approved acceptance-policy JSON |
| `expected-baseline-artifact` | Yes | Approved baseline artifact-identity digest |
| `expected-subject-artifact` | Yes | Approved subject artifact-identity digest |
| `expected-schedule` | Yes | Approved canonical schedule digest |
| `expected-baseline-runtime` | Yes | Approved baseline outer-image digest |
| `expected-subject-runtime` | Yes | Approved subject outer-image digest |
| `expected-signer` | Yes | Authorized Ed25519 evidence-signer fingerprint |
| `expected-request-digest` | For GGUF | Approved normalized-request digest; required when either side uses `llama_cpp` |
| `verifier-signing-key` | Yes | Path to the verifier-owned private-key file |
| `verifier-identity` | Yes | Stable identity recorded in the signed receipt |
| `python` | No | Python executable; defaults to `python` |
| `receipt-output` | No | Signed receipt path outside evidence |
| `verify-output` | No | Machine-readable verification-result path |
| `html-output` | No | Self-contained HTML report path outside evidence |
| `artifact-name` | No | Name of the uploaded workflow artifact |
| `fail-on-verify` | No | Whether a nonzero verifier result fails the job; defaults to `true` |

Output paths are no-clobber. Use new names for every review attempt and keep
all three outside the signed evidence directory. The policy and verifier key
must also resolve outside evidence; the action refuses an unsafe layout before
it renders or uploads any review artifact. Path inputs must be plain paths:
control characters, leading or trailing whitespace, and upload-pattern
characters (`*`, `?`, `[`, `]`, `{`, `}`, `!`, `~`, `\`, and `#`) are
rejected so the artifact uploader cannot expand one approved path into
additional files.
The submitted evidence must also be a real directory with no symbolic links;
this is checked before any failed-review material becomes uploadable.

## Add the verification workflow<span id="complete-workflow"></span>

This example assumes an earlier evaluation job or a controlled checkout placed
the submitted pack at `incoming/evidence`. Store the verifier private key as a
GitHub Actions secret. Store the expected artifact, schedule, runtime, and
evidence-signer anchors as protected environment variables or retrieve them
from an independently managed approval system.

Replace `PINNED_INVARLOCK_COMMIT` with the full SHA of the reviewed InvarLock commit.

The example selects Ubuntu 26.04 explicitly to avoid an automatic operating-system
upgrade through the moving `ubuntu-latest` label. This pins the OS release, not
the complete runner image; installed tools still receive image updates.

```yaml
name: Verify InvarLock evidence

on:
  workflow_dispatch:

permissions:
  contents: read

jobs:
  verify-evidence:
    runs-on: ubuntu-26.04
    environment: release-review
    steps:
      - name: Use disk-backed temporary storage
        run: printf 'TMPDIR=%s\n' "$RUNNER_TEMP" >> "$GITHUB_ENV"
      - name: Check out review inputs
        uses: actions/checkout@9c091bb21b7c1c1d1991bb908d89e4e9dddfe3e0

      - name: Set up Python
        uses: actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1
        with:
          python-version: "3.13"

      - name: Install the pinned verifier environment
        run: |
          python -m pip install --require-hashes \
            -r review/requirements/invarlock-verifier.txt

      - name: Materialize the verifier key
        env:
          VERIFIER_KEY_PEM: ${{ secrets.INVARLOCK_VERIFIER_KEY_PEM }}
        run: |
          umask 077
          printf '%s\n' "$VERIFIER_KEY_PEM" > "$RUNNER_TEMP/invarlock-verifier.pem"

      - name: Authenticate the acceptance policy
        env:
          EXPECTED_POLICY_SHA256: ${{ vars.INVARLOCK_POLICY_SHA256 }}
        run: |
          python - <<'PY'
          import hashlib
          import os
          from pathlib import Path

          policy = Path("policy/acceptance.json").read_bytes()
          observed = "sha256:" + hashlib.sha256(policy).hexdigest()
          if observed != os.environ["EXPECTED_POLICY_SHA256"]:
              raise SystemExit("acceptance policy digest mismatch")
          PY

      - name: Verify and render evidence
        uses: invarlock/invarlock/.github/actions/invarlock-report-gate@PINNED_INVARLOCK_COMMIT
        with:
          evidence: incoming/evidence
          policy: policy/acceptance.json
          expected-baseline-artifact: ${{ vars.INVARLOCK_BASELINE_ARTIFACT_DIGEST }}
          expected-subject-artifact: ${{ vars.INVARLOCK_SUBJECT_ARTIFACT_DIGEST }}
          expected-schedule: ${{ vars.INVARLOCK_SCHEDULE_DIGEST }}
          expected-baseline-runtime: ${{ vars.INVARLOCK_BASELINE_RUNTIME_DIGEST }}
          expected-subject-runtime: ${{ vars.INVARLOCK_SUBJECT_RUNTIME_DIGEST }}
          expected-signer: ${{ vars.INVARLOCK_EVIDENCE_SIGNER_FINGERPRINT }}
          expected-request-digest: ${{ vars.INVARLOCK_REQUEST_DIGEST }}
          verifier-signing-key: ${{ runner.temp }}/invarlock-verifier.pem
          verifier-identity: release-verifier
          receipt-output: reports/invarlock/verification.receipt.json
          verify-output: reports/invarlock/verification.result.json
          html-output: reports/invarlock/evidence.html
          artifact-name: candidate-invarlock-evidence
```

The verifier-owned requirements file must pin the complete verifier dependency
closure and carry hashes verified against the intended release artifacts; a
version constraint alone is not a supply-chain identity. For a released action,
use that release's pinned immutable commit SHA. A tag is easier to read but a
full commit pin makes action-source substitution visible in review.
`INVARLOCK_POLICY_SHA256` must likewise be a protected verifier-owned digest,
not a value read from the submitted checkout.
`INVARLOCK_REQUEST_DIGEST` is required when either evidence side uses
`llama_cpp`; omit `expected-request-digest` for a non-GGUF workflow that does
not maintain this additional anchor.

## Protect deployment approval<span id="protected-deployment-approval"></span>

A successful verification job is necessary but is not, by itself, a portable
deployment authorization. The deployment job must consume the uploaded signed
receipt, reauthenticate it against production-owned verifier and policy
anchors, and deploy only the exact candidate bound by that receipt.

The maintained
[`deployment-approval.yml`](https://github.com/invarlock/invarlock/blob/main/examples/ci/standalone-consumer/.github/workflows/deployment-approval.yml)
example implements that separation:

1. `verify-evidence` runs in the protected `release-review` environment and
   uploads the evidence plus its signed verifier receipt.
2. `deploy-candidate` depends on that successful job and enters a separate
   protected `production` environment.
3. The deployment job downloads the artifact and runs
   `review/verify_deployment_receipt.py` against production-owned approval
   inputs. The helper authenticates the receipt signature, verifier identity
   and fingerprint, evidence signer, artifact identities, schedule, runtimes,
   and policy digest.
4. The production-owned deployment adapter resolves or recomputes the candidate
   identity and requires it to equal `artifact_digests.subject` in the emitted
   `invarlock/deployment-approval-v1` record. Only then does the workflow invoke
   the deployment command with that same record.

The complete approval-input JSON is materialized from protected production
configuration. It must not be generated from the downloaded evidence, receipt,
or verification job outputs. The checked-in test exercises the accepted path
and rejects changed verifier and policy anchors. A mutable candidate path or
tag is not enough: the deployment adapter must enforce the approved InvarLock
artifact identity to close the time-of-check/time-of-use boundary.

## Check the outputs and status<span id="outputs-and-status"></span>

The default action outputs are:

```text
reports/invarlock/
├── evidence.html
├── verification.receipt.json
└── verification.result.json
```

A successful review uploads these files and the submitted evidence directory.

| Output | Authority |
| --- | --- |
| Evidence directory | Signed canonical evidence and comparison report |
| `verification.result.json` | Machine-readable result for this verifier run |
| `verification.receipt.json` | Verifier-signed decision and independent anchors |
| `evidence.html` | Reproducible HTML report; not an acceptance record |

If verification exits nonzero, the action skips rendering. Only the verification
JSON is eligible for upload under the name ending in `-verification-failure`.
An unsafe path layout prevents upload. A rejection receipt can exist locally
without being included in the failure artifact.

With the default `fail-on-verify: true`, a nonzero verifier exit fails the job
after artifact collection. Require job success and
[validate the signed receipt](../reference/api-guide.md#verify-a-signed-receipt)
before deploying. An uploaded artifact alone cannot establish acceptance.

## Protect trust inputs and secrets<span id="trust-and-secret-handling"></span>

- Never derive `expected-signer` from `manifest.signature.json` in the pack.
- For GGUF evidence, never derive `expected-request-digest` from the submitted
  normalized request.
- Never copy either expected runtime digest from the submitted runtime
  manifests.
- Do not upload or cache the verifier private key.
- Protect the policy, anchor variables, environment approvals, and workflow
  revision from the evidence-signing role.
- Retain failed attempts according to the review policy; use fresh receipt and
  report paths for a retry.
- Validate a received receipt against the expected verifier identity and
  fingerprint before another system relies on it.
- Reauthenticate the signed receipt in the deployment environment; do not
  treat job dependency, artifact presence, HTML, or unsigned verification JSON
  as deployment authority.

Continue with [Verify evidence and receipts](evidence-and-verification.md) for the
handoff and receipt verifier rules and [Manage signing keys](key-management.md) for
rotation and incident response.

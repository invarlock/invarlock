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

The InvarLock evidence gate checks a native pack against verifier-controlled
inputs. Keep the default `fail-on-verify: true` for a required check. Review
the [uploaded files and status](#check-the-outputs-and-status) before relying
on a result.

| Verifier exit | Meaning for a native pack | Action behavior |
| --- | --- | --- |
| `0` | Verified and passed | Render HTML and upload the pack, signed receipt, verification JSON and report. |
| `7` | Verified and failed policy | Skip HTML. Upload only the verification JSON. A signed rejection receipt can remain on the runner. |
| Other nonzero | No verified pass | Skip HTML. Only verification JSON is eligible for upload, and only after layout checks pass. |

The gate runs [`invarlock verify`](../reference/cli.md) with explicit
anchors and a verifier signing key. After a completed verification
(exit `0` or `7`), the summary checks the report's manifest identity and
decision against the result. It shows the baseline, candidate, change and
unresolved checks without listing answers or case IDs. A path in the
summary identifies a configured destination. Check the uploaded files
to see what was actually produced.

The action accepts native v1 packs. For other evidence families, use the
[captured CI workflow](captured-results.md#run-preflight-and-local-ci-checks)
or [judge recipient workflow](../reference/judge-measurements.md).

## Read job summaries for other evidence types<span id="summaries-for-captured-comparisons-judges-and-evidence-sets"></span>

Run `invarlock verify` with the usual independent inputs in GitHub Actions.
The CLI appends a summary to the runner's step summary file automatically,
including when you use `--json`. It separates integrity, replay, policy and
recipient acceptance. A verified regression still exits 7. A passing
advisory judge alone does not establish acceptance.

After a completed verification, the summary checks the reported evidence
identity and decision against the verification result. It shows up to six
results in report order with recognized numeric changes and unmet or
unresolved checks. For captured likelihood comparisons, it shows both
losses in nats per byte and the candidate-to-baseline ratio. When the
ratio check fails, compare the reported upper bound with the allowed
maximum. Open the local report for names, custom units and individual
cases. The summary omits submitted labels, answers, case IDs,
paths and raw errors. If the runner's summary file is unavailable, the
verification output, receipt and exit status still apply.

## Set the action inputs<span id="inputs"></span>

Keep every trust input in verifier-controlled configuration outside the
submitted evidence directory.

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
| `expected-request-digest` | For `llama_cpp` or `vllm_offline` on either side | Approved normalized-request digest |
| `verifier-signing-key` | Yes | Path to the verifier-owned private-key file |
| `verifier-identity` | Yes | Stable identity recorded in the signed receipt |
| `python` | No | Python executable, default `python` |
| `receipt-output` | No | Signed receipt path outside evidence |
| `verify-output` | No | Machine-readable verification-result path |
| `html-output` | No | Self-contained HTML report path outside evidence |
| `artifact-name` | No | Name of the uploaded workflow artifact |
| `fail-on-verify` | No | Fail the job on a nonzero verifier status, default `true` |

Use three new, distinct output paths outside the pack for each attempt.
Keep the verifier key and policy outside it too. The action checks that
the evidence is a real directory with no symbolic links before allowing
any upload.

Use plain paths. Control characters, leading or trailing whitespace and
upload-pattern characters (`*`, `?`, `[`, `]`, `{`, `}`, `!`, `~`, `\` and
`#`) are rejected to prevent unexpected file selection.

## Add the verification workflow<span id="complete-workflow"></span>

This example assumes an earlier evaluation job or a controlled checkout placed
the submitted pack at `incoming/evidence`. Store the verifier private key as a
GitHub Actions secret. Store the expected artifact, schedule, runtime, and
evidence-signer anchors as protected environment variables or retrieve them
from an independently managed approval system.

Replace `PINNED_INVARLOCK_COMMIT` with the full SHA of the reviewed InvarLock commit.

Use a verifier-controlled checkout for the workflow, installation lock
and policy. The example selects Ubuntu 26.04 explicitly. The image and
installed tools can still change within that OS release.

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
        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1

      - name: Set up Python
        uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0
        with:
          python-version: "3.13"

      - name: Install the pinned verifier environment
        run: |
          python -m pip install --require-hashes \
            -r review/requirements/invarlock-verifier.txt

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

      - name: Materialize the verifier key
        env:
          VERIFIER_KEY_PEM: ${{ secrets.INVARLOCK_VERIFIER_KEY_PEM }}
        run: |
          umask 077
          printf '%s\n' "$VERIFIER_KEY_PEM" > "$RUNNER_TEMP/invarlock-verifier.pem"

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

Pin the verifier and every dependency in the requirements file. Verify
their hashes against the intended release artifacts. Protect
`INVARLOCK_POLICY_SHA256` separately from the submitted inputs. In this
workflow it is the `sha256:` digest of the approved policy file bytes.

Set `INVARLOCK_REQUEST_DIGEST` to the approved normalized-request digest
when either side uses `llama_cpp` or `vllm_offline`. For other providers,
omit the input if you do not maintain that anchor. Passing it selects a
native v2 receipt.

## Protect deployment approval<span id="protected-deployment-approval"></span>

The [deployment example](https://github.com/invarlock/invarlock/blob/main/examples/ci/standalone-consumer/.github/workflows/deployment-approval.yml)
uses two protected environments. The verification job runs under
`release-review` and uploads the pack and receipt. The deployment job runs
under `production` only after the first job succeeds.

**The checked-in deployment helper covers native v1 receipts.** It does
not supply `expected_request_digest`. To use a native v2 receipt, including
for `llama_cpp` or `vllm_offline`, extend the production input contract
and pass the independently approved request digest to the receipt reader.

1. Supply approval JSON from protected production configuration. Keep
   those values independent of the downloaded pack, receipt and job outputs.
2. Run `review/verify_deployment_receipt.py` with the production policy and
   approval inputs. The helper checks the receipt, verifier identity and
   fingerprint, evidence signer, artifact identities, schedule, runtimes,
   policy and any trust-profile binding. It requires both a successful
   verification and a passing signed verdict before writing an
   `invarlock/deployment-approval-v1` record.
3. Provide your own `deployment/fetch-approved-candidate.sh` and
   `deployment/deploy-candidate.sh` adapters. Resolve the exact artifact
   and require its InvarLock identity digest to equal
   `artifact_digests.subject` in that record. Keep the verified artifact
   immutable through deployment. A mutable tag or path alone cannot enforce
   this check.

## Check the outputs and status<span id="outputs-and-status"></span>

A successful review writes these files by default.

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
| `evidence.html` | Report for inspecting the comparison. It does not authenticate the receipt. |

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
- Never derive `expected-request-digest` from the submitted normalized request.
- Never copy either expected runtime digest from the submitted runtime
  manifests.
- Do not upload or cache the verifier private key.
- Protect the policy, anchor variables, environment approvals, and workflow
  revision from the evidence-signing role.
- Retain failed attempts according to the review policy. Use fresh receipt
  and report paths for a retry.
- Validate a received receipt against the expected verifier identity and
  fingerprint before another system relies on it.
- Reauthenticate the signed receipt in the deployment environment. A job
  dependency, uploaded artifact, HTML page or unsigned result alone cannot
  authorize deployment.

Continue with [Verify evidence and receipts](evidence-and-verification.md) for the
handoff and receipt verifier rules and [Manage signing keys](key-management.md) for
rotation and incident response.

# Import and verify captured results<span id="captured-results"></span>

> **User guide**
>
> **Outcome:** Publish paired evaluation results and verify them
> independently.
>
> **Audience:** Engineers integrating an evaluator or a release workflow.
>
> **Prerequisites:** The core `invarlock` wheel. The local example supplies
> the records and policy. For your own comparison, bring both.

If an evaluator already produced paired records, use `evaluate`, `verify` and
`report` with a captured request. It pins the baseline, subject and policy
and names the output directory. Use [matching wheels and examples](getting-started.md#matching-wheels-and-examples).
For a local build, share the source commit and wheel SHA-256.

For a hosted endpoint, record the service identity and observation window
with `artifact_digest: null`. Follow [hosted requalification](hosted-service-requalification.md)
for baseline approval and fresh capture. Offline replay checks the retained
records without contacting the service or attesting its execution.

## Try the local example

Start in a fresh directory. Plain `--init` creates a `review` example with
80 synthetic classification pairs and a policy. These commands make no model calls.
Use `--example classification` for a smaller example without regressions.
This smaller example remains the default with `--init DIRECTORY --json`.
To automate the same review shown here, use
[`--example review --json`](../reference/cli.md#evaluate).

```bash
invarlock evaluate --init demo
invarlock evaluate demo/request.yaml --unsigned
invarlock report demo/artifacts/evidence --html review.html
```

Read the policy result and next check in the terminal or open `review.html`.
The candidate gains seven normalized matches and loses three. Follow **Inspect losses**
to review the three exception cases, then compare mean latency with the 95th
percentile. The average improves while the slowest requests take longer.

To investigate one case and save all results for a local retest, run

```bash
invarlock report demo/artifacts/evidence --case-id case-0 --insights findings.json
```

Use the IDs under `retest` to check a fix against the original inputs. Keep
the full schedule for any policy comparison. See
[case investigation](../reference/reports.md#investigate-the-observed-change)
for local answer comparisons, groups and uncertainty.

This unsigned copy is for local review. Keep it unchanged. For independent
verification, publish from the original inputs with `--signing-key` and a
different destination such as `--output demo/artifacts/signed-evidence`.

## Prepare the request

The starter writes `demo/request.yaml`. Replace the synthetic inputs and
thresholds before drawing conclusions about a model.

Choose the starter that matches your data.

- `extraction` demonstrates structured extraction.
- `judge` compares recorded scalar ratings without collecting new ones.
- `native-judge` prepares a native request for answer generation and bounded
  judging. To grade answers you already have, see [Judge captured answers](#judge-captured-answers).

A captured request names the two runs and the policy.

```yaml
format_version: invarlock/evaluation-request-v2
execution:
  mode: captured
comparison:
  baseline:
    path: baseline.json
    adapter: invarlock
  subject:
    path: subject.json
    adapter: invarlock
  policy: policy.json
output:
  evidence: evidence
```

The handoff and CI examples below use this layout, with `request.yaml`
in the working directory and a fresh `evidence/` destination for each run.
The starter uses `demo/artifacts/evidence/` instead.

Request paths resolve under the request file's parent directory by default.
Use `--request-root` to set a different root. The CLI resolves relative
`--baseline-run`, `--subject-run` and `--output` overrides from your working
directory. All referenced files and the destination must stay within the
root. Overrides change only locations. Adapters stay fixed and any
`expected_run_digest` must still match.

Native container options do not apply to captured requests. New judge
ratings require a configured collector and explicit budgets.

## Use the three built-in scorers

The optional `comparison.metric` selector supports three scoring paths.
Each needs per-case facts from your evaluator. An aggregate score alone
cannot supply them.

| Scorer | Required per-case facts | Comparison |
| --- | --- | --- |
| `exact_match` | Output and reference strings | Paired correctness change |
| `normalized_nll_per_utf8_byte` | Reference-continuation log probabilities, byte/token counts and identity bindings | Ratio of mean normalized NLL, using the native paired interval |
| `judge` | Task text and frozen answer text, plus a declared rubric and retained judge calls | Repeated ratings aggregated over declared independent units |

For exact match or NLL, the selector must agree with the single metric in
`comparison.policy`. Omit the selector to use the policy's full list of
[metrics and slices](../reference/evaluation-records.md#policy-and-identity),
as the starter does. Missing likelihood facts produce insufficient evidence.
InvarLock cannot infer them from generated answers or token counts alone.

Keep your existing evaluator environment and save its original per-case results
as JSON using the [native source recipes](https://github.com/invarlock/invarlock/blob/main/examples/evaluator-qualification/maintained/CAPTURE.md#dedicated-native-shapes).
Point baseline and subject at those files with `adapter: evaluator-native-json`,
the actual evaluator name/version, run ID, and model or hosted-service identity.
All 19 profiles use the same policy, evaluation, verification and reporting flow.
Raw capture needs no InvarLock installation or common export envelope.
The recipient needs only core InvarLock. Pin the independently reviewed case set in policy so
missing cases cannot disappear from both sides. The
[onboarding example](../reference/evaluation-records.md#dedicated-evaluator-exports)
shows raw JSON capture and the request source.

If your SDK's dependencies are compatible with core InvarLock, the optional
`invarlock.engine.export_evaluator_result` convenience API accepts SDK objects,
checks the independent planned IDs, and writes an envelope for
`adapter: evaluator-json`. Keep MLflow 3.14.0 in a separate evaluator environment
because its cryptography dependency conflicts with core InvarLock. Use the raw
JSON route. `capture_evaluator_run` remains available for explicitly mapped
canonical records, and `evaluator_input_capabilities` reports missing facts
before scorer selection. Source-only SDK serializer tests do not establish
co-installation compatibility.

You can capture frozen outputs before upstream grading. Optional numeric metrics
use their declared provenance and a `recorded` metric. Per-case string metadata
supports slices under the same policy. These observations do not replace the
likelihood or judge measurements required above. Supply an actual typed
likelihood under `metadata.invarlock_likelihood`. Omit generated text for a
likelihood-only case. Import validates the captured facts for the selected
scoring contract. Evaluation then applies the comparison policy.

For a measured NLL comparison between distinct checkpoints, replay the
[Mistral 7B reference](https://github.com/invarlock/invarlock/blob/main/examples/captured-results/references/mistral-7b-likelihood/README.md).
It retains 400 paired narrative continuations, both model identities and the
complete signed handoff. The smaller
[Harness likelihood control](https://github.com/invarlock/invarlock/blob/main/examples/captured-results/references/harness-likelihood/README.md)
preserves the original six-pair same-model CPU check. Both references retain exact
continuation and tokenizer bindings, signed evaluation and independent recipient
verification. Each covers its declared integration profile.

For structured task inputs, declare a text projection on the source.

```yaml
comparison:
  baseline:
    path: baseline.jsonl
    adapter: jsonl
    input_projection:
      kind: json-pointer
      pointer: /input/question
```

Apply the same projection to the subject. The pointer must select an existing
string at or below `/input` or `/context`. InvarLock retains and verifies
the original input, context and projection configuration. It does not
convert a structured object to prompt text. Canonical `invarlock` runs
already contain their bindings and reject a projection override.

Preflight compares the original inputs and projection settings for each
pair. For example, two fields can contain the same question. Selecting
`/input/question` on one side and `/input/summary` on the other still
fails preflight, even if the text matches.

## Catch regressions with joint slices

Suppose you check a support assistant by language and by channel. Each
combination has 100 cases. The new version answers 20 fewer English chats
correctly but gets 20 more English emails right.
The pattern reverses in Spanish. Accuracy stays at 80% overall, in each
language and in each channel. All five checks pass.

| Subgroup | Accuracy | Decision |
| --- | --- | --- |
| English chat | 80% → 60% | Regression |
| English email | 80% → 100% | Pass |
| Spanish chat | 80% → 100% | Pass |
| Spanish email | 80% → 60% | Regression |

Put both fields in one `where` object to check a specific subgroup.
For example, `{"language": "en", "channel": "chat"}` selects only records
that match **both** conditions. Separate language and channel slices do
not check their intersection.

Run this synthetic example with the core Python package. It uses the same
400 pairs and exact-match limits in both comparisons. Only the list of slices
changes. The artifact digests and policy limits are illustrative.

```python
from itertools import product

from invarlock.engine import compare_runs, make_run

groups = list(product(("en", "es"), ("chat", "email")))
single_slices = [
    {"name": "en", "where": {"language": "en"}},
    {"name": "es", "where": {"language": "es"}},
    {"name": "chat", "where": {"channel": "chat"}},
    {"name": "email", "where": {"channel": "email"}},
]
joint_slices = [
    {"name": f"{lang}-{channel}", "where": {"language": lang, "channel": channel}}
    for lang, channel in groups
]
policy = {
    "format": "invarlock/comparison-policy-v1",
    "metrics": [{
        "name": "accuracy", "kind": "exact_match", "configuration": {},
        "direction": "higher", "unit": "score", "aggregation": "mean",
        "minimum_count": 50, "maximum_regression": 0.10,
        "maximum_interval_width": 0.40,
    }],
    "slices": single_slices,
}
joint_policy = {**policy, "slices": single_slices + joint_slices}


def synthetic_run(run_id, digest_digit, correct_counts):
    records = []
    for (lang, channel), correct in zip(groups, correct_counts, strict=True):
        for i in range(100):
            case = f"{lang}-{channel}-{i}"
            records.append({
                "id": case, "input": f"Support case {case}", "expected": "yes",
                "output": "yes" if i < correct else "no",
                "metadata": {"language": lang, "channel": channel},
            })
    return make_run(
        records, run_id=run_id, source={"name": "synthetic", "version": "1"},
        artifact_digest="sha256:" + digest_digit * 64,
    )


# Correct answers per 100 pairs, in table order.
baseline = synthetic_run("baseline", "a", [80, 80, 80, 80])
subject = synthetic_run("subject", "b", [60, 100, 100, 60])
individual = compare_runs(baseline, subject, policy)
combined = compare_runs(baseline, subject, joint_policy)
print(individual["decision"], "with individual slices")
print(combined["decision"], "with joint slices")
for row in combined["metrics"]:
    if row["decision"] == "regression":
        print(row["slice"])
```

The decision changes from `pass` to `regression`. The example prints
`en-chat` and `es-email`. Each loses 20 percentage points. In both groups,
the lower bound of the paired interval falls below the policy floor of
−10 percentage points.

The five original checks cannot tell where the losses occurred. If every
subgroup had 10 gains and 10 losses, all five would give the same results,
including their intervals. All four joint checks would then pass.

Keep the paired answers when interpreting a result. Two runs can score
80% on the same 100 questions and miss different questions. With 20 gains
and 20 losses in one subgroup, its lower bound is about −12.2 percentage
points. That group would fail this policy despite no change in accuracy.

Choose relevant combinations before examining outputs. Check that each has
enough pairs for the metric's minimum count and precision requirements.
The same cases contribute to several slices, so do not add their counts.
Each interval describes one slice. It gives no joint guarantee across slices.
See [policy limits](../reference/evaluation-records.md#policy-and-identity)
and [preflight](#run-preflight-and-local-ci-checks) for the cost of overlapping slices.

### Check for repeated cases

Take the subgroup with 20 gains and 20 losses. Copying each answer pair
once under a new record ID leaves both accuracies at 80%. The comparison
now counts 200 pairs. The lower bound rises from about −12.2 to −8.7
percentage points, so the subgroup passes the same policy even though
it covers the same 100 questions.

Pin the planned cases before collection. Use distinct paired IDs for
genuine repeated trials and retain the source in metadata, such as
`document_id` for questions about one document. Check the
[shared source warnings](../reference/reports.md#investigate-the-observed-change)
before interpreting pair counts as independent observations. Preserve the
original records if you need a separate analysis by source. The warnings
leave pair weights, intervals and the policy decision unchanged.

## Judge captured answers

For an offline local judge, the recipe can select `runtime-provider-judge` with
`comparison.judge.model` binding an inspected HF or GGUF artifact and runtime.
Run InvarLock inside the strict offline container. The ordinary host CLI
does not launch a judge container. The
[local judge example](https://github.com/invarlock/invarlock/blob/main/examples/native-local-judge/README.md) demonstrates
model inspection, plan preparation and recipient verification. This local model
selection cannot be combined with a retained `comparison.judge.measurements`
file. Retained-measurement import needs no model resources.

For a configured Chat Completions service, select
[`openai-compatible-judge`](../reference/judge-measurements.md#openai-compatible-judge-services)
without a local model binding. The service's returned model label is retained
as an observation. It cannot authenticate the model artifact.

Keep the baseline and subject definitions in the captured request. Set
the following fields alongside them.

```yaml
comparison:
  metric: judge
  policy: judge-policy.json
  judge:
    workspace: judge-work
    signer_identity: evaluation-signer
```

The file `judge-policy.json` uses the same
`invarlock/native-judge-policy-v1` recipe as native judging. InvarLock derives the
plan from the captured records, checks the full call reservation and collects
ratings through the installed collector. Preflight makes no calls. Resuming
uses the frozen identities and admitted trials in the private workspace.

Alternatively, set `comparison.judge.measurements: measurements.json` to import
retained ratings entirely offline. `prepare_evaluator_judge(recipe, baseline,
subject)` returns the frozen plan and analysis policy for your own collector.
`import_judge_sources` assembles canonical retained-call shards and validates
their requests, responses, attempts and source positions against that plan.
Existing scalar ratings without these facts cannot be imported as judge evidence.
Captured judging limits each run to 128 MiB, the recipe to 4 MiB and retained
measurements to 384 MiB, with a shared 384 MiB input allowance. Each file is read
once under the remaining allowance before parsing.
The [judge reference](../reference/judge-measurements.md) describes the retained
format, optional per-case references and recipient-owned judge trust profile.

Use the judge trust profile for captured judging. The profile below is for
ordinary captured comparisons. Successful judge verification authenticates
the retained inputs and replays scoring. It cannot establish who ran the
original model. Reports identify the evaluator and retained model context.

## Signed handoff

The evaluation operator supplies its Ed25519 key through `--signing-key` or
`INVARLOCK_SIGNING_KEY`. A recipient independently reviews the complete runs and
policy, derives their pins through `invarlock.engine.run_digest`,
`normalize_captured_request`, and `captured_request_digest`, and obtains the
evidence-signer fingerprint through an authorized channel. Do not copy anchors out of
the submitted pack or treat the operator's preflight output as recipient approval.

Use a recipient-owned `trust/trust-inputs.json` outside the pack. Replace all
digest placeholders with the independently approved values.

```json
{
  "format": "invarlock/trust-inputs-v2",
  "kind": "captured",
  "policy": {"path": "policy.json"},
  "anchors": {
    "baseline_run_digest": "sha256:...",
    "subject_run_digest": "sha256:...",
    "request_digest": "sha256:...",
    "evidence_signer_fingerprint": "sha256:..."
  },
  "verifier": {
    "identity": "recipient-verifier",
    "signing_key_path": "verifier.pem"
  }
}
```

The policy and verifier key resolve relative to the profile. The recipient owns
that key separately from the evaluation operator. `evaluate --keygen keys` creates an
Ed25519 demonstration key pair. Keep the private keys for the two roles separate.
Profile paths reject traversal and symlinks. Explicit trust flags cannot be
combined with `--trust-profile`, and environment anchors cannot override it.

```bash
invarlock evaluate request.yaml --signing-key evidence-signer.pem --json
invarlock verify evidence/ --trust-profile trust/trust-inputs.json \
  --receipt verification.receipt.json --json
invarlock report evidence/ --html report.html --markdown report.md \
  --junit results.xml --json
```

The equivalent explicit verification options are `--policy`,
`--expected-baseline-run`, `--expected-subject-run`, `--expected-request-digest`,
`--expected-signer`, `--verifier-identity`, `--verifier-signing-key`, and
`--receipt`. All are required. Native artifact/schedule/runtime anchors are not
substitutes. The profile's canonical digest is bound into the external signed
receipt. Receipt authentication uses
`invarlock.engine.verify_signed_verification_receipt` with the same independent
run, request, policy and signer pins and the expected verifier identity and
fingerprint. For profile-based verification, also supply the approved
`expected_trust_profile_digest`. Require both checks to pass.

- `ok` authenticates the receipt. An authentic rejection passes this check.
- `statement.verdict.ok` records whether the verified comparison passed.

## Run preflight and local CI checks<span id="preflight-and-local-ci"></span>

Run `invarlock evaluate request.yaml --unsigned --preflight --json` to check
pairing and the work allowance before scoring or writing evidence. To catch
cases omitted from both runs, pin the reviewed `expected_case_set_digest`
in policy first. A successful preflight cannot guarantee that scoring or
publication will succeed.

The evaluator and recipient each set their own `--max-bootstrap-draws`.
The default is 102,400,000 draws across the entire policy, including
overlapping slices. Raising the evaluator's limit leaves the recipient's
limit unchanged.

The preflight result uses `invarlock/evaluation-preflight-v3`. Check
`kind: captured`, `requested_authentication`, run, policy and request
digests, record and scope counts, and required versus allowed draws.
It has no decision, assurance or receipt fields. Signed preflight checks
the supplied key. Use the SDK normalization and digest helpers to derive
pins without a key.

`evaluate --unsigned` publishes an explicitly unsigned local pack. It conflicts
with an explicit signing key and never falls back to signing implicitly.
`verify` rejects unsigned packs with exit `6`. If the manifest was safely examined,
it may issue a signed rejection receipt, never a positive verification receipt.
Local reports preserve the unsigned assurance label.

Successful evaluation exits `0` when it publishes evidence, even for an adverse
policy decision. For local CI, add `--fail-on-policy` to return `7` after publishing
a regression or insufficient-evidence result. Reports still describe the recorded
decision. Preserve the gate status while generating JUnit output.

```sh
evaluation_status=0
invarlock evaluate request.yaml --unsigned --fail-on-policy || evaluation_status=$?
case "$evaluation_status" in
  0|7) ;;
  *) exit "$evaluation_status" ;;
esac
invarlock report evidence/ --junit results.xml || exit "$?"
exit "$evaluation_status"
```

Preflight cannot be combined with `--fail-on-policy`, because it does not compute
a policy decision. A failed publication must not trigger reporting of an older
evidence directory.

The CLI-only `--fail-on-policy` flag preserves successful publication JSON.
The SDK still returns its publication result. Interpret the status in the
context of the command.

| Exit | Captured evaluation with the flag | Captured verification |
| --- | --- | --- |
| `0` | Published a pass | Verified a pass |
| `2` | Input or budget refusal, or decision unavailable | Input or local budget refusal, no new receipt |
| `4` | — | Structural or contract rejection |
| `6` | — | Authentication, binding or source integrity rejection |
| `7` | Published a regression or insufficient evidence | Verified a regression or insufficient evidence and issued a rejection receipt |

Reject every nonzero verification status. On a budget refusal, review the
required work and approve an adequate local allowance before retrying.

## Interpret outputs and assurance<span id="outputs-and-assurance"></span>

Captured evaluation emits `invarlock/evaluation-result-v2`, with `kind`, `ok`,
`evidence`, `comparison_id`, baseline/subject run digests, `policy_digest`,
`request_digest`, `pack_manifest_digest`, `authentication`, `decision`, and
`policy_verdict`. At publication, `ok: true` means the pack was written.
Both decision fields carry `pass`, `regression` or `insufficient_evidence`.

Captured verification emits `invarlock/evidence-pack-verify-v2`. On successful
replay, `decision` keeps the three-way result and `policy_verdict` maps both
adverse decisions to `fail`. Check `integrity_ok` and `ok` separately.
The signed `invarlock/evidence-verification-receipt-v3` has
`verification_scope: captured_comparison`, replay status and scoring assurance.
Only `invarlock/evidence-pack-v2` directories are captured evidence packs.

For `report --json`, read the `invarlock/evidence-report-v2` result.

- Confirm `kind: captured`, `ok` and `pack_manifest_digest`.
- Compare `requested_outputs` with `written_outputs`. The output maps
  use `html`, `markdown`, `junit` and `insights` keys.
- If a write failed, inspect `failed_output` and `errors`. Earlier files
  remain in place and appear in `written_outputs`.

The command checks all destinations for collisions before writing any
of the requested files. JUnit represents a regression as a failure and
insufficient evidence as an error. See [reports](../reference/reports.md)
and [capacity](../reference/evaluation-capacity.md).

The expanded views show both run IDs, complete-run digests, attributed artifact
digests and evaluator name and version. When the records provide model, workflow,
dataset or prompt metadata, the comparison context makes those changes visible.
Use `verify` to authenticate the submitted bytes against independent pins and
replay the policy decision. Successful replay cannot establish how the model
ran, how representative the sample was or how the model performs elsewhere.

Receipt `scoring_assurance` is an ordered array of
`name`, `slice`, `kind`, and `scoring_assurance` entries, each `recomputed` or
`recorded`, according to policy, or `null` after integrity rejection. A comparison
may contain both kinds of assurance. Replay treats recorded judgments and
measurements as attributed inputs. Captured packs and receipts, even when
signed and passing, are rejected by native-only acceptance attestations, ModelKit
acceptance, and deployment-approval consumers.

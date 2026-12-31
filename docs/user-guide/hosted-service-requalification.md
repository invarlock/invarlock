# Requalify a hosted service

> **User guide**
>
> **Outcome:** Compare a fresh service capture with an approved baseline, sign
> the evidence, verify it offline and record the decision.
>
> **Audience:** Teams checking a hosted service periodically or after an
> incident.
>
> **Prerequisites:** A capture tool with service access, an approved baseline
> and case set, a policy fixed before capture, the core wheel and independent
> trust inputs.

Use a wheel and example files from the same source revision. For released
packages, follow [matching wheels and examples](getting-started.md#matching-wheels-and-examples).

Use this guide when your harness captures a hosted model or an application
using one. InvarLock imports the retained results through
`execution.mode: captured`. This route lets you compare a fresh capture
with a historical baseline without calling the old endpoint.

To collect new chat responses directly under a workflow plan, follow
[Plan a hosted deployment offline](workflow-review.md#plan-a-hosted-deployment-offline).
The `hosted_chat` provider requires a separate `--workflow-service` permit
for each hosted side. Collection sends data to the service and can incur
charges. The resulting workflow review uses its own plan and trust inputs.
Keep earlier captured packs and their receipts under the original contract.

A passing comparison applies to the recorded cases, configuration, environment
and observation window. It cannot establish that the service stayed unchanged
between campaigns. Distinguish owner labels from model IDs or revisions
reported by the endpoint. The saved exchange cannot establish which weights
the provider loaded, what instructions it applied internally or whether
the model is safe.

## Set the criteria before capture<span id="fix-the-decision-before-capture"></span>

Decide whether to test the model endpoint, a deployment with a fixed system
prompt or the whole application, including retrieval and tools. Record the
model selection, decoding settings, prompts, retrieval corpus, tool versions,
permissions and environment that can affect the result. Keep secrets out of
evidence. Missing configuration limits what differences can be
attributed to the model or service.

Approve the baseline capture, intended subject, case membership, expected
answers, scoring method and thresholds before inspecting subject outcomes. Pin
the reviewed case set with `expected_case_set_digest` when using a deterministic
comparison policy. Define independent evaluation units, repeat executions,
exclusions, retries, stopping rules, minimum sample requirements and the handling
of failed calls. Declare any absolute subject-quality floor as well as the
allowable regression. Matching a weak baseline cannot establish useful performance.

Preserve the historical baseline capture, original policy, signatures and
receipts. Each campaign writes new files and uses a fresh evidence directory.
A different policy or grader requires a separate analysis. If the baseline
endpoint is unavailable, frozen old outputs remain a valid baseline for
an output comparison. They cannot establish how the old service would
respond today.

For periodic qualification, use an external scheduler to start each bounded
campaign. For an incident-triggered campaign, record the trigger and choose a
reviewed case set relevant to the suspected behavior. Define alert routing,
escalation, repeat-confirmation and multiple-alert policy before repeated looks
at results. Per-campaign intervals are not a joint guarantee across repeated
campaigns, and incidental alerts do not establish an incident detector.

## Reassess a result without changing the original<span id="rehearse-a-later-assessment-without-rewriting-history"></span>

The [reassessment example](https://github.com/invarlock/invarlock/blob/main/examples/hosted-service/reassessment.py)
exercises an initial assessment A, a declared incident and a later assessment B.
Run it from the matching source checkout.

```bash
python examples/hosted-service/reassessment.py --output reassessment-example
```

This is an offline integration fixture with 32 synthetic cases and fixed example
observation windows. It makes no service calls and does not establish production
quality, incident causality, or trustworthy event time. In a real campaign, replace
the synthetic captures with independently reviewed retained service observations.

A passes the fixed comparison policy. After the declared trigger, B compares new
subject observations against the same frozen baseline and records a regression.
Each has its own request, subject run, complete-run pins, signed evidence directory
and independently signed verification receipt. The example hashes every file in
A before producing B and checks that all original bytes remain unchanged. An
existing output directory is refused. Inspect `scenario.json`, `a/verification.json`
and `b/verification.json`. A signed B rejection leaves A's historical pass
intact. Neither receipt authenticates issuance time or establishes freshness.

`trigger.json` and `scenario.json` are explanatory records outside the evidence
packs. They carry no verdict authority. Replace the disposable example keys
with independently controlled signer and verifier keys for a real handoff.
Keep private keys out of recipient evidence packages.

| What changed | What to record | How to use A |
| --- | --- | --- |
| Later service observations | A new capture, reviewed inputs, signed comparison and receipt B | A describes its original window. B cannot date or explain a service change. |
| Recipient trust or acceptance policy | A new recipient decision linked to A and the current policy | Keep A's technical result even if the recipient now declines use. |
| An error in A | The error, affected claim and a linked correction with independently verified replacement evidence | Preserve A for history. Stop relying on the affected conclusion. |

The fixture exercises the first row. Recipient acceptance and any correction are
separate decisions. The fixture cannot supersede earlier approvals. Its
[tests](https://github.com/invarlock/invarlock/blob/main/tests/examples/test_hosted_reassessment.py)
authenticate both receipts, require distinct input bindings, detect historical
mutation, and verify refusal to overwrite a previous campaign.

## Correct a recorded error<span id="rehearse-a-correction-of-an-actual-error"></span>

Use the correction scenario to exercise the third row of the table.

```bash
python examples/hosted-service/reassessment.py \
  --scenario correction --output correction-example
```

The synthetic source export says `no`, but the deliberately erroneous first
import maps those outputs to `yes`. Assessment A consequently passes. The
replacement imports the retained `no` outputs correctly for the same observation
window and independently verifies a regression under the same policy. Both
signed packs and receipts are retained. The example checks that every original
file remains unchanged. The source-mapping error is deliberate.

`correction.json` identifies the specific error, affected claim, retained source
digest, original receipt digest and replacement receipt digest. `scenario.json`
also records how the release review depends on A and a deployment approval
depends on that review. The example flags both for review and leaves an
unrelated review untouched. It rejects missing graph nodes and cycles.

This impact list covers only the supplied graph. Unknown consumers remain
unknown, and the record does not automatically revoke or reissue approvals.
The explanatory correction file sits outside the authenticated evidence.
A digest link cannot establish correction authority or complete distribution.
A real recipient must establish who can issue corrections, authenticate the
notice, verify the replacement using independent trust inputs, and reconsider
its own affected decisions.

## Capture new service responses<span id="capture-fresh-executions"></span>

The [HTTP capture and handoff example](https://github.com/invarlock/invarlock/blob/main/examples/hosted-service/README.md)
shows how to compare a saved request with the protocol and read the returned
answer, model label and optional revision from the response. With independently
approved inputs, the recipient can verify the signed evidence and recompute
the exact-match verdict from the retained answers and references offline.
The four synthetic smoke cases exercise the integration only.

The [retained local HTTP reference](https://github.com/invarlock/invarlock/blob/main/examples/hosted-service/references/mistral-7b-http/README.md)
also provides 400 measured pairs from distinct full 7B checkpoints. It preserves
the original responses, signed comparison and separate offline verification.
Literal matches rose from 20 to 24 of 400 (5% to 6%). The paired 95%
interval for the change ran from about −1.444 to +3.526 percentage points.
Its lower bound cleared the −2 point limit and its width was below 10 points.
The policy had no absolute quality floor. That pass leaves both low scores
visible and qualifies neither an external provider nor a production task.

Run the harness against the approved endpoint and retain complete per-case inputs,
outputs, errors and source facts. Include actual service requests and responses
where needed for attribution, after applying the approved secret-handling rules.
Record the harness source identity and the start and end of the observation
window. Preserve failed and superseded attempts according to the declared rules.

The HTTP example enforces request deadlines using elapsed time from a monotonic
clock. UTC timestamps describe observation windows and request ordering.
Replay checks those bounds separately because the system clock can change
during capture. These timings cannot establish execution time inside the service.

For a hosted capture, the canonical run uses `artifact_digest: null` and
the explicit `service_identity` described in the [record reference](../reference/evaluation-records.md#hosted-service-identity).
It records the provider, service, deployment, requested model, observed model and
exposed revision when available, configuration digest, harness identity and UTC
observation window. Unavailable observed identities remain `null`. Do not hash a
model alias into an artifact digest or claim that an endpoint label identifies
weights. The complete-run digest binds the service identity together with all
retained records.

Use `capture_evaluator_run` in `invarlock.engine` to normalize the harness's
explicit per-case rows. Choose a scorer based on the facts you can retain.

| Scorer | Required capture | What offline replay establishes |
| --- | --- | --- |
| Exact match | Outputs and independently reviewed reference strings | String correctness and paired policy arithmetic over retained records |
| Normalized NLL | Actual reference-continuation log probabilities, byte/token counts, tokenizer and configuration bindings | Recomputed likelihood comparison from supplied measurements |
| Judge | Frozen task and answer text, then retained calls under a bounded judge recipe | Admission of ratings, aggregation and policy arithmetic |

NLL is available only if the service exposes the required reference-continuation
measurements. Its policy declares one shared `configuration_digest`. Both
hosted service descriptors and all likelihood rows must bind that configuration.
The requested models, observations and tokenizer identities may differ.
Token probabilities for generated answers and summary scores cannot replace
the likelihood of the reference continuation. See
[Import and verify captured results](captured-results.md) for scorer
selection and explicit input projections.

Repeated ratings of a frozen answer measure grading variability. They are not
fresh service executions and do not increase the number of independent tasks.
To study execution variability, capture the separately declared executions and
retain their identities. Avoid treating executions or ratings of the same task
as independent cases. Use an analysis whose unit assumptions match the campaign.

When judging old and new outputs, freeze both first and grade both within one
bounded campaign using the same rubric, judge configuration, references,
repetition plan and declared independent units. Retain the rendered requests,
responses, attempts and source mappings. Comparing old grades with newly
collected grades confounds service change with grading change. Verification
checks the retained calls and arithmetic. Review rubric suitability and rating
validity separately.

## Evaluate an agent's resulting work

For an agent task, define completion through the resulting artifacts and checks
relevant to the task. Preserve the starting state, changes, test definition,
execution settings and observed outcome. A convincing final message does not
establish that files changed correctly or that a check passed. Independent review
must establish that the checks express the intended task and cover its relevant
failure cases.

The [bounded outcome fixture](https://github.com/invarlock/invarlock/blob/main/examples/hosted-service/agent_outcomes.py)
is a synthetic integration example. It writes a small inclusive-range bug and
applies two fixed candidate replacements in separate temporary directories. Both
candidates claim the same successful completion. A fixed `unittest` check actually
runs against each resulting file through isolated Python. The correct replacement
passes and the incorrect replacement fails.

```bash
python examples/hosted-service/agent_outcomes.py --output outcome-fixture
```

The output retains starting files, candidate files, test source and their digests,
the exact command, timeout, bounded stdout/stderr, exit status and derived outcome
in `capture.json`. Canonical `baseline.json` and `subject.json` use the task as
input, `pass` as the expected reference, and the actual `pass`/`fail` outcome as
the exact-match output. The completion message remains context and is not graded.
The [fixture tests](https://github.com/invarlock/invarlock/blob/main/tests/examples/test_agent_outcomes.py)
exercise real test failures, separate directories, changed candidate and test
bindings, timeout handling, output bounds and offline projection without execution.

Use these canonical runs with the captured request below and a policy appropriate
to an integration fixture. One synthetic task does not establish agent quality.
The script runs only its fixed sources. It accepts no arbitrary code or
user-supplied tests and calls no model or judge. Authenticating an imported
capture cannot establish that the claimed execution happened.

A task-specific judge may instead consume an explicitly frozen deterministic text
representation of retained files, checks and outcomes under the existing bounded
judge recipe. Declare that evidence projection and rubric, preserve their pins,
and grade both sides in the same campaign. Grading the completion message alone
cannot replace the task checks. Offline judge replay cannot establish the
correctness of the check design or the rating.

## Evaluate the paired captures

Install the core wheel and use the matching checkout for example helpers, following
the [wheel and example convention](getting-started.md#matching-wheels-and-examples).
The capture environment may contain provider SDKs. The offline recipient
needs the core package, retained inputs and independent trust materials.

Place `baseline.json`, `subject.json` and `policy.json` in `campaign/`.
For this example, use a comparison policy with a single `exact_match` metric.
Save the following as `campaign/request.yaml`.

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
  metric: exact_match
  policy: policy.json
output:
  evidence: evidence
```

This request consumes canonical captures without calling the hosted service.
For NLL, select `normalized_nll_per_utf8_byte` and its matching policy. For judge
scoring, use the [captured judge request](captured-results.md#judge-captured-answers)
and its separate recipient policy. Import retained measurements for fully
offline grading replay, or authorize a bounded new grading campaign explicitly.

```bash
invarlock evaluate campaign/request.yaml --signing-key evidence-signer.pem \
  --preflight --json
invarlock evaluate campaign/request.yaml --signing-key evidence-signer.pem --json
```

Run both commands from the parent of `campaign/`. Preflight checks inputs
without inference, judging or publication. Successful
publication exits `0` even if the recorded decision is adverse. Add
`--fail-on-policy` for a CI policy gate. An adverse decision then exits `7` after
publishing evidence. An input or publication failure must not cause reporting of
a stale directory. Inspect the command result and retain diagnostics before
retrying with a new output destination.

## Verify the evidence offline<span id="verify-offline-using-independent-expectations"></span>

The recipient obtains the approved runs, request, policy and signer authorization
through a channel it controls, derives their canonical pins, and prepares
`trust/trust-inputs.json` using the [signed handoff](captured-results.md#signed-handoff).
The complete-run pins cover the hosted identity. Obtain expected values
independently of the submitted pack. These commands apply to the captured
exact-match and NLL paths. For judge evidence, follow the
[judge reference](../reference/judge-measurements.md).

```bash
invarlock verify campaign/evidence/ --trust-profile trust/trust-inputs.json \
  --receipt campaign/verification.receipt.json --json
invarlock report campaign/evidence/ --html campaign/report.html \
  --markdown campaign/report.md --json
```

Run verification in a recipient environment without service credentials or
provider SDKs. Verification makes no fresh service measurement. It checks signed
bytes, complete identities, policy and permitted deterministic replay. A captured
receipt cannot attest to service execution or authorize native acceptance.
Save the verifier's exit status and JSON before rendering the report. Report
success alone says nothing about the verification outcome.

| Mistake | Required independent expectation | Check |
| --- | --- | --- |
| Wrong subject capture | Approved subject identity and complete-run pin | Reject a mismatched run binding |
| Old or unintended policy | Approved current policy bytes and request pin | Reject a mismatched policy or request |
| Altered results or incorrect arithmetic | Authenticated complete records and declared scoring policy | Reject integrity or replay inconsistency |

These checks rely on the expected values being correct. Independence means
separate control of expectations and verification inputs. One team can
maintain that separation. A copied expectation can agree perfectly with
the wrong submission. See [Diagnose verification failures](verification-failure-lab.md)
for executable recipient-failure examples under its native evidence contract.

## Interpret the result<span id="read-the-result-and-decide-what-happens-next"></span>

For the captured comparison above, check the verifier status before reading
the recorded decision. Both adverse decisions produce a verified rejection
with `integrity_ok: true` and `ok: false` when replay succeeds.

| Verification exit | Decision or failure | Next action |
| --- | --- | --- |
| `0` | `pass` | Review scope, absolute scores, freshness and remaining acceptance criteria. |
| `7` | `regression` | Inspect the interval endpoint and any absolute subject limit. Apply the agreed escalation rule. |
| `7` | `insufficient_evidence` | Check missing pairs, minimum counts and interval widths. Collect a fresh campaign if appropriate. |
| Other nonzero | Refusal or verification failure | Resolve input, work allowance, binding or integrity problems before relying on the result. |

A signature or adjacent receipt cannot confer independent verification on a
report. Retain the external verifier
result and signed receipt alongside the immutable pack. An authentic rejection
receipt is still a rejection. Inspect its verdict separately from authentication
of the receipt itself.

Record the campaign purpose, observation windows, configuration and environment,
baseline and subject run pins, policy approval, evidence and receipt identities,
technical outcome, known limitations, decision owner and organizational action.
An organization may defer or decline use even after technical policy satisfaction.
Keep the decision record outside the pack, with any remediation or follow-up
campaign linked to the original evidence.

A new execution, a changed policy, or a new judge campaign gets a new record.
Rendering a new report or checking old evidence again leaves the service
observation window unchanged. Use the
[report reference](../reference/reports.md) to interpret the selected metric's
interval and assurance scope.

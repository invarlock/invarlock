# Bounded judge measurements

> **Reference**
>
> **Surface:** Requests, measurements, analysis and evidence for judging
> frozen answers.
>
> **Stability:** Judge evidence has its own versioned contracts, including
> when the request selects a native judge.
>
> **Use this page when:** Choosing a judge scorer, importing ratings or
> reviewing the measurements behind a decision.

A judge rates frozen baseline and subject answers against the same rubric.
For a complete schedule, InvarLock averages repetitions within each case,
then cases within each independent unit. Each unit gets equal weight. A
verified comparison can still be inconclusive or advisory.
The `text-frozen-answer-v1` profile retains requests, responses, attempts and
source mappings for replay. Failed calls retain a sanitized outcome, the
admission decision and the full budget reservation. Private error details
and raw failure responses stay out of the evidence.

Use [matching wheels and examples](../user-guide/getting-started.md#matching-wheels-and-examples)
from the same source revision or release.

**Choose the task before configuring a collector.** Offline verification and
import of retained ratings need only the core package.

| Your task | Request or command | Where to start |
| --- | --- | --- |
| Review signed judge evidence | `verify --trust-profile` | [Replay and acceptance](#replay-authentication-and-acceptance) |
| Import frozen runs and retained judge calls | v3 `judge_import` | [Frozen answers](#frozen-answer-requests-and-preflight) |
| Collect ratings for frozen runs under an existing plan | v3 `judge_collect` | [Collection configuration](#frozen-answer-requests-and-preflight) |
| Grade exports from another evaluator | v2 `captured` with `comparison.metric: judge` | [Existing evaluator workflows](#existing-evaluator-workflows) |
| Generate answers or import native runtime outputs | v1 `run` or `import` with `comparison.metric: judge` | [Native scorer](#native-scorer) |

In captured mode, set `comparison.judge.measurements` to import ratings
offline. Omitting that field selects new collection.

For new ratings, choose a [hosted collector](#frozen-answer-requests-and-preflight),
[local runtime](#native-local-judge-collection) or
[OpenAI-compatible service](#openai-compatible-judge-services). Run preflight
to check the planned trials and limits before committing to any calls.

## Native scorer

Use `comparison.metric: judge` in `invarlock/evaluation-request-v1`, with the
same baseline, subject, dataset and `execution.mode: run` or `import` fields as
exact match and normalized NLL. Add the following comparison fields.

```yaml
comparison:
  metric: judge
  policy: judge-policy.json
  judge:
    workspace: judge-work
    signer_identity: evaluation-signer
```

Keep the baseline, subject, dataset and task fields in the complete native
request. Generate a complete starter with this command.

```bash
invarlock evaluate --init my-judge --example native-judge
```

The [native starter](https://github.com/invarlock/invarlock/blob/main/examples/native-judge/README.md) contains a request,
local dataset and `invarlock/native-judge-policy-v1` policy. Replace the model and
runtime placeholders, choose your cases, and supply a native runtime profile and
signing key before preflight. Its two illustrative cases deliberately cannot
meet the policy's precision requirement.

The native judge policy accepts exactly five fields.

| Field | What to supply |
| --- | --- |
| `format` | `invarlock/native-judge-policy-v1` |
| `plan` | Rubric, prompt, model, parser, scale, sampling and schedule |
| `analysis` | Judge analysis policy without the derived `plan_sha256` |
| `collection` | Bounds and configuration for the selected collector |
| `runner` | `scorer_id` and, for Inspect only, `invocation_timeout_seconds` (1–604,800 seconds) |

Omit the run, case and answer digests, `rubric.sha256` and
`schedule.expected_trials`. InvarLock derives them after native capture.
For a local runtime or OpenAI-compatible service, configure the timeout
in the runtime or service settings.

The exact original policy bytes are bound into the runtime configuration before
answers are generated. Native collection retains all six original provider files
for each side, the schedule, normalized request, policy and observations in
`native_capture.json`. Offline replay validates that provenance, regenerates the
frozen runs and finalized plan, and recomputes the judge analysis. Signed
bindings include `native_capture_sha256`. Removing native capture breaks
those bindings.

Preflight validates the rubric and full trial reservation, native artifacts and
resources, and the selected collector without making calls. Native providers
keep their existing network restrictions. Hosted collection additionally checks
its SDK and API environment. For Inspect, the grader prefix
selects `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` (or
`GEMINI_API_KEY`) or `OPENROUTER_API_KEY`. Keep credentials out of request
files and evidence.

Keep `judge-work` private. Resume only with the same artifacts, runtime
images, policy, rubric and data. Changed inputs need a fresh workspace.
An interrupted native answer capture remains marked unfinished and cannot
silently execute again.

| Collection state | Publication and next action |
| --- | --- |
| All trials attempted | Evaluation can publish. Check coverage because an attempted call can fail. |
| Deadline or requested pause with unattempted trials | No pack is published. Check `resumable` and continue the same request without regenerating answers or retrying admitted calls. |
| Inspect capacity exhausted with trials pending | Evaluation publishes `insufficient_evidence` with `collection.stop_reason: retained_capacity_exhausted`. This stop is terminal. Review call, token, cost and storage limits. |

For Inspect-backed collection, the JSON evaluation result also includes
`collection.capacity`. Its `remaining_admissions` mapping expresses each limit
in additional calls. It covers `calls`, `input_token_reservation`,
`output_token_reservation`, `cost_reservation`, `retained_sources` and
`retained_bytes`. The `capacity` value is their minimum, floored at zero.
The `limiting_resources` list includes all terms attaining the minimum and
`exhausted_resources` lists every term at or below zero. Storage bounds are
conservative, so a negative remainder can describe reserved capacity rather
than an oversized retained file. The diagnostics stay outside signed evidence
and never authorize more calls. They cannot establish observed token usage,
a reconciled bill or a statistical result.

For example, if `retained_bytes` allows zero further calls, increasing
the call budget alone cannot help. The SDK functions `collect` and
`collect_configured` accept an optional mutable `status` dictionary for the
same stop reason and capacity details. Each invocation clears that dictionary
before collection. The `on_stop` callback values and returned measurements stay
unchanged.
Capacity details are emitted only for a capacity stop, not successful completion,
a deadline or a requested pause. Other collector profiles retain their own
capacity handling.

The profile supports exactly one text part per scheduled input. It grades the
task input and answer under the declared rubric and optional global references.
By default, the per-case reference remains authenticated evidence but is not
sent to the judge. Set `plan.prompt.reference_mode: per_case` in the recipe to
include each case's string reference in a separate `reference` field of the
judge request. Missing references or references that are not strings are
rejected. This field counts toward the request bounds and changes the
authenticated request digest. It is never added to the evaluated model's input.
Omitting the mode or setting it to `none` preserves existing request bytes.

## Existing evaluator workflows

The three built-in scorers also accept captured evaluator records through
`invarlock/evaluation-request-v2`. Choose `comparison.metric: judge`, the same
recipe, and a private `comparison.judge.workspace` with an explicit
`comparison.judge.signer_identity`. The
[captured-results guide](../user-guide/captured-results.md#judge-captured-answers)
shows source mapping, explicit text projection and offline measurement import.

Keep the existing evaluator and its version. It supplies the frozen case
facts. InvarLock applies the rubric. The pinned Inspect SDK supports hosted
collection, `openai-compatible-judge` connects to a configured Chat Completions
service and `runtime-provider-judge` uses an authenticated local HF or GGUF
artifact. Only the first of these collectors requires Inspect.

For your own collector, use `invarlock.engine.prepare_evaluator_judge` and
`import_judge_sources` to supply complete retained calls. Scalar scores alone
cannot reconstruct judge trials.

For v2, omit `comparison.judge.measurements` to collect new ratings, or set it
to a request-relative measurements file for offline import. Import requires
neither the optional SDKs nor credentials. Preflight and evaluation both
require a signing key or explicit `--unsigned`. Sources may be canonical frozen
runs or supported evaluator exports. An explicit `input_projection` selects one
string through a JSON pointer rooted at `/input` or `/context`. Structured
messages are never implicitly joined or converted to text. Projection settings,
the original input and context, and their hashes remain in the retained records.
Offline replay checks those bindings.

Use the source ID recorded in the retained trials. Renaming the shard in
the input mapping breaks the link to its trial positions.

```python
from invarlock.engine import import_judge_sources, prepare_evaluator_judge

# recipe, baseline and subject are already loaded, reviewed JSON objects.
plan, analysis_policy = prepare_evaluator_judge(recipe, baseline, subject)
measurements = import_judge_sources(
    {source_id: retained_source_bytes},
    plan=plan,
    baseline_run=baseline,
    subject_run=subject,
)
```

`retained_source_bytes` is an unchanged UTF-8 JSON shard with exactly `format`
and `trials`, using `invarlock/retained-judge-json-v1`. Trial records must bind the
approved requests, answers, attempts, responses or errors, and source positions.
The importer validates the plan before reading shards and replays every retained
trial. Include an entry for each scheduled slot, even if it is incomplete.
The importer accepts 1–1,000 shards of at most 16 MiB each. The assembled
measurements, including embedded sources and trial records, must fit within
384 MiB. A source hash identifies bytes. It cannot attest who ran the evaluator
or hosted provider.

## Frozen-answer requests and preflight

The [self-contained example](https://github.com/invarlock/invarlock/blob/main/examples/judge-measurements/README.md)
uses a closed `invarlock/evaluation-request-v3` request.

```yaml
format_version: invarlock/evaluation-request-v3
execution:
  mode: judge_import
  collection: null
comparison:
  baseline_run: baseline_run.json
  subject_run: subject_run.json
  plan: plan.json
  measurements: measurements.json
  policy: analysis_policy.json
output:
  evidence: evidence
  signer_identity: example-signer
```

Paths are relative to the request root. Traversal, symlinked inputs and output
that contains an input are rejected. Baseline and subject use frozen
`evaluation-run-v1` records. The plan binds both runs, case membership, answers,
rendered requests, judge identity/configuration, rubric, scale and trial schedule.
The analysis policy is a separate `judge-analysis-policy-v1` document.
The judge configuration always declares `reasoning_effort`. Use `null` only
when the selected model has no approved reasoning control. Otherwise bind one
of the supported effort names explicitly. This field is part of the plan digest,
every rendered request digest and retained provider-call validation.

```bash
invarlock evaluate request.yaml --preflight --json
invarlock evaluate request.yaml --unsigned --fail-on-policy --json
```

Run these commands in the prepared example directory. The example's policy
gate exits `7` after publishing the unsigned inconclusive result. Use a
different, fresh destination for a signed run.

Preflight makes no provider calls and publishes nothing. It displays cases,
independent units, expected trials, maximum attempts, coverage, judge settings,
policy thresholds and missing files. Evaluation requires either explicit
`--unsigned` or `--signing-key signer-private.pem`. Signed publication does not
establish independent recipient acceptance. `output.signer_identity` names the
identity placed in a signed envelope. A recipient still has to pin that identity
and its public-key fingerprint independently. Unsigned output retains no signer.

The terminal shows how many ratings are planned per answer on each side.
With validated frozen answers it flags cases where both the answer and
normalized request match across sides. Confirm the pairing before collection.
Both sides still belong to the plan. Native preflight cannot compare answers
that have yet to be generated.

One rating per side is enough to record a comparison. Two are the minimum
to observe variation within a side. To test whether another rating reveals
more disagreement, choose a sample in advance and keep the answers, rubric
and judge settings fixed. Use the [judge consistency findings](reports.md#investigate-the-observed-change)
to review what the additional ratings revealed in retained evidence.
Consistency alone does not establish correctness.

Judge preflight also reports `precision` for the complete planned schedule, before
any ratings are collected. It uses the existing Hoeffding method, declared rating
scale, alpha, comparison-family size and number of independent units. Repetitions
and additional cases inside an existing unit do not narrow this forecast.

For the paired effect and subject score, the forecast gives conservative lower
and upper bounds on interval width, including support clipping and outward
rounding. The subject width is descriptive when there is no subject-bound gate.

| Forecast | What the width check can establish |
| --- | --- |
| `within_limit` | Every score outcome meets the width requirement. |
| `unattainable` | No score outcome can meet it. |
| `not_guaranteed` | The forecast cannot guarantee compliance. This can occur at a rounding boundary. |

`units_for_guaranteed_width` is the smallest count whose conservative upper
bound meets the width limit, searched up to the 10,000-unit plan capacity. A
`null` result means no such count was found within that capacity. For a 0-to-1
scale, alpha 0.05 and comparison-family size four, a paired-effect width of at
most 0.32 requires 397 units for this guarantee. A width of 0.18 requires 1,254.
The policy's separate `minimum_units` requirement still applies.

This is advisory planning information. It assumes all trials complete and the
declared units are independent. It cannot predict acceptance, establish judge
accuracy or justify replacing the benchmark with a smaller subset. It changes
neither execution readiness nor the retained analysis or policy. A pilot or
replay may intentionally produce insufficient evidence.

Hosted `judge_collect` mode instead declares
`execution.collection: {integration: inspect-judge, configuration: collector.json, workspace: judge-work}`
and `comparison.measurements: null`. The configuration is closed and contains no
credentials or provider URL. The following limits are illustrative.

```json
{
  "grader": "openai/example-judge",
  "inspect_version": "0.3.263",
  "profile": "inspect-text-frozen-answer-v1",
  "epochs": 1,
  "log_model_api": true,
  "log_samples": true,
  "sdk_max_retries": 0,
  "tools": false,
  "concurrency": 4,
  "requests_per_minute": 120,
  "request_timeout_seconds": 120,
  "max_calls": 2000,
  "max_input_tokens": 4000000,
  "max_output_tokens": 256000,
  "max_cost_microusd": 20000000,
  "input_tokens_per_call": 2000,
  "cost_microusd_per_call": 10000
}
```

Preflight validates the full Inspect profile and displays concurrency, rate,
timeout, call, token and cost reservations. It also computes the maximum calls
admitted by the tightest reservation. Preflight rejects a budget that cannot
reserve every planned trial. For example, at 128 output tokens per call, the
configuration above allows 2,000 calls under each of the four reservations.
At 256 tokens per call, the output cap reduces that to 1,000 calls. Preflight
makes no provider call.
The committed `examples/judge-measurements` fixture includes a separate
`request-collect.yaml` and bounded `collection.json` so this route can be
inspected without editing the import example.

The core `invarlock.judge_measurements` module exposes
`collect_configured` for installed execution and a lower-level `collect` API for
callers that construct their own Inspect model. Both use the same admitted-call
checkpoint.

For live collection, the `judge` extra pins Inspect `0.3.263`,
`httpx==0.28.1` and `httpx2==2.12.0`. It supplies OpenAI `3.13.0`,
Anthropic `1.6.0` and Google Gen AI `2.24.0`. Preflight checks Inspect, both
HTTP clients and the SDK selected by the grader prefix. Supported prefixes
are `openai/`, `anthropic/`, `google/` and `openrouter/`. The collector makes
one attempt per trial with no retries, tools, Inspect result cache or
inherited model settings.

If a provider returns after `request_timeout_seconds`, Inspect collection
records an ambiguous timeout even when the response contains a rating. An
admitted call without a retained result is also ambiguous. Neither case is
retried. `verify` and `report` make no provider calls.

Python collection callers can set `RunnerOptions.stop_after_batches` to a
value from 1 to 1,000,000 to pause after that many completed batches in the
current invocation. Each batch's admitted calls finish and their results
are retained before the runner reports `requested`. No later batch is admitted.
Resume with the same plan, collection options and checkpoint directory, omitting
the stop limit when ready to finish. Earlier calls and budget reservations remain
in force. This execution control does not change plan or checkpoint identity and
is not a request-file field. It does not cancel a provider request already in
flight. The invocation deadline still applies. A complete schedule or exhausted
budget takes precedence over the requested pause.

Use `collect_configured` for Google's per-call clients. It fixes the endpoint to
`https://generativelanguage.googleapis.com`, allows one SDK attempt, disables
automatic function calling, and stops Inspect's internal malformed-function
retry before a second request. Configured direct providers reject alternate
service paths such as `google/vertex/...`. OpenRouter retains its routed model
names. The pinned Google and Anthropic adapters require a null `seed` because
they do not forward it. Anthropic requires `top_p=1`. Without extended
reasoning, its qualified request sends the approved temperature. With supported extended
reasoning, Inspect sends its mapped thinking budget instead of temperature,
and InvarLock checks that request against the approved effort and output limit.
The pinned projection supports nondefault effort for Claude 4.5 and Gemini 2.5
model families when the output limit exceeds the mapped thinking budget.
For the direct Anthropic and Google adapters, preflight rejects Claude 4.6
and newer, Gemini 3 and newer, and unrecognized model names regardless of
effort. Historical evidence for those models remains subject to its original
offline verification contract.
The pinned Google adapter sends `BLOCK_NONE` for five provider safety
categories. The collector checks this fixed SDK setting against the request.
A rubric score cannot establish content safety.
The configured Anthropic client also stops automatic `pause_turn` continuations
before another request. For all four providers, raw response content, model,
finish reason and token usage are checked against the SDK output before the
retained response is normalized.
During collection, the pinned SDK request is checked against the approved plan.
The evidence retains the normalized request and response. Offline verification
checks those facts and the analysis without the original provider HTTP bytes.

Each available provider response ID must identify exactly one retained Inspect
call across trials, source segments and resumed collection. Reusing a response
under a new local event ID is rejected. Generic retained-record imports keep
their own declared source identity semantics.

`openai/gpt-5.6-sol` and `openai/gpt-5.6-luna` additionally require
temperature `1` and an explicit non-null `reasoning_effort` in their plans.
The Inspect adapter passes that exact value to the SDK and requires the retained provider request to match
it. This bounded SDK support does not qualify either model's judging quality.
The [retained K2 pilot](https://github.com/invarlock/invarlock/tree/main/examples/judge-measurements/references/k2-32b-pilot)
binds Sol effort `none` and 480 completed trials. Both 40-unit analyses remain
`insufficient_evidence` because their interval widths exceed the frozen
maximum. The [Luna held-out reference](https://github.com/invarlock/invarlock/tree/main/examples/judge-measurements/references/k2-32b-luna-xhigh-heldout)
retains two executed final plans, 10,260 ratings and their reference-label
comparison. Each archive retains its own plan, source identity and outcome.
Its scope excludes other judge models, efforts and rubrics. The native judge
workflow leaves rubric development and reference-label review to the study
designer.

Install the core with its live-collection extra. Prepare `judge-request.yaml`
and review the preflight result before authorizing the last command, which
can make billable calls.

```bash
python -m pip install "invarlock[judge]"
# Supply the key selected by the grader prefix through your secret manager.
invarlock evaluate judge-request.yaml --preflight --json
INVARLOCK_ALLOW_JUDGE_NETWORK=1 invarlock evaluate judge-request.yaml --signing-key signer-private.pem --json
```

The process environment opt-in grants network access only within the configured
judge lifecycle, including SDK initialization and cleanup. Native capture and
other concurrent tasks retain the default network guard. Without that opt-in or
an already allowed caller policy, collection stops before model construction or
call admission. Use the scoped switch for native judge requests. The global
`INVARLOCK_ALLOW_NETWORK` switch is incompatible with strict native execution.
Preflight, retained-measurement import, verification and reporting remain offline.

The `judge` extra installs pinned Inspect, OpenAI/OpenRouter, Anthropic, Google,
and both HTTP client SDK dependencies directly. Collection, scoring,
retained-measurement import, verification and reporting are implemented in core.
For local source builds, use
`python -m pip install '.[judge]'` from the repository root. Offline import,
verification and reporting do not require the extra.

Review every call, token, cost and time cap first. The collector rejects custom
provider URLs and reads credentials only from its environment. Remove the
selected provider's base-URL variables and alternate-auth controls. The
collector rejects their presence even when empty. OpenAI calls explicitly select
`service_tier=default` for standard processing. Historical OpenAI requests
without the field replay unchanged without acquiring a standard-tier claim.
Providers may still cache prompts when Inspect response caching is off.
Include any cache-write charges in the cost reservations. The Anthropic
adapter's prompt-cache marker is bound into each recorded provider request.
Missing credentials, missing or mismatched SDK dependencies, and dependency
import failures stop collection preflight. These requirements do not apply to
offline import. The optional `execution.collection.scorer_id` defaults to `judge` and
`invocation_timeout_seconds` defaults to 3600. An omitted workspace defaults to
`<output.evidence>.judge-work`. Set an explicit workspace to resume after
changing only the final destination. Runtime resource profiles, installed
deterministic scorer execution and bootstrap overrides do not apply to
frozen-answer v3 requests.

Cost admission uses the declared per-call reservation. Retained token use and
available SDK cost fields support accounting, but do not verify a provider invoice.

## Native local judge collection

Select `runtime-provider-judge` to grade frozen text with a local
`hf_transformers` checkpoint, `llama_cpp` GGUF artifact or
[offline vLLM text profile](runtime-providers.md#offline-vllm-text). The judge is distinct
from the baseline and subject models whose answers it grades. This profile runs
the judge through InvarLock's authenticated native runtime, with local model
files, a pinned OCI image and network-disabled execution. No hosted SDK,
credential or judge network opt-in is required. A localhost HTTP endpoint is
still a service boundary and does not establish these native artifact bindings.

The judge model uses the existing artifact/runtime request shape. Native v1 and
captured v2 requests supply it as `comparison.judge.model`. Frozen-answer v3
requests use `execution.collection.model` and
`execution.collection.integration: runtime-provider-judge`. Keep the model path
and referenced support files beneath the request root. A captured request cannot
combine a local model with `comparison.judge.measurements` for offline import.
The separate collection configuration requires exactly three fields.

```json
{
  "profile": "runtime-provider-text-frozen-answer-v1",
  "max_calls": 2,
  "max_output_tokens": 256
}
```

The two reservations above cover one case, two sides and one 128-token rating
per side. Both bounds must cover the complete planned schedule. For more than
1,000 planned trials the local collector groups consecutive trials into
at most 1,000 sources of up to 16 trials each. Every trial retains its
identity. A source must still fit 16 MiB and the measurement budget can
bind earlier. Grouping does not increase the number of independent units
or change the analysis. Only `vllm_offline` permits physical batching.
Its native judge uses the batch profile and submits at most 16 trials per
source. Strict generation still requires `batch_size=1`. Context size, seed,
batch size and timeout belong to the authenticated model runtime settings.
This profile rejects the hosted `invocation_timeout_seconds` option. The private
request workspace holds a separate admission and result for each source.
An offline vLLM source can group trials even on small schedules. Completed
sources are reusable for unchanged inputs. An admission without its result
is ambiguous and cannot silently execute again. Retained measurements are
bounded to 384 MiB, including duplicated observations and outputs. Before
admitting another source, the collector counts exact retained bytes and
reserves 48 MiB for the next 16 MiB source, JSON escaping and repeated trial
data, plus a 1 MiB envelope. At eight or more planned sources, the worst-case
total exceeds 384 MiB. Supply durable checkpoints through the CLI workspace
or the SDK checkpoint directory.
This incremental reservation allows larger schedules when actual outputs are
small. If another source cannot fit, collection stops before the next admission,
preserves completed shards, and does not publish incomplete evidence.

The InvarLock process must already be inside the strict offline container for
local collection, with the judge artifact and backend resources mounted. For a
native v1 `mode: run` request with an explicit local judge model, the CLI runs
the baseline, subject and judge sequentially inside that one container. All
three roles must bind the container's declared `INVARLOCK_RUNTIME_IMAGE_DIGEST`.
The CLI needs no nested OCI workers or engine socket. Explicit
OCI engine, worker CPU/memory/user or entrypoint controls are rejected for this
inline path instead of being ignored. Other native run requests retain normal
host-orchestrated OCI execution. Normal host execution cannot use the local
profile by supplying a model path alone.
The boundary check confirms container intent plus a kernel-visible container
marker and rejects network, remote-code and third-party-plugin opt-ins. It does
not inspect the surrounding engine configuration or independently identify the
running image. The operator must launch the declared image with external network
isolation, a read-only root and reduced capabilities, and must verify its digest
before launch. The evidence binds that declared digest.

`INVARLOCK_JUDGE_RUNTIME_DEVICE` selects its device, falling back to
`INVARLOCK_RUNTIME_DEVICE`. Baseline and subject device overrides do not select
the judge device. The trusted runtime process can access any signing key
mounted into this container. Native v1 run mode does not provide host-separated
signing or an unsigned switch. To keep the signing key on a separate host, use
the frozen-answer collection and existing `judge_import` route, transferring the
unchanged runs, plan, measurements and analysis policy for publication.
See the
[runnable local judge example](https://github.com/invarlock/invarlock/blob/main/examples/native-local-judge/README.md)
for the HF Transformers and llama.cpp fixtures, container setup and generation
of complete frozen-answer v3 request files. These fixtures demonstrate setup only.

The plan declares `judge.model_identity.kind: local_weights` and binds
`weights_sha256` to `artifact_identity_sha256` of the complete canonical artifact
identity. This binds the provider's model, immutable revision, checkpoint or GGUF
content, and tokenizer identity as applicable. It is not the hash of a display
name, a mutable model directory path, or just one weight shard. Retain the
runtime image and backend identity separately to document execution provenance.

The plan's `prompt.runtime_format` selects the exact input sent to the direct
runtime. Omit it or use `canonical-json-v1` to send the complete canonical
normalized judge-request JSON. Set it to `chatml-v1` for a model that expects
ChatML. The renderer adds explicit role delimiters to the declared system,
user and assistant messages, followed by a final assistant prefix. No tokenizer-selected
chat template is applied. Other chat formats are not supported by this profile.

The selected format is part of the approved plan. Replay reconstructs the exact
rendered bytes and checks their runtime input digest. ChatML rejects embedded
role delimiters in message content before inference. Its system prompt and
rubric must explicitly describe the allowed JSON ratings. The renderer omits
the separate API response-format object from the ChatML messages. Changing
formats requires a new plan and workspace.

Select an artifact that can follow the declared input and return the plan's
JSON rating format. Generation uses temperature `0`, top-p `1`, an
explicit seed, `reasoning_effort: null`, no tools, no response cache, and one
attempt without retries.
Context and output bounds must fit the complete rendered request. A malformed
rating or interrupted admitted execution remains a retained failed or incomplete
outcome. It cannot authorize a new unrecorded attempt.

Retained `retained-runtime-provider-judge-v1` sources include the exact
artifact identity, runtime observation, provider receipt, ordered schedule,
input and output observations. Offline verification checks their mutual
bindings and reconstructs measurements and analysis without loading the model
or contacting a service. Signature authentication and replay do not independently
attest the host or guarantee identical results from a future runtime. Ordinary
judge precision, coverage, independent-unit and recipient trust requirements
still apply.

## OpenAI-compatible judge services

Use `openai-compatible-judge` for a vLLM, Ollama, LM Studio or explicitly selected
compatible service exposing `/v1/chat/completions`. The v3 collection block
references a configuration file and workspace, with an optional `scorer_id`.
It has no local `model` artifact binding and no `invocation_timeout_seconds`.
The native and captured judge recipes use the same collection configuration
with a runner containing only `scorer_id`.

```json
{
  "profile": "openai-compatible-text-frozen-answer-v1",
  "service": "vllm",
  "base_url": "http://127.0.0.1:8000/v1",
  "model": "judge-model",
  "authentication": "none",
  "request_timeout_seconds": 300,
  "max_calls": 2,
  "max_input_bytes": 131072,
  "max_output_tokens": 256
}
```

`service` accepts `vllm`, `ollama`, `lm_studio` or `openai_compatible`. The base
URL explicitly selects HTTP or HTTPS and a `/v1` path, without credentials,
query parameters or fragments. Authentication is either `none` or `bearer_env`.
The latter reads only `INVARLOCK_OPENAI_COMPATIBLE_API_KEY`. Keep credentials out
of request files. Bearer authentication requires HTTPS except on an explicit
loopback endpoint. Ambient OpenAI endpoint variables do not redirect this route.
The request timeout covers connection setup and reading and closing the
response stream. A response that arrives after the deadline produces a
transport error and contributes no rating.

Input-byte limits count aggregate canonical transmitted JSON bodies, excluding
authorization headers. Output-token limits reserve the planned calls.
When a service reports token usage, collection and replay reject a completion
count above the approved per-call output limit. If it omits usage, the retained
request proves the requested cap, but the actual token count cannot be checked
independently. The 2 MiB HTTP response limit and measurement-size limits
still apply.

This collector retains one source shard per call, so the evidence format's
1,000-shard limit allows at most 1,000 planned calls. That covers 500 paired
cases with one rating per side, or fewer cases with repetitions. Preflight rejects a larger
schedule. The 384 MiB measurement limit can bind earlier when responses are
large. Input-byte reservations are enforced while requests are prepared, before
any call is admitted.

The optional `response_format` is `json_object` by default or `json_schema` for
services that require an explicit strict schema. The endpoint example selects
`json_schema` for LM Studio and derives the rating enum from the frozen plan.
This choice is included in `judge.service_identity`, so changing it requires a
new plan and collection workspace.

The plan uses `judge.provider: openai_compatible`, the exact requested model,
an `approved_resolved_models` list containing that model, and
`model_identity: {kind: hosted_api, weights_sha256: null}`. Set an explicit
seed and `reasoning_effort: null`. Use one attempt, no retry and no response
cache. Its `service_identity`
binds the authored service family and the bare SHA-256 digest of the canonical
normalized base URL, including the trailing slash. The service may apply a chat
template. Transmitted settings cannot establish its internal implementation.

Preflight checks for `httpx==0.28.1` and any required bearer credential
without contacting the endpoint. Authorize actual collection with the
process-scoped `INVARLOCK_ALLOW_JUDGE_NETWORK=1` switch, including for loopback
HTTP. Retained `retained-openai-compatible-judge-v1` sources bind the exact wire
request, response, endpoint and normalized ratings to the frozen plan. Completed
checkpoints can be reused unchanged. An admitted request without its retained
result is ambiguous and cannot be automatically repeated. Replay, verification
and reporting remain offline and need only core InvarLock.

A reply can contain plausible rating text alongside an explicit refusal,
filter indicator or provider error. The compatible collector records such
an exchange as an unsuccessful trial. A current verifier rejects it if the
retained attempt instead claims a completed rating. Preserve earlier
records and their pinned reader for historical review. Do not reuse a
contradictory response as a new rating.

The authored service family and returned model identifiers or fingerprints are
service observations. They do not establish the underlying weights, backend
binary or host identity. Use `runtime-provider-judge` for authenticated direct
artifact execution. The
[endpoint example](https://github.com/invarlock/invarlock/blob/main/examples/openai-compatible-judge/README.md)
covers preparation, bounded collection, signing and independent verification.
It does not establish real-model qualification for every server version.

### Tested local configurations

Real execution checks used Qwen2.5-7B-Instruct to judge eight frozen answer pairs
from two distinct Mistral 7B models. Each configuration used separate plans for
per-case references and reference-free judging, with 16 ratings per plan.
The counts below measure whether the responses conformed to the rating
format. They give no estimate of judgment accuracy.

| Route | Tested configuration | Valid ratings across both plans |
| --- | --- | --- |
| Direct HF | Qwen2.5-7B-Instruct, explicit ChatML | 32/32 |
| Direct GGUF | Qwen2.5-7B-Instruct Q4_K_M, llama.cpp b10015, explicit ChatML | 27/32 |
| Ollama | 0.34.2, JSON-object responses | 32/32 |
| vLLM | 0.30.0, JSON-object responses | 32/32 |
| LM Studio | llmster 0.0.25+1, JSON-schema responses | 32/32 |

The HF checkpoint revision was
`a09a35458c702b33eeacc393d103063234e8bc28`. The GGUF file SHA-256 was
`65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`.
The five invalid GGUF responses contained fenced JSON and were rejected by the
strict rating parser. An earlier direct canonical-JSON plan produced 0/16 valid
ratings. Earlier LM Studio configurations failed because of a missing runtime
library and an unsupported JSON-object response format. Those failures were
retained separately from the corrected configurations.

A separate native run executed baseline, subject and local judge in one offline
container, produced signed evidence and completed both scheduled ratings.
An independently installed recipient replayed the fresh evidence, including
the native signature and verification receipt. These small studies all returned
`insufficient_evidence`. They establish execution and replay for the stated
configurations. They cannot establish statistical acceptance or general judge
accuracy.

For real passing comparisons, the existing
[Luna held-out reference](https://github.com/invarlock/invarlock/blob/main/examples/judge-measurements/references/k2-32b-luna-xhigh-heldout/README.md)
contains 422 grounded-QA cases and 1,288 extraction cases, totaling 10,260 ratings.
Both recorded policies pass independent replay. That reference exercises the
shared analysis and verification workflow with a hosted judge. Its results
cannot qualify a local judge's rating quality. Full local campaign records are retained
separately from the product source and are not distributed with these examples.

## Replay, authentication and acceptance

Evidence contains `plan.json`, `measurements.json`, `baseline_run.json`,
`subject_run.json`, `case_set.json`, `analysis_policy.json`, `analysis_result.json`
and `envelope.json`. Native requests additionally retain `native_capture.json`.
Captured v2 judge evidence retains the normalized evaluator runs and their
projection provenance, without `native_capture.json`. It uses the same judge
recipient policy and receipt contract as frozen-answer v3 evidence.
A deterministic captured-result trust profile cannot authorize judge evidence.
For a signed publication, the envelope binds all artifact digests and the
intended subject under `bounded-judge-fixed-benchmark-v1`.

The recipient maintains its own `judge-measurement-recipient-policy-v1` outside
the submitted evidence. It pins the signer identity and public-key fingerprint,
intended subject, exact artifact digests, metric and bounded decision scope.
An embedded public key cannot authorize itself. For a local subject,
`intended_subject` equals its attributed artifact digest. For a hosted subject,
it equals `invarlock.engine.evaluated_subject_digest(subject_run)`, the digest of
the complete service descriptor. Neither identity replaces the complete-run
pin or establishes current hosted behavior.

Obtain the authorized signer identity and key fingerprint independently.
Pin the exact plan, runs, measurements, analysis policy and recomputed
result. Run and case-set digests include the `sha256:` prefix. The four
canonical judge object digests use bare lowercase SHA-256 values. For native
evidence, the policy can also pin `bindings.native_capture_sha256` as a bare
digest. Include it when the recipient requires that specific runtime capture.

```json
{
  "format": "invarlock/judge-measurement-recipient-policy-v1",
  "decision_scope": "bounded-judge-fixed-benchmark-v1",
  "intended_subject": "sha256:<64 lowercase hexadecimal characters>",
  "required_metric_name": "factual-correctness",
  "trusted_signer": {
    "identity": "release-evidence-signer",
    "public_key_sha256": "sha256:<64 lowercase hexadecimal characters>"
  },
  "bindings": {
    "baseline_run_sha256": "sha256:<64 lowercase hexadecimal characters>",
    "subject_run_sha256": "sha256:<64 lowercase hexadecimal characters>",
    "case_set_sha256": "sha256:<64 lowercase hexadecimal characters>",
    "plan_sha256": "<64 lowercase hexadecimal characters>",
    "measurements_sha256": "<64 lowercase hexadecimal characters>",
    "analysis_policy_sha256": "<64 lowercase hexadecimal characters>",
    "analysis_result_sha256": "<64 lowercase hexadecimal characters>"
  },
  "required_decision": "pass"
}
```

Do not generate this policy by copying the submitted envelope. That would make
the submitted claims authorize themselves. Store the completed policy outside
the evidence directory and review it before verification.

The commands below assume a signed pack in `evidence/` and fresh external
output paths. An earlier unsigned example cannot pass verification.
Save the verifier's JSON and exit status before running the report command.

```bash
invarlock verify evidence --trust-profile recipient-policy.json \
  --receipt receipt.json \
  --verifier-signing-key verifier-private.pem \
  --verifier-identity release-verifier \
  --json
invarlock report evidence --html report.html --markdown report.md --junit report.xml --json
```

Read `authenticated`, `replayed`, `verified`, `accepted` and `decision`
separately. An authenticated submission can still fail a recipient binding
or replay check.

| Verification exit | Meaning |
| --- | --- |
| `0` | The required result passed and the recipient accepted it. |
| `2` | The CLI refused the invocation, for example because trust inputs were missing. |
| `4` | Verification or receipt writing failed. Check the reported errors. |
| `7` | The evidence verified, but the result was adverse, inconclusive or advisory. |

An advisory `pass` can therefore return `7` from `verify`. The separate
`evaluate --fail-on-policy` flag checks the published decision only. It
returns `7` for a regression or insufficient evidence.

Verification first creates an unsigned `invarlock/judge-verification-result-v1`
local result. When `--receipt` is present, both verifier options are required and
the command writes a separate Ed25519
`invarlock/judge-measurement-verification-receipt-v1` outside the evidence. Its
judge-specific signature binds the complete validated local result, verifier
identity and key fingerprint, recipient-policy digest and bounded decision scope.
The verification command's JSON field `ok` equals `accepted`.

Applications can use `verify_signed_judge_verification_receipt` to authenticate a
received receipt from independently sourced verifier and policy anchors, or
`replay_signed_judge_verification_receipt` to authenticate it and require exact
fresh evidence replay. `verify_stored_judge_result` performs the corresponding
fresh check for an unsigned stored local result. Receipts, stored results,
recipient policies and verifier keys used with evidence replay must remain
outside submitted evidence. For a signed receipt, check the authentication
result's `ok`, then read `result.accepted`. An authentic receipt can record a
rejection.

Reports replay retained artifacts but do not perform recipient authorization.
JSON, HTML and Markdown distinguish replay, signature presence and acceptance.
They show baseline/subject, requested and observed judge models, rubric, scale,
prompt summary, signer identity, artifact digests, coverage, interval and
threshold. Judge details default to the first 50 cases by ID. Repeat
`report --case-id ID` with up to 50 distinct IDs from the plan to select
cases in HTML or with `--explain`. Each input, answer and included reference
excerpt is limited to 2,000 characters. Treat those views as sensitive.
Selection changes only the display. Replay still covers the full measurements.

**Judge ratings** separates changes in case means by what the judge received.
For example, a lower mean with an identical answer and normalized judge
request is a reason to inspect the retained ratings. With changed answers,
compare both against the rubric. A changed request with the same answer
appears separately. Identical inputs cannot establish why a rating changed.

This check uses the recorded answer and request bindings. It keeps both
lower and higher ratings, counts a case once per direction and excludes
incomplete pairs from those denominators. Unconfirmed bindings remain
unclassified. A difference between the two sides can occur even when all
repeats agree within each side. The independent units, intervals and decision
remain as recorded.

JUnit marks advisory metrics as skipped and preserves their recorded
decision in the suite properties. For a required metric, regression is
a failure and insufficient evidence is an error. Each request carries
one metric.

The primary gate table shows the measured interval endpoints and required
directional threshold, along with completeness, independent-unit count and
precision requirements. It distinguishes evidence of a violation from bounds
that remain inconclusive. Method and family-confidence information apply to the
declared fixed benchmark. Required and advisory roles remain explicit.

## Statistical scope

The `fixed-benchmark-hoeffding-v1` method uses a distribution-free Hoeffding
bound for independent bounded units. The units need not be identically
distributed. Each planned case contributes two sides times the declared
repetitions. A valid bundle with failed or incomplete trials gives
`insufficient_evidence` and no intervals. Omitting a planned slot or
contradicting the source records fails validation.

With complete data, compute the paired effect as subject minus baseline.
Average repetitions per case, then cases per unit, then units with equal
weight. Both the paired effect and the subject mean get intervals.
The subject interval is descriptive unless the policy sets `subject_bound`.

For each decision gate, check `minimum_units` and `maximum_interval_width`
first. Too few units or an interval wider than the limit makes that gate
inconclusive. Otherwise apply the table below. Here `L` and `U` are the
gate's interval endpoints, `m` is `allowed_degradation` and `b` is
`subject_bound`.

| Gate | Direction | Pass | Regression |
| --- | --- | --- | --- |
| Paired effect | Higher is better | `L ≥ −m` | `U < −m` |
| Paired effect | Lower is better | `U ≤ m` | `L > m` |
| Subject floor | Higher is better | `L ≥ b` | `U < b` |
| Subject ceiling | Lower is better | `U ≤ b` | `L > b` |

Every other interval gives `insufficient_evidence`. For instance, with
higher scores preferred and a 0.1 margin, an effect interval of
[−0.12, +0.04] is inconclusive. Across required gates, regression takes
precedence over insufficient evidence. A pass requires all required gates
to pass. An advisory metric keeps its own decision. Combining only
advisory results gives insufficient evidence.

A distinct `unit_id` declares independence without proving it. Before collection,
retain the reason cases count as separate units and inspect shared source
identities, such as several questions from one document or turns from one
conversation. Shared text warrants review but cannot by itself prove dependence.

Balanced duplication can keep the same mean while making an incorrectly declared
sample size larger. For example, four effect units `[0.4, 0.4, 0, 0]` on support
`[-1, 1]`, with alpha `0.05` and one interval claim, give a clipped interval
`[-1, 1]`. Declaring 25 identical copies of each as 100 independent units gives
approximately `[-0.07162, 0.47162]`. The latter can pass a `0.1` degradation margin
while the former remains insufficient. This illustrative single-interval example
is not a complete judge policy, whose family must include all required claims.

Do not choose a favorable grouping after observing scores. Regrouping can change
both the quantity being estimated and its uncertainty because the method gives equal weight to
units. An alternative grouping requires a separately declared analysis with its
own interpretation, while the original evidence remains intact.

The declared `comparison_family_size` applies a Bonferroni adjustment to the
family error budget `alpha`. It is at least two for the subject and paired-effect
intervals, even when the subject interval is descriptive. When combining
metrics, use the same family alpha and reserve at least two claims per metric,
including advisory and incomplete results.
Direction, allowed degradation, optional subject bound, minimum units and maximum
interval width are declared before the decision. Missing or failed scheduled
trials cannot be silently discarded or replaced with extra successful samples.

Policy and other non-integer wire numbers are canonical decimal strings with at
most 15 fractional digits, no exponent and no unnecessary trailing zeros. Integer
counts remain integers. Replay uses the declared exact values, independent of
ambient floating-point settings. Plot geometry cannot change decisions.

A curated fixed benchmark supports a conclusion only for its declared benchmark
and independence assumptions. It does not establish traffic representativeness,
provider-hidden reasoning, general model quality or population-wide safety.

## Operational bounds and measured reference workload

The judge contracts use separate limits because a case, trial, attempt, request
and retained source are different objects. Repetitions multiply trials without
increasing the number of independent cases.

| Object | Contract ceiling |
| --- | ---: |
| Cases / independent-unit mappings | 10,000 |
| Repetitions per side | 10 |
| Scheduled trials | 200,000 |
| Attempts per imported trial | 3 |
| Live collector attempts per trial | 1 |
| Normalized request or retained response | 1 MiB |
| OpenAI-compatible HTTP response body | 2 MiB |
| Direct local collection | Up to 16,000 planned trials in 1,000 bounded sources |
| OpenAI-compatible collection | 1,000 planned calls |
| One retained expanded model event | 2 MiB |
| One retained source shard / source shards | 16 MiB / 1,000 |
| Canonical plan / measurements | 64 MiB / 384 MiB |
| Native or captured recipe / each captured or frozen run | 4 MiB / 128 MiB |
| Frozen-answer v3 analysis policy or collection file | 64 KiB each |
| Combined captured v2 or frozen-answer v3 input files | 384 MiB |
| Native capture / analysis result / envelope | 128 MiB / 1 MiB / 64 KiB |

Use the smallest applicable limit when planning a campaign. For example,
the 384 MiB input allowance must accommodate both runs and the other
referenced files together. Collection also reserves possible retained growth before
each active call, so large records can reduce effective concurrency or stop a
campaign before its call cap.

The final K2 extraction plan contains 1,288 cases with three repetitions
on each side, giving 7,728 calls. Its rendered grading requests
have a 3,628-byte median, 4,385-byte 95th percentile and 4,661-byte maximum. The
separate grounded-QA pack adds 2,532 calls, for 10,260 hosted calls across two
independently verified workflows. The maintained capacity test exercises 7,728
completed short trials through construction, source sharding and offline replay.

As an engineering reference, the 7,728-trial construction, sharding and offline
replay test completed in 8.6 seconds with a 468 MiB process RSS high-water mark
under CPython 3.12.13 on Darwin arm64. This one-machine observation is not a
latency or memory service level. It includes fixture construction in the same
process and excludes provider calls, network limits, checkpoint synchronization,
signing and report generation. Run the maintained capacity test on the intended
recipient host before selecting an operational allowance.

The retained 480-trial pilot completed in 265.454 seconds, with
260,271 input tokens, 3,868 output tokens and no incomplete trials. This one-run
observation used a 128-token output cap and does not predict performance for
another plan or host.

The final K2 plan caps output at 256 tokens, while the retained response contract
allows up to 1 MiB. Measure response-size tails, provider throughput, errors and
checkpoint overhead on the intended workload before estimating final collection
duration. The preflight call, token and cost ceilings limit admission.
They cannot forecast runtime.

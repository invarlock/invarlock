# Evaluation records

> **Reference**
>
> **Surface:** Captured evaluation records, paired runs and their evidence
> bindings.
>
> **Stability:** The core defines versioned public formats for captured
> evidence.
>
> **Use this page when:** Preparing an export, checking record pairing or
> reviewing a captured comparison.

A captured comparison pairs baseline and subject records by ID and checks
their inputs, references and metadata. Each run retains its own outputs,
errors and score provenance. To detect a case omitted from **both** runs,
pin the [planned case set](#policy-and-identity) before collection.

Use `invarlock/evaluation-request-v2` for captured requests. Recomputed and
recorded scores use `invarlock/evidence-pack-v2`. A signed pack has one
manifest signature. An unsigned local pack is for inspection only.
`verify` checks the recipient's policy, complete-run digests, normalized
request digest and signer fingerprint. Its external receipt uses
`invarlock/evidence-verification-receipt-v3`. Rendering a report does not
establish recipient acceptance.

Call `compare_runs(baseline=..., subject=..., policy=...)` to compare the
runs in Python. The result binds `bindings.baseline`, `bindings.subject`
and `bindings.policy`. Native pack v1 and receipt v1/v2 keep their own
contracts. Selecting `comparison.metric: judge` publishes separate
[judge measurements](judge-measurements.md) with their own trust inputs.

For the exact JSON schemas, see the files under `contracts/` and their synced
copies under `src/invarlock/_data/contracts/`.

## Record contracts

| Schema | Wire identifier | Meaning |
| --- | --- | --- |
| `evaluator_export.schema.json` | `invarlock/evaluator-export-v1` | Source-specific native payload with explicit evaluator version and run ID |
| `evaluation_run.schema.json` | `invarlock/evaluation-run-v1` | Complete canonical run with records and score provenance |
| `evaluation_case_set.schema.json` | `invarlock/evaluation-case-set-v1` | Independently reviewed IDs, inputs, expected values and metadata |
| `comparison_policy.schema.json` | `invarlock/comparison-policy-v1` | Metric, slice, sample, interval and subject-bound requirements |
| `multi_metric_comparison.schema.json` | `invarlock/multi-metric-comparison-v1` | Deterministically replayed paired results and three-way decision |
| `normalized_captured_request.schema.json` | `invarlock/evaluation-request-v2` | Path-free portable request identity stored inside the captured pack |

Runs require `format`, `source` (`name`, `version`), `run_id`, `artifact_digest`,
`source_digest`, `score_provenance`, and `records`. Every record has `id`, `input`,
`expected`, `output`, `scores`, `metadata`, `error`, and `context`. The run retains
null outputs and explicit errors. Likelihood scoring can use
a null output when valid reference-continuation facts are present. Matching IDs
must bind matching input, reference and metadata. Missing required scorer facts
produce `insufficient_evidence`. Duplicate IDs or changed paired facts are
integration errors.

An explicit row `error` on either side makes the pair unavailable for every
metric in each scope containing that pair. Otherwise the scorer determines
which facts are required.

| Metric kind | What counts as an available result |
| --- | --- |
| `exact_match`, `normalized_match`, `token_f1` | A string on each side. Empty text is an answer. Null and non-string outputs are unavailable. |
| `numeric_tolerance` | Any non-null answer. A malformed numeric answer scores zero. |
| `json_exact`, `json_fields` | JSON null is a value. Set `error` to mark a failed capture. A malformed JSON answer scores zero. |
| `recorded` | The approved score key on both sides. Zero is a valid score. |
| `normalized_nll_per_utf8_byte` | Bound reference-continuation likelihood facts on both sides. Answer text is optional. |

Any unavailable pair makes that metric and scope `insufficient_evidence`.
The row lists its ID in `missing_ids` and leaves both means, the delta,
the interval and any ratio unset. Complete metrics and slices still run.

This corrects captured comparison behavior after v0.17.0, which could score
unavailable text and numeric answers as zero and pass a permissive policy.
Exact-match capability reporting and comparison now share the output-availability
rule. The standalone deterministic `score` function retains its existing
zero-for-invalid-answer behavior. Native and judge scoring are unchanged.
Fresh captured evidence uses the corrected comparison during independent replay.
An older pack whose stored comparison counted such answers as usable fails
replay consistency (verification exit 6). Preserve it and create a new assessment
from the retained runs instead of editing signed bytes. Authenticating an older
receipt's signature does not rerun that comparison or revise its historical
verdict. No format identifiers or scorer descriptors change.

An `artifact_digest` attributes the run to a supplied artifact identity.
It does not prove inference. `source_digest` binds raw imported bytes when applicable and is
part of the complete run. Canonical `run_digest` covers the whole normalized run,
including provenance and all records, not just its model or schedule. Do not
substitute a raw export checksum for a complete-run pin.

`load_run` supports `invarlock`, `jsonl`, `evaluator-native-json`, `evaluator-json`,
`inspect-json`, `lm-eval-samples`, `promptfoo-jsonl` and `langfuse-json`.
These adapters import records without running a provider. A canonical
`invarlock` run supplies its own metadata. External adapters require an
explicit source, run ID and artifact or hosted service identity. Recorded
metrics also require approved score provenance. An external source can use
`artifact_digest: null` with the complete `service_identity` descriptor.
Canonical `adapter: invarlock`
runs carry their own descriptor and reject source identity overrides. The
external parser also binds the original file bytes through `source_digest`.

## Dedicated evaluator exports

For an existing pipeline, save its native cases or results as JSON and use
`adapter: evaluator-native-json` in the captured request. Dedicated mappings
cover all 19 maintained ecosystems. Keep the evaluator in its current
environment. Evaluate, verify and report in a separate core InvarLock
environment without the upstream SDK. The file follows its evaluator's JSON
profile. Exporting it requires neither a common envelope nor InvarLock.

For example, retain the planned IDs and serialize the Ragas
`SingleTurnSample` objects in the evaluator environment.

```python
import json

rows = [{"id": case_id, "sample": sample.model_dump(mode="json")}
        for case_id, sample in captured_samples]
if [row["id"] for row in rows] != planned_ids:
    raise ValueError("capture differs from the complete planned schedule")
with open("subject-native.json", "x", encoding="utf-8") as stream:
    json.dump(rows, stream, ensure_ascii=False, allow_nan=False)
```

`captured_samples` and the independently frozen `planned_ids` belong to your
workflow. Export the baseline in the same way, preserving failed cases. Declare
the raw file, actual SDK version, run ID and evaluated model identity in each
captured request source.

```yaml
path: subject-native.json
adapter: evaluator-native-json
source: {name: ragas, version: "0.4.3"}
run_id: subject-campaign
artifact_digest: "<actual model artifact digest>"
```

Use the version actually captured. For hosted models, declare
`artifact_digest: null` and the [complete service descriptor](#hosted-service-identity).
Pin an independently reviewed `expected_case_set_digest` in policy to reject
missing or changed scheduled cases, and an approved `expected_run_digest` on
each source when required. Raw-file digests bind the imported bytes. The
source name and version identify the attributed evaluator without proving
execution.

When the evaluator SDK and InvarLock dependency requirements are compatible,
the shared Python exporter also accepts native SDK objects directly.

```python
from importlib.metadata import version
from invarlock.engine import export_evaluator_result, evaluator_input_capabilities

run = export_evaluator_result(
    "ragas",
    [{"id": case_id, "sample": sample} for case_id, sample in captured_samples],
    "subject-export.json",
    expected_ids=planned_ids,
    source_version=version("ragas"),
    run_id="subject-campaign",
    artifact_digest=model_artifact_digest,
)
print(evaluator_input_capabilities(run))
```

This convenience API checks complete case membership before writing, refuses
an existing destination, and returns a validated canonical run. Its output is
an `invarlock/evaluator-export-v1` envelope consumed with
`adapter: evaluator-json`, using the same source/run/model declarations. For
hosted models pass `artifact_digest=None, service_identity=identity`.
Both adapters use the same source-specific mapping and downstream scorers.

Keep MLflow 3.14.0 in a separate environment. It requires
`cryptography<49`, while core InvarLock requires `cryptography>=50`. Export the
original prediction table as JSON and use `evaluator-native-json`. The SDK
serializer tests run from source with minimal dependencies. They do not
establish SDK and core co-installation.

The [native shape recipes](https://github.com/invarlock/invarlock/blob/main/examples/evaluator-qualification/maintained/CAPTURE.md#dedicated-native-shapes)
cover Harness, Inspect, Promptfoo, DeepEval, Ragas, LightEval, Hugging Face
Evaluate, Pydantic Evals, AutoEvals, OpenEvals, MLflow, Garak, OpenAI Evals,
Phoenix Evals, Langfuse, Opik, Azure AI Evaluation, Evidently and TruLens.
With compatible co-installation, Inspect EvalLog and Langfuse ExperimentResult
objects can be passed directly to the Python exporter. The raw-file route uses
Inspect's JSON log or bare public Langfuse ExperimentResult fields, including
`item_results`. This route requires no Langfuse-specific InvarLock envelope.

You can capture outputs before upstream grading. Scalar SDK wrappers accept
an optional `metric_result`. Using InvarLock's scorers requires no extra
evaluator call. Reference-free judge tasks may omit references where the
native profile permits. Exact match and NLL still require a reference.
Structured outputs remain JSON for compatible policies. Text-only scorers
do not stringify them. For aggregate reports, obtain the original per-case
prediction table or attempts.

Per-case string metadata supplies policy slices. Optional
`metadata.invarlock_scores` selects named finite numeric observations. Native
per-case numeric metrics are also retained where the profile defines them.
Recorded-score policies require explicit `score_provenance` at export/import
and matching `accepted_provenance` in policy. Numeric metrics do not become
likelihoods or judge calls. Preserve actual continuation facts under
`metadata.invarlock_likelihood` for NLL, and supply the separate complete judge
measurement contract for judging. See [scorer selection](#capture-and-explicit-input-projections)
and [policy requirements](#policy-and-identity).

## Langfuse experiments

`langfuse-json` imports the explicit `invarlock/langfuse-export-v1` capture
produced from a Langfuse Python experiment. It does not parse arbitrary dashboard
exports. The maintained exporter uses `langfuse==4.14.1`. The installed parser,
verification and reporting need no Langfuse SDK, account or network access.

Preserve a stable item ID and the complete independently selected case list.
The exporter rejects missing or duplicate results instead of accepting only
successful tasks. Structured inputs require an explicit text projection for
judge scoring. Exact match needs original answers and references. NLL requires
explicit continuation measurements. Judging requires a recipe and retained
judge attempts for each planned trial. Numeric Langfuse scores alone do not establish those facts.

Follow the [Langfuse handoff example](https://github.com/invarlock/invarlock/blob/main/examples/integrations/langfuse/README.md)
for capture, source identities, failed records and scorer-specific requirements.

## Hosted service identity

For a hosted service, a run can include `service_identity` only if
`artifact_digest` is `null`. Local artifact runs keep their existing
digest contract and need no extra field.

The service descriptor requires exactly the fields below. Use `null`
for an observed model or exposed revision that is unavailable.

| Field | Accepted value and meaning |
| --- | --- |
| `kind` | Exactly `hosted_service` |
| `provider`, `service`, `deployment`, `requested_model` | Nonempty strings, at most 512 characters each, describing the requested endpoint |
| `observed_model`, `exposed_revision` | Nonempty strings of at most 512 characters, or `null`. These are source-reported observations. |
| `configuration` | JSON object with at most 100 properties containing relevant non-secret settings |
| `configuration_digest` | `invarlock.engine.digest(configuration)` |
| `harness` | Closed object with nonempty `name` and `version` (at most 512 characters each), plus SHA-256 `source_digest` |
| `observation_window` | Closed object with `started_at` and `ended_at`, ordered UTC timestamps using `YYYY-MM-DDTHH:MM:SS[.microseconds]Z` |

The complete descriptor is limited to 1 MiB. Unknown fields, an inconsistent
configuration digest, invalid timestamps or a reversed window are rejected.
Identity strings reject ASCII control characters and all-whitespace values.
Fractional seconds, when present, contain one through six digits. The start
may equal the end.
`invarlock.engine.make_run` and `capture_evaluator_run` accept
`artifact_digest=None, service_identity=identity`. The configuration digest is
computed over the configuration object. The service identity digest covers
the complete descriptor. `run_digest` additionally binds all records and
run provenance. These are different identities and cannot substitute for one
another. The public `invarlock.engine.validate_service_identity(identity)`
validates the descriptor. `invarlock.engine.evaluated_subject_digest(run)` returns
the hosted descriptor digest or, for a local run, its explicit artifact digest.
It rejects a malformed hosted identity. Neither helper
authorizes the subject or replaces a complete-run pin.

Use the reviewed descriptor and explicitly mapped records to capture the run.

```python
from invarlock.engine import capture_evaluator_run, digest

identity["configuration_digest"] = digest(identity["configuration"])
run = capture_evaluator_run(
    rows,
    source={"name": "service-capture", "version": "1"},
    run_id="subject-campaign",
    artifact_digest=None,
    service_identity=identity,
)
```

The variables `identity` and `rows` must contain the complete descriptor and
actual captured facts. Canonical source bytes and complete-run anchors authenticate
what was supplied. A service label, revision string or digest of the descriptor
does not identify immutable model weights or attest execution. A hosted run
uses the captured request and verification path. It does not register a native
runtime provider or require provider access during offline replay. See the
[requalification guide](../user-guide/hosted-service-requalification.md) for
campaign preparation and interpretation.

## Capture and explicit input projections

`invarlock.engine.capture_evaluator_run` accepts explicitly mapped per-case rows
from any evaluator, with its actual source name/version, run ID and supplied
artifact digest, or `artifact_digest=None` with a hosted `service_identity`.
`evaluator_input_capabilities` reports usable counts and
unavailable IDs for `exact_match`, `normalized_nll_per_utf8_byte` and `judge`.
Availability describes the supplied facts. It cannot establish qualification
or prove upstream scorer execution.

For a structured input, `input_projection` may select an existing string with
`{"kind": "json-pointer", "pointer": "/input/question"}`. Pointers must be
rooted at `/input` or `/context` and select a string. The capture retains
the original input and context plus the exact projection binding. Paired
runs must agree on the
original input and projection configuration as well as the selected text.
Objects and arrays are never implicitly converted to text.
External adapter sources may declare the same projection in a captured request.
Canonical `adapter: invarlock` runs already contain their bindings and reject
source overrides, including a second projection.

Set `comparison.metric` to `exact_match`, `normalized_nll_per_utf8_byte` or
`judge` to select a scorer explicitly. Exact match and NLL must agree with the
single metric in the comparison policy. Omit this selector for an ordinary
multi-metric comparison. Judge uses a separate recipe and retained-call path.

## Captured reference likelihoods

The optional `likelihood` object accepts only the following fields.

| Field | Meaning |
| --- | --- |
| `basis` | Exactly `reference_continuation` |
| `logprob_sum` | Finite, zero or negative natural-log probability sum of the reference continuation |
| `token_count` | Positive integer count of measured reference tokens |
| `utf8_byte_count` | Positive integer equal to the reference string's UTF-8 byte length |
| `input_digest`, `reference_digest` | Canonical digests of the original input and reference |
| `artifact_digest`, `source` | Exact evaluated artifact and evaluator identity from the run. The artifact is `null` for hosted runs |
| `service_identity_digest` | Canonical digest of the service descriptor. Required for hosted likelihoods and absent for local artifacts. |
| `configuration_digest`, `tokenizer_digest` | Pins for the likelihood measurement configuration and tokenizer |

These facts must originate from an actual likelihood measurement. Generated
answer probabilities and summary losses have different semantics. With an input
projection, `input_digest` still identifies the preserved original input.

The NLL policy metric uses `direction: lower`, `unit: nats_per_utf8_byte`,
`aggregation: mean` and `ratio_max` in place of `maximum_regression`. Its
configuration requires `configuration_digest`, `baseline_tokenizer_digest` and
`subject_tokenizer_digest`. For hosted NLL, the policy has one shared
`configuration_digest`. Each hosted service descriptor and each likelihood
row must match it. Model identities, observation windows and tokenizers can
differ.

Score each record as `-logprob_sum / utf8_byte_count`. Divide the subject
mean by the baseline mean, giving each record equal weight. The interval uses
the native paired resampling method with the captured scope’s ID-sorted case
facts as its seed input. Interval width is measured in ratio units.
Reference and configuration bindings and the declared tokenizer identities are
checked before scoring. Replay does not execute the model or tokenizer, so their
measurement claims remain source assertions. The
[retained Mistral 7B sentinel](https://github.com/invarlock/invarlock/blob/main/examples/integrations/evaluator-live/references/mistral-7b-sentinel/README.md)
contains fresh generation and reference-likelihood measurements across all 19
maintained evaluator profiles, both import routes and two model artifacts. The
[Harness likelihood reference](https://github.com/invarlock/invarlock/blob/main/examples/captured-results/references/harness-likelihood/README.md)
is a smaller six-pair, same-model CPU control. Each reference qualifies its
recorded profile. Synthetic contract tests and exact-match results alone do not
establish likelihood measurement support.

Judge selection uses the separate judge recipe and retained measurement contract
through the same captured request. It does not reinterpret a `recorded` scalar
score as a native judge trial. `prompt.reference_mode: per_case` explicitly adds
the frozen string reference to each judge request as a separate field. Omitted
or `none` preserves the reference-free behavior. The reference never becomes part
of the evaluated model input. See [judge measurements](judge-measurements.md).

## Policy and identity

Policies contain 1 to 16 metrics and up to 16 metadata slices in addition to the
overall scope. Each metric selects a unique name, kind, closed configuration,
direction (`higher`/`lower`), unit, mean aggregation, minimum count, maximum
regression and maximum interval width. NLL replaces maximum regression with
`ratio_max`. Optional absolute limits on the subject mean are
`subject_minimum` and `subject_maximum`.

Every field in a slice's `where` object must match the record metadata.
See [joint slices](../user-guide/captured-results.md#catch-regressions-with-joint-slices)
for an example where each individual breakdown passes despite two subgroup losses.

For each metric and scope, read `baseline_mean`, `subject_mean` and `delta`
(subject minus baseline). For NLL, use `ratio` for the policy check. The
first applicable rule below determines the row's `decision`.

| In order | Condition | Decision |
| --- | --- | --- |
| 1 | A pair is unavailable or the scope has fewer pairs than `minimum_count` | `insufficient_evidence` |
| 2 | The change bound fails or the observed subject mean falls outside its configured limits | `regression` |
| 3 | The interval is wider than `maximum_interval_width` | `insufficient_evidence` |
| 4 | All checks pass | `pass` |

For higher-is-better metrics the lower endpoint must be at least
`-maximum_regression`. For lower-is-better recorded metrics the upper
endpoint must be at most `maximum_regression`. NLL uses the upper ratio
endpoint and `ratio_max`. Equality passes. A `regression` can therefore
reflect uncertainty at the boundary or an absolute subject limit, even if
the point estimate improved.

Across all rows, any `regression` takes precedence over
`insufficient_evidence`. Every row must pass for the comparison to pass.
The intervals describe individual scopes. They give no simultaneous coverage
guarantee for the entire policy.

Built-in captured kinds are `exact_match`, `normalized_match`,
`numeric_tolerance`, `json_exact`, `json_fields`, `token_f1`, and
`normalized_nll_per_utf8_byte`. Exact match and normalized NLL share native
scorer semantics while retaining captured-input assurance. `normalized_match` and `token_f1` pin
`unicode_version`. A recipient with an incompatible Unicode environment refuses
replay without issuing a receipt. `recorded` instead selects a `score_key` and
exact `accepted_provenance` (`kind`, `source`, `version`, `unit`, `rubric_digest`).
Both runs must match the approved provenance. Human and judge ratings
require a rubric digest. Verification authenticates the attributed values
and replays paired arithmetic. It cannot reproduce the original judgment.

With `json_fields`, each selected field contributes an equal share of the
score. For example, if the amount matches and the currency contains an
unpaired Unicode surrogate such as `"\ud83d"`, the answer scores 0.5 for
those two fields. A missing answer field also earns no credit for that
field. If the answer cannot be parsed as JSON, it scores zero overall.

**Verifier compatibility.**<span id="verifier-compatibility"></span>
The published v0.17.6 verifier cannot replay the
`json_fields` example with the unpaired surrogate above. `verify` exits
`2` (`verification_internal_error`) without an integrity result, policy
verdict or receipt. Upgrade the verifier and rerun `verify` on the unchanged
pack with the original trust inputs and a new receipt path. Authenticating
an existing receipt does not repeat scoring.

The warning applies to a selected field on either side of a scored pair.
A valid surrogate pair, a literal backslash followed by text, an unselected
field or an unavailable pair does not trigger it. An answer that fails to
parse as JSON scores zero on both versions. Preflight does not inspect
answers for this condition.

Supply valid JSON references with every selected field present and encodable
as UTF-8. Check references before evaluation. When a field is absent from the
answer, the scorer skips the value comparison and can leave an encoding
problem in the corresponding reference field undetected.

Recorded scores are converted to binary64 floats before comparison. Large JSON
integers can lose distinctions during conversion, and subtracting rounded means
can differ from the exact mean of paired differences. Finite inputs can also
overflow intermediate sums or differences. These comparisons raise
`EvaluationRecordsError` with a finite-numeric-range message. The captured CLI
returns a structured failure without publishing evidence. This refusal does not
imply that the exact mathematical mean is infinite.

With binary64 normalized NLL, subnormal means can underflow and
alter a ratio. Every sampled baseline mean must be positive, so even identical
`[0, 1]` inputs can be refused when a bootstrap draw contains only zeros. Failed
draws are not discarded or retried. These comparisons do not promise exact
integer or real arithmetic.

Pin an independently reviewed case set in policy as `expected_case_set_digest`.
Use `freeze_case_set`, `case_set_digest` and `validate_run_case_set` to check
each run against that schedule. Two captures can agree and still omit the
same cases.

`normalize_captured_request` strips physical source/output paths and binds each
adapter, complete run digest, explicit `expected_run_digest` when authored,
source overrides, and policy digest. `captured_request_digest` hashes those
canonical portable bytes. An explicit run pin is semantic and is not dropped
even when equal to the derived run digest. Relocating a request tree changes no
portable identity. Changing a source, provenance, policy or pin can change it.
Use the SDK helpers to derive the portable pins.

### Scoring equivalence and input identity

A scorer can treat two answers as equivalent while their complete-run pins
remain different. The effect depends on which fields changed.

| Change to a validated canonical run | Scoring effect | Complete-run pin | Planned case-set pin |
| --- | --- | --- | --- |
| Reorder JSON object keys only | Unchanged | Unchanged | Unchanged |
| Reorder records, keeping the same IDs and facts | Captured comparison still pairs by ID | Changes | Unchanged. Cases are ordered canonically by ID |
| Change an output's letter case or whitespace under `normalized_match` with case folding enabled | Unchanged when normalized text is identical | Changes | Unchanged. Outputs are not case-set inputs |
| Make the same equivalent reference-text change on both sides under that scorer | Per-record score unchanged | Changes | Changes. References are case-set inputs |
| Change metadata on both sides | Can change slice membership. An unused key does not affect scores | Changes | Changes |
| Change input text on both sides without changing retained answers | Scoring retained answers can stay unchanged. This does not establish equivalent model behavior | Changes | Changes |

These rows assume all other run fields remain fixed. A raw export's physical
checksum can change when its JSON formatting changes, even if the parsed
object is equivalent. If an import retains that new checksum in `source_digest`,
the complete-run pin changes too. These captured-run rules do not relax native
provider requirements for an identical ordered schedule.

Keep scorer normalization inside scoring. Do not normalize retained answers or
references merely to preserve an old pin. A changed complete run requires its
own reviewed identity, even if every score and the final verdict stay the same.

## Explain an additive score change

The standalone `examples/score_contributions.py` recipe produces a descriptive
breakdown without changing a report, policy, interval or signed evidence. Run
its synthetic example from the checkout.

```bash
python examples/score_contributions.py
```

For a complete additive scalar metric, supply one `PairedCase` per case and the
reported delta to `mean_contributions`. Convert retained captured scores with
`Fraction.from_float(float(score))`. Give each case its own unit for the ordinary
equal-case mean. For judge scores, use `Fraction(decimal_score_string)`, average
repetitions within each case first, and preserve the plan's declared unit IDs.
The recipe gives units equal weight and cases equal weight within their unit.
It does not infer independence or validate a judging plan.

Use the same numeric units for case means and `reported_delta`. For a native
exact-match or scorer-extension report, the reported comparison is in percentage
points. Convert its stored float with `Fraction.from_float`, then divide by
`100` when the supplied case scores remain in `[0, 1]`. Captured scalar deltas
and judge effect means already use score units. Contributions always describe
subject minus baseline. A negative contribution can be an improvement for a
lower-is-better metric. The recipe does not classify that change.

Each selected case has an exact rational weight and signed contribution. The
visible contributions plus the omitted contribution equal the exact delta. The
`rounding_residual` field is the supplied reported delta minus that exact delta.
Adding it recovers the reported total. This equality holds even if the caller
supplies the wrong total, weights or units, so it does not prove rounding caused
the gap. Investigate discrepancies against the validated source workflow. All
rational values are strings so JSON conversion introduces no further rounding.
The output has no verification authority. It does not explain uncertainty,
causality, missing observations or a normalized-NLL ratio, and rankings apply
only within one additive metric and scope. Validate the complete source workflow
before constructing its inputs. Do not use a favorable subset to replace it.

## Captured pack contents<span id="pack-boundary"></span>

Captured pack v2 has exactly `manifest.json`, `checksums.sha256`, `request.json`,
`inputs/policy.json`, `records/baseline.json`, `records/subject.json`, and
`reports/evaluation.report.json`. Signed packs also have
`manifest.signature.json`. Packs with `authentication: unsigned_local` have
no signature and a null signing-key fingerprint. The signature uses the existing
`invarlock/evidence-pack-signature-v1` envelope over the canonical manifest.
There is no second signed comparison envelope, embedded verification receipt,
or implicit legacy migration.

Captured readers check each file against its byte allowance before opening it,
then bound the read request by the observed file size plus one byte. They still
recheck descriptor and path identity and reject growth, truncation or replacement.
This avoids a ceiling-sized read allocation for a small file.
Parsing, validation and rendering can use additional memory.

The normalized request, policy, records and report are canonical JSON with a
final LF. The checksum ledger uses fixed payload paths. `comparison_id` hashes
the canonical object containing `kind: captured`, the normalized request digest,
both run digests and the policy digest. It identifies the comparison inputs.
Extra files/directories, path traversal, symlinks, duplicate keys, non-finite
numbers and byte-limit violations are rejected. Payloads must be regular files.
Verification checks a stable snapshot and validates their digests.
Publication is atomic and no-clobber. Keep receipts and rendered outputs outside
the immutable pack. See [capacity](evaluation-capacity.md),
[reports and receipt scopes](reports.md), and the
[signed trust-profile flow](../user-guide/captured-results.md#signed-handoff).

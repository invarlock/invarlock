# Write an evaluation request<span id="evaluation-request"></span>

> **User guide**
>
> **Outcome:** Write a native request to run both models or import complete
> provider results.
>
> **Audience:** Evaluation operators and integration engineers.
>
> **Prerequisites:** Pinned inputs, provider settings, a policy for one scorer
> and a new output path relative to the request. Supply a local JSONL source
> for a run or a canonical schedule for an import.

Use a native request to compare one baseline with one subject. The
[request schema](https://github.com/invarlock/invarlock/blob/main/contracts/evaluation_request.schema.json)
binds the artifacts, data, task, runtime settings, scorer, policy, optional
observations and a new evidence destination.

The host controls network access, the OCI engine, executables, secrets and
approved runtime digests. A request cannot grant itself those permissions.

Choose a request by the inputs you have. All three formats use
`invarlock evaluate`.

- **Models or native provider sidecars.** Use `invarlock/evaluation-request-v1`
  with any built-in scorer. Choose a mode below.
- **Paired evaluator records.** Use `invarlock/evaluation-request-v2` in
  [captured mode](captured-results.md).
- **Frozen answers and a judge plan.** Use `invarlock/evaluation-request-v3`.
  Choose [`judge_import` for retained calls or `judge_collect` for new ratings](../reference/judge-measurements.md#frozen-answer-requests-and-preflight).

## Choose the execution mode

**`run`** prepares a schedule from your digest-pinned local JSONL file and
scores both sides in the Docker or Podman image you select.

**`import`** replays complete native provider sidecars locally without an
OCI engine. Give a safe relative path to the canonical schedule JSON.
Include ordered observations, identities and runtime bindings so InvarLock
can reconstruct the paired records. An aggregate score alone is insufficient.

## Request fields<span id="request-anatomy"></span>

The root object has four required fields and one optional field:

| Field | Purpose |
| --- | --- |
| `format_version` | Selects `invarlock/evaluation-request-v1` |
| `comparison` | Names baseline, subject, dataset, task, policy, and exactly one built-in metric or scorer-extension binding |
| `execution` | Selects the closed `run` or `import` shape |
| `observations` | Optionally names canonical JSON context to authenticate with the comparison |
| `output` | Names one safe request-relative, no-clobber evidence directory |

Unknown fields are rejected. A misspelling or unsupported setting is therefore
a request error rather than an ignored option.

## Run request example<span id="complete-run-request"></span>

Run mode requires request-relative artifact paths and a pinned local JSONL
dataset object:

```yaml
format_version: invarlock/evaluation-request-v1
comparison:
  baseline:
    artifact:
      path: artifacts/baseline
      model_id: acme/baseline
      locator: hf://acme/baseline@0123456789abcdef0123456789abcdef01234567
    runtime:
      provider: hf_transformers
      settings:
        batch_size: 1
        checkpoint_tree_sha256: "1111111111111111111111111111111111111111111111111111111111111111"
        context_length: 2048
        immutable_revision: "0123456789abcdef0123456789abcdef01234567"
        max_output_tokens: 64
        offline: true
        seed: 7
        timeout_seconds: 300
        tokenizer_metadata_sha256: "3333333333333333333333333333333333333333333333333333333333333333"
  subject:
    artifact:
      path: artifacts/subject
      model_id: acme/subject
      locator: hf://acme/subject@fedcba9876543210fedcba9876543210fedcba98
    runtime:
      provider: hf_transformers
      settings:
        batch_size: 1
        checkpoint_tree_sha256: "2222222222222222222222222222222222222222222222222222222222222222"
        context_length: 2048
        immutable_revision: fedcba9876543210fedcba9876543210fedcba98
        max_output_tokens: 64
        offline: true
        seed: 7
        timeout_seconds: 300
        tokenizer_metadata_sha256: "3333333333333333333333333333333333333333333333333333333333333333"
  dataset:
    path: inputs/release-regression.jsonl
    sha256: "4444444444444444444444444444444444444444444444444444444444444444"
    format: jsonl
    name: release-regression
    split: validation
    input_field: prompt
    expected_output_field: expected
    id_field: case_id
    limit: 400
  policy: policy/acceptance.json
  task: text_causal
  metric: normalized_nll_per_utf8_byte
execution:
  mode: run
output:
  evidence: evidence/release-001
```

Replace the example digests with values derived from the exact files. HF
provider settings accept 64 lowercase hexadecimal characters with or without
`sha256:`. The dataset digest must omit the prefix.

### Dataset for a run<span id="run-mode-dataset-object"></span>

| Field | Required | Meaning |
| --- | --- | --- |
| `path` | Yes | Existing request-relative regular JSONL file |
| `sha256` | Yes | Bare lowercase SHA-256 of the exact source bytes |
| `format` | Yes | Exactly `jsonl` |
| `name` | Yes | Logical dataset name recorded in schedule identity |
| `split` | Yes | Logical split recorded in schedule identity |
| `input_field` | Yes | Top-level text field mapped to the `prompt` input part |
| `expected_output_field` | Yes | Distinct top-level text field mapped to `expected_output` |
| `id_field` | No | Distinct top-level text field mapped to stable `record_id` |
| `content_role` | With any content field | Canonical role assigned to the content part; vision-text uses `image` |
| `content_id_field` | With any content field | Name of the field holding the content ID |
| `content_sha256_field` | With any content field | Name of the field holding the bare lowercase SHA-256 of the content bytes |
| `content_byte_length_field` | With any content field | Name of the field holding the positive byte length |
| `content_media_type_field` | With any content field | Name of the field holding the canonical media type |
| `limit` | No | Exact prefix length, from 1 through 10,000 |

InvarLock checks the size and digest of the entire source before parsing
only the selected lines in order. The source and canonical schedule each
have a 16 MiB limit. Select at most 10,000 records. With `limit: 400`, the
file must contain at least 400 lines. Even edits after line 400 change the
source digest. InvarLock derives `input_sha256` for each selected record.
Without `id_field`, record IDs are
`record/00000000`, `record/00000001`, and so on. The resulting canonical
schedule identity binds the source digest, name, fixed config
`evaluation-records-jsonl-v1`, split, order, and selected records. The normalized
request separately preserves the exact source path, digest, field mapping, and
limit; both objects are bound into the evidence.

In the selected lines, blank lines, non-object rows, missing fields,
invalid field types and duplicate record IDs cause an error. Fields
not named by the mapping may remain in the source, but they are not copied into
the schedule.

`content_role` and all four content-field mappings are supplied together or
omitted together. A text-only record becomes one `prompt` text part. A record
with content mappings becomes one content part followed by one `prompt` text
part. The content part carries the declared role, content ID, media type, byte
length, and SHA-256. The schedule contains no host path or URI. The selected
provider resolves content IDs inside its separately authorized content store
and authenticates the bytes before use. `vision_text_generation` requires role
`image`. The text tasks reject content mappings.

## Task and structured inputs<span id="task-and-structured-input-contract"></span>

`comparison.task` is a canonical provider capability identifier. The request,
canonical schedule, both provider capability declarations, both evaluation
batches, and both receipts must agree on it. `text_causal` is the built-in
Hugging Face task. `vision_text_generation` is implemented by the optional
Hugging Face vision-text provider. The contract also reserves canonical
`masked_language` and `text_seq2seq` identifiers so future providers can share
the same schedule and evidence boundaries; no built-in execution path is
assigned to those identifiers.

Every scheduled record carries ordered `input_parts`. Text parts include their
canonical role, text, and text digest. Content parts include a role,
content-safe identifier, media type, byte length, and digest. `input_sha256` is
derived from the entire ordered part list, so changing a prompt, reordering
parts, or changing a content binding changes the schedule identity.

The schedule authenticates the declaration, not the host object by itself. In
run mode, preflight resolves the caller-authorized provider store and proves
that each selected content ID currently names matching bytes and valid media.
The worker repeats that validation from the exact parsed schedule before model
preparation, and the scorer reopens the object before use. No host path or store
authority enters the portable schedule.

### Comparison sides

Each side has the same shape:

- `artifact.path` identifies local request-owned material in run mode;
- `artifact.model_id` and `artifact.locator` provide portable logical identity;
- `runtime.provider` selects one installed ABI implementation; and
- `runtime.settings` carries only provider-owned JSON scalar settings.

For local HF snapshots, derive `checkpoint_tree_sha256` and
`tokenizer_metadata_sha256` with the public helpers in
[Configure runtime providers](runtime-providers.md#hugging-face-transformers). The
provider verifies the declared tree and tokenizer contract against the loaded
artifact before and after scoring where required.

The baseline and subject may use different providers only when both declare the
selected task and built-in or collection metric. A cross-runtime comparison records behavior under two
authenticated runtime configurations; it does not assert that their generation
semantics are identical beyond the bound inputs and settings.

## Built-in metrics and derived measurements<span id="supported-metrics"></span>

### `exact_match`

Each side receives score `1` when its authenticated `output_text` is exactly the
scheduled `expected_output`, otherwise `0`. Equality does not trim whitespace,
case-fold, normalize Unicode, or extract an answer. The point comparison is:

```text
delta_pp = math.fsum(subject_i - baseline_i) / record_count * 100.0
```

The v3 report counts improvements, regressions, joint passes and joint
failures. It also gives the exact two-sided McNemar probability. For the
metric check, compare the lower bound of the continuity-corrected paired
Newcombe 95% interval with `policy.metrics.exact_match.delta_min_pp`.
Equality passes.

To reproduce the point delta, sum the paired differences, divide by the
record count, then multiply by `100.0`. Subtracting rounded side means can
change the result. See [arithmetic and replay](../assurance/decision-semantics.md#arithmetic-and-replay).

### `normalized_nll_per_utf8_byte`

For each successful record, the provider teacher-forces the authenticated
expected continuation and supplies finite `logprob_sum`, positive `token_count`,
and positive `utf8_byte_count`. InvarLock verifies the byte count against the
scheduled target and derives:

```text
record_nll = -logprob_sum / utf8_byte_count
ratio = arithmetic_mean(subject_record_nll) / arithmetic_mean(baseline_record_nll)
```

The baseline mean must be positive. The metric-bound check passes only when the interval's
upper bound is at most
`policy.metrics.normalized_nll_per_utf8_byte.ratio_max`.

This ratio is insensitive to tokenizer token-count differences because target
UTF-8 bytes are the normalization unit. It is not perplexity and is not a pooled
byte-weighted loss. It measures expected-continuation likelihood regression
under the authenticated prompt, target, provider, and runtime; it is not a
general model-quality measure.

### `judge`

Select this built-in scorer when generated text needs bounded rubric-based
ratings. Keep the native baseline, subject, dataset and execution fields, and
add this comparison fragment:

```yaml
comparison:
  metric: judge
  policy: judge-policy.json
  judge:
    workspace: judge-work
    signer_identity: evaluation-signer
```

The policy uses `invarlock/native-judge-policy-v1` and binds the rubric,
judge identity and configuration, rating scale, independent-unit assignments,
repetitions, analysis thresholds and collection budgets. Create a complete
starting workspace with `invarlock evaluate --init demo --example native-judge`.
Its illustrative model digests and two cases must be replaced before use.

Native judging requires exactly one text input part per record; image/content
inputs are rejected. Run mode first collects authenticated answers through the
provider's text-output surface and freezes the runtime capture. Import mode
authenticates complete provider sidecars bound to the same judge policy. Both then collect ratings
through the selected collector. Inspect-based hosted collection uses the
optional `invarlock[judge]` SDK dependencies; native local and OpenAI-compatible
collectors do not. Preflight validates prerequisites and complete reservations
without model or judge calls. Native model execution remains network-disabled.
Hosted and compatible-service collection requires
`INVARLOCK_ALLOW_JUDGE_NETWORK=1` for the evaluation command; preflight and offline
replay need no network permission. The local profile needs no network opt-in.
Each collector enforces its declared reservation limits.

The private judge workspace supports resuming admitted trials against the same
frozen answers. Changed models, data, rubric, policy or runtime identities need
a new workspace. Repeated ratings do not create more independent tasks. Unless
`plan.prompt.reference_mode: per_case` is selected, authenticated expected
outputs are not sent to the judge.

Judge evidence has a separate envelope, analysis and recipient-policy contract;
it does not use the comparison-report-v3 interval or native pack-v1 receipt
shown for exact match and NLL. Follow the
[native judge starter](https://github.com/invarlock/invarlock/blob/main/examples/native-judge/README.md)
through collection, independent verification, reporting and recovery, and use the
[judge reference](../reference/judge-measurements.md) for exact contracts.

### Derived perplexity ratio<span id="derived-perplexity-interpretation"></span>

For a normalized-NLL report, InvarLock derives token-normalized NLL when both
artifacts bind the same authenticated tokenizer and each pair has the same
positive target-token count:

```text
record_nll = -logprob_sum / token_count
```

Each side perplexity is the exponential of token-weighted mean NLL. The report
records both side perplexities, their ratio, the tokenizer digest, and total
target-token count. If the facts are not comparable, it records a deterministic
unavailable reason.

The perplexity ratio is verifier-derived interpretation only. It is not a
selectable metric and has no policy threshold, confidence interval, or verdict
authority.

The built-in HF provider supports exact-match and normalized-NLL collection for `text_causal`. The
built-in GGUF, TensorRT-LLM, and Hugging Face vision-text providers currently
support exact match for their declared tasks. Import execution support remains
provider-specific: both imported provider receipts must declare the selected
task and collection metric. Judge and deterministic scorer extensions collect authenticated text outputs
through the exact-match provider surface. Judge then performs separately bounded
collection against those frozen outputs; deterministic extensions replay locally.

## Configure a deterministic scorer extension<span id="deterministic-scorer-extension"></span>

`comparison` selects exactly one built-in `metric` or one complete
`scorer_extension` binding. It cannot contain both. A binding has this closed
shape:

```yaml
scorer_extension:
  format_version: invarlock/scorer-extension-binding-v1
  scorer_abi: "1"
  scorer_id: example.token_f1
  scorer_version: 1.0.0
  descriptor_sha256: "5555555555555555555555555555555555555555555555555555555555555555"
  configuration:
    lowercase: true
  configuration_sha256: "6666666666666666666666666666666666666666666666666666666666666666"
```

The digests are illustrative. The descriptor binds supported tasks, text
output, configuration schema, replay mode, unit-interval value semantics,
arithmetic-mean aggregation and higher-is-better direction. Network access,
external models and externally assigned ratings are excluded from deterministic
extension replay. The configuration digest covers canonical JSON configuration
bytes.

Providers collect ordinary authenticated text outputs. The scorer receives
exactly `expected_output`, `output_text`, and `output_sha256` for each ordered
record, even when the underlying schedule also contains authenticated content.
It returns one deterministic value from `0` through `1` per record. InvarLock
computes both arithmetic means, the subject-minus-baseline percentage-point
delta, the deterministic paired schedule-resampling interval, and the verdict.

Strict evaluation and verification require an explicitly authorized scorer.
Authorize the installed entry point separately for evaluation and verification
with `--allow-installed-scorers` or `INVARLOCK_ALLOW_INSTALLED_SCORERS=1`.
The Python API
accepts an explicit `ScorerExtensionRegistry` containing an installed or
caller-injected scorer.
The scorer ID, version, descriptor digest, configuration digest, task, input
kinds, output kind, pairing, source facts, and replay result must all agree.
Replay runs twice and must produce byte-identical canonical results.

Core supplies five deterministic scorers for normalized matching, numeric
tolerance, JSON fields, exact JSON and token F1. Their IDs and authorization
rules are listed in the [scorer contract](../reference/contracts.md#deterministic-scorer-extension).
Additional implementations, such as VQA answer normalization, require explicit
authorization. SQL
or code execution, model-based semantic similarity, network services and externally assigned ratings,
external models, and LLM judges are excluded from the scorer-extension contract.
Use the built-in [`judge` scorer](#judge) for bounded rubric-based text grading
with its separate collection and replay contract.

## Attach optional observations<span id="authenticated-optional-observations"></span>

The optional root `observations` array attaches canonical JSON context to the
same signed evidence transaction:

```yaml
observations:
  - id: subject-spectral
    kind: spectral
    scope: subject
    path: observations/subject-spectral.json
```

Each entry has a unique canonical ID, a canonical kind, a scope of
`comparison`, `baseline`, or `subject`, and a request-relative path to a
canonical JSON object. Evaluation reads the bytes without following links,
requires canonical encoding and a maximum size of 1 MiB. Native pack-v1 evidence
places the payload under `observations/<id>.json`. Its signed manifest binds the
digest, kind, scope, comparison, schedule, policy, and both artifact identities.
Strict verification replays those bindings, and the evidence report renders the payload
in a separate context section.

Native judge evidence instead retains the observation payloads inside
`native_capture.json`, authenticated by its signed judge envelope. Captured v2
requests do not accept the root `observations` field.

Observations are authenticated context. The selected paired comparison, its
paired interval, and policy are the complete acceptance calculation. Adding,
removing, or changing a native pack-v1 observation changes the request-bound
comparison ID and therefore creates a different signed transaction, but cannot
alter the paired statistics or verdict for otherwise identical inputs. Any byte change
after publication invalidates bundle integrity. Spectral, random-matrix, and
variance summaries from `invarlock[diagnostics]` use this path. The
[SPDX 3.0.1 AI observation example](https://github.com/invarlock/invarlock/tree/main/examples/integrations/spdx-ai-observation)
shows how to retain an external document, its exact source digest, validation
status, and an artifact cross-binding without granting it acceptance authority.

## Check the interval and sample requirements<span id="interval-and-sample-controlled-verdict"></span>

New exact-match reports use `newcombe_hybrid_score_paired_v2`, scope
`paired_binary_outcomes`, and interval mass `0.95`. The lower bound controls the
exact-match policy. Paired regression and improvement counts plus the exact
McNemar probability provide supporting context but do not override that bound.
Strict verification continues to reconstruct
`newcombe_hybrid_score_paired_v1` for a signed
`invarlock/comparison-report-v1` pack.

Normalized-NLL reports use `paired_percentile_bootstrap_sha256_v1` with:

- scope `authenticated_schedule`;
- interval mass `0.95`;
- 2,048 replicates; and
- index draws derived deterministically from the authenticated schedule digest,
  replicate number, and draw number.

Each replicate resamples paired positions, so baseline and subject observations
for one scheduled record remain coupled. The upper bound controls the
normalized-NLL policy. A favorable point estimate cannot override an interval
that crosses the policy limit.

For exact match, normalized NLL and deterministic extensions, a metric policy
may optionally add a coupled record-count and interval-width
requirement. Exact match and scorer extensions pair `minimum_record_count` with
`maximum_interval_width_pp`; normalized NLL pairs it with
`maximum_interval_width_ratio`. Exact match may independently add
`minimum_side_accuracy`, a finite floor from `0` through `1` that both baseline
and subject means must meet. The final v3 report passes only when the metric
bound and every configured count, width, and side-accuracy check pass.
Preflight can validate the count but marks interval width and side accuracy
pending until execution.

The normalized-NLL and deterministic-extension intervals describe deterministic
resampling over the authenticated finite schedule. They are not population
confidence intervals, proof of dataset representativeness, or general
model-quality claims.

## Run workers in OCI containers<span id="oci-delegation-for-run-mode"></span>

For host-orchestrated `execution.mode: run`, the CLI launches workers in Docker
or Podman. An explicit native local judge instead requires the
[inline container path](../reference/judge-measurements.md#native-local-judge-collection):
all three model roles run sequentially in an already started strict container,
and a mounted signing key is available to that runtime process. The host CLI
does not automatically create that local-judge container. Caller-owned
CLI options or environment variables provide:

| Concern | CLI option |
| --- | --- |
| Evidence-signing private key | `--signing-key` |
| Shared runtime image default | `--runtime-image`, `--runtime-image-digest` |
| Baseline image override | `--baseline-runtime-image`, `--baseline-runtime-image-digest` |
| Subject image override | `--subject-runtime-image`, `--subject-runtime-image-digest` |
| OCI engine | `--container-engine` (`docker` or `podman`) |
| Per-worker CPU ceiling | `--runtime-cpus` (default `4`) |
| Per-worker memory ceiling | `--runtime-memory-mib` (default `65536`) |
| Non-root worker identity | `--runtime-user` (default `65532:65532`) |
| Shared device | `--runtime-device` (`cpu`, `cuda`, or `cuda:<index>`) |
| Per-side override | `--baseline-runtime-device`, `--subject-runtime-device` |
| Shared or per-side worker profile | `--runtime-entrypoint`, `--baseline-runtime-entrypoint`, `--subject-runtime-entrypoint` |

The host authenticates the source and prepares the canonical schedule before
launching one constrained worker per side. The launcher uses `--pull=never`,
disables container networking, drops capabilities, and sets a read-only
container root. It also applies caller-owned CPU and memory ceilings, a numeric
non-root identity, and a finite deadline derived from the provider timeout and
authenticated schedule length. Each worker receives only its own artifact and support
resources read-only plus an isolated writable output directory. The host
validates both outputs, publishes `output.evidence`, and signs it; the signing
key is never mounted into either worker.

Common image, device, and entrypoint options are defaults. Per-side options
allow different digest-pinned images or devices. Workers that share a generic
or identical CUDA selector run sequentially; workers assigned explicitly
different CUDA indexes can run in parallel.

The request cannot enable network or remote code in model workers. Native judge
collection uses the separately authorized collector described above. Runtime-image
identity, device selection, resource ceilings, and worker identity remain
caller-controlled so submitted YAML cannot grant itself host capabilities.

## Import mode

Import mode uses a canonical schedule path under `comparison.dataset` and
repeats the same path under `execution.schedule`:

```yaml
comparison:
  # baseline and subject declarations omitted here
  dataset: inputs/schedule.json
  policy: policy/acceptance.json
  task: text_causal
  metric: exact_match
execution:
  mode: import
  records: import/paired-records.json
  schedule: inputs/schedule.json
  baseline:
    identity: import/baseline/model-artifact.identity.json
    receipt: import/baseline/runtime-provider.receipt.json
    observation: import/baseline/runtime-scoring.observation.json
    run_report: import/baseline/report.json
    runtime_manifest: import/baseline/runtime.manifest.json
    runtime_config: import/baseline/run.yaml
  subject:
    identity: import/subject/model-artifact.identity.json
    receipt: import/subject/runtime-provider.receipt.json
    observation: import/subject/runtime-scoring.observation.json
    run_report: import/subject/report.json
    runtime_manifest: import/subject/runtime.manifest.json
    runtime_config: import/subject/run.yaml
output:
  evidence: evidence/imported-001
```

Each side provides a typed artifact identity, provider receipt, scoring
observation, runtime-side report, runtime manifest, and runtime configuration.
InvarLock re-derives paired records from the schedule and observations and
requires canonical equality with `execution.records`. Do not mix sidecars from
different executions; their digests and identities cross-bind.

## Validate paths and recover from errors<span id="paths-validation-and-recovery"></span>

Request references are relative to the request file. Absolute paths, traversal,
URLs in path fields, drive prefixes, backslashes, empty components, and symbolic
link escapes are rejected. Public `model_id` and `locator` values are identities,
not filesystem references.

Before execution, review:

- exact baseline, subject, tree, tokenizer, and runtime identities;
- JSONL digest, mapping, order, selection limit, and expected outputs;
- provider support for the chosen metric;
- policy block, threshold direction, and interval-bound rule;
- offline settings, deterministic seed, context length, output limit, and
  timeout;
- a new durable output path; and
- separation between evidence-signer and verifier keys.

`output.evidence` is no-clobber and publication is atomic. If evaluation fails,
fix the request, input, provider, OCI, or publication boundary and retry with a
new destination. Never repair a distributed bundle in place.

Continue with [Set the schedule and policy](schedule-and-policy.md) for decision design,
[Verify evidence and receipts](evidence-and-verification.md) for the resulting
artifact lifecycle, and [Troubleshoot a comparison](troubleshooting.md) for fail-closed
recovery.

# Public contracts

> **Reference**
>
> **Surface:** JSON formats for requests, providers, runtimes, evidence,
> reports and receipts.
>
> **Stability:** Each public format is closed. Incompatible changes to
> structure or meaning require a new identifier.
>
> **Use this page when:** Writing a request, checking canonical bytes or
> tracing digests and signatures across files.

The workflow uses closed, versioned JSON contracts. Source mirrors live in
[`contracts/`](https://github.com/invarlock/invarlock/tree/main/contracts), and
byte-identical package-owned copies ship in the core wheel. Verification always
loads the package-owned copies: a working directory or environment variable
cannot substitute a different schema.

## Schema-backed contracts

| File | Format | Purpose |
| --- | --- | --- |
| `evaluation_request.schema.json` | `invarlock/evaluation-request-v1` | One closed run-or-import request |
| `evaluation_request_v2.schema.json` | `invarlock/evaluation-request-v2` | Captured-only request with paired source specifications and complete-run pins |
| `evaluation_request_v3.schema.json` | `invarlock/evaluation-request-v3` | Bounded judge import or collection request over frozen runs |
| `workflow_plan.schema.json` | `invarlock/workflow-plan-v1` or `invarlock/workflow-plan-v2` | [Ordered cases, deployments, grading and policy](#workflow-plan-and-review) |
| `workflow_qualification.schema.json` | `invarlock/workflow-qualification-v1` | Recipient requirements for [comparing recorded schedules](#workflow-schedule-qualification) |
| `evaluation_setup_result.schema.json` | `invarlock/evaluation-setup-v1` | CLI example, key generation, or case-set preparation result; no evaluation assurance |
| `evaluation_case_set.schema.json` | `invarlock/evaluation-case-set-v1` | Immutable case membership and inputs shared by captured runs |
| `evaluator_export.schema.json` | `invarlock/evaluator-export-v1` | Native evaluator payload with an explicit evaluator, source version and run ID |
| `evaluation_run.schema.json` | `invarlock/evaluation-run-v1` | Complete attributed answers and optional recorded scores for one side |
| `normalized_captured_request.schema.json` | `invarlock/evaluation-request-v2` | Canonical captured-request projection retained in evidence |
| `comparison_policy.schema.json` | `invarlock/comparison-policy-v1` | Deterministic metric, slice, count, precision, and regression requirements |
| `multi_metric_comparison.schema.json` | `invarlock/multi-metric-comparison-v1` | Recomputed deterministic results across declared metrics and slices |
| `scorer_extension_descriptor.schema.json` | `invarlock/scorer-extension-descriptor-v1` | Installed deterministic scorer identity and declared capabilities |
| `scorer_extension_binding.schema.json` | `invarlock/scorer-extension-binding-v1` | Request binding to an exact scorer descriptor and configuration |
| `scorer_extension_result.schema.json` | `invarlock/scorer-extension-result-v1` | Per-side deterministic scorer replay facts |
| `evidence_pack.schema.json` | `invarlock/evidence-pack-v1` | Canonical bundle manifest and fixed payload paths |
| `evidence_pack_v2.schema.json` | `invarlock/evidence-pack-v2` | Captured-only closed directory inventory and explicit signed/unsigned authentication |
| `evidence_verification_receipt_v3.schema.json` | `invarlock/evidence-verification-receipt-v3` | Captured-only external verifier statement with run/request anchors and per-metric/slice scoring assurance |
| `judge_measurement_plan.schema.json` | `invarlock/judge-measurement-plan-v1` | Frozen judge identity, prompt, rubric, scale, answer bindings, units, and schedule |
| `judge_measurements.schema.json` | `invarlock/judge-measurements-v1` | Retained per-trial attempts, responses, parsed ratings, and completeness |
| `judge_analysis_policy.schema.json` | `invarlock/judge-analysis-policy-v1` | Independent judge metric, interval, precision, and degradation requirements |
| `judge_measurement_evidence.schema.json` | `invarlock/judge-measurement-evidence-v1` | Signed or unsigned judge evidence envelope and artifact digests |
| `judge_measurement_recipient_policy.schema.json` | `invarlock/judge-measurement-recipient-policy-v1` | Recipient signer, subject, metric, result, and exact-artifact pins |
| `judge_verification_result.schema.json` | `invarlock/judge-verification-result-v1` | Unsigned local judge authentication, replay, policy decision, and acceptance result |
| `judge_measurement_verification_receipt.schema.json` | `invarlock/judge-measurement-verification-receipt-v1` | Scoped Ed25519 verifier statement binding the complete local judge result and recipient policy |
| `evidence_set.schema.json` | `invarlock/evidence-set-v1` | Unsigned index of one deterministic captured pack and one bounded judge pack |
| `evidence_set_recipient_policy.schema.json` | `invarlock/evidence-set-recipient-policy-v1` | Independent shared-run and component-policy pins for required conjunction |
| `evidence_set_verification.schema.json` | `invarlock/evidence-set-verification-v1` | Fresh local conjunction result retaining distinct component receipts |
| `evidence_observation.schema.json` | `invarlock/evidence-observation-v1` | Typed observation-only envelope and comparison bindings |
| `trust_inputs.schema.json` | `invarlock/trust-inputs-v1` | Independent policy, anchors, verifier identity/key path, and scorer authorization |
| `trust_inputs_v2.schema.json` | `invarlock/trust-inputs-v2` | Captured independent policy, complete-run/request/signer anchors and verifier identity/key path |
| `acceptance_predicate.schema.json` | `invarlock/acceptance-predicate-v2` | Portable projection of one technical decision in an in-toto Statement |
| `recipient_acceptance_policy.schema.json` | `invarlock/recipient-acceptance-policy-v2` | Current recipient trust, freshness, version, signer, and verdict rules |
| `evaluator_qualification_profile.schema.json` | `invarlock/evaluator-qualification-profile-v1` | Evaluator identity, execution provenance, and authority classification |
| `evaluator_qualification_schedule.schema.json` | `invarlock/evaluator-qualification-schedule-v1` | Independent ordered record and reference identities |
| `evaluator_qualification_export.schema.json` | `invarlock/evaluator-qualification-export-v1` | Normalized per-record facts or an observation-only summary |
| `evaluator_qualification_result.schema.json` | `invarlock/evaluator-qualification-result-v1` | Digest-bound qualification outcome and import authority |

The acceptance predicate and recipient policy are described in
[Acceptance attestations](acceptance-attestations.md). The detailed InvarLock
receipt remains the authoritative replayable result.
Native pack v1 requires comparison report v3 and supports receipt v1 or v2.
Captured pack v2 and receipt v3 form the deterministic captured evidence
family. Captured `metric: judge` uses the separate judge envelope and receipt.
A captured receipt's
`verification_scope: captured_comparison` does not qualify native execution,
acceptance attestations, ModelKit acceptance, or deployment approval. See
[Captured records](evaluation-records.md) for run, case-set, policy and request
normalization contracts; these schema identifiers are not product-release pins.

[Combined evidence sets](evidence-sets.md) compose existing deterministic and judge
components over the same original runs. Their combined decision does not add a
joint confidence guarantee or change either component's acceptance scope.

Evaluator qualification has two stable wire classifications:

| Qualification result | Meaning |
| --- | --- |
| `outcome: qualified_for_import`, `authority: verdict_authority` | Complete ordered facts passed deterministic recomputation and are independently replayable |
| `outcome: observation_only`, `authority: observation_only` | Authenticated context was retained but cannot contribute imported verdict facts |

These fields do not express adapter maintenance or signed-journey maturity.
Those independent axes belong to the examples-layer qualification catalog, so
an export cannot promote itself by claiming support or demonstration status.

## Artifact identity and evaluation context<span id="identity-and-evaluation-context-boundaries"></span>

A model name is a display label. It does not select the evaluated artifact,
package, runtime, scorer or complete execution context. Independent verification
requires recipient-selected expectations and checks the relationships between
the authenticated objects, in addition to validating their schemas.

| Requirement | Existing binding and recipient check | Authority and limit |
| --- | --- | --- |
| Exact artifact | Typed HF snapshot, GGUF or TensorRT-LLM identity; independent artifact-identity digest and actual content checks where supplied | Content identity is separate from a model name or declared ancestry |
| Tokenizer and template | Artifact tokenizer-metadata digest; supported providers measure relevant files, including HF chat-template metadata | Additional processor or execution settings must be checked through the applicable provider/request binding |
| Evaluated task and schedule | Normalized request, canonical schedule, and both authenticated provider capability declarations must agree | A valid signature cannot make conflicting task declarations consistent |
| Generation, runtime and security settings | Provider-specific request/receipt checks and independent runtime digests; a full normalized-request digest can additionally pin the exact declared context | Authenticated settings and local enforcement tests do not establish independent hardware attestation |
| Scorer and evaluation data | Scorer identifier/version/descriptor/configuration bindings, policy bytes, and independently selected schedule identity | A qualified scoring domain does not imply support for every behavior of the external evaluator |
| Complete transaction request | Supply `request_digest` in the trust profile or `--expected-request-digest` on the CLI. Required for `llama_cpp` or `vllm_offline` on either side | Receipt v2 records this expectation. Receipt v1 does not acquire it retroactively |
| Package-to-model mapping | The [ModelKit example](../user-guide/modelkit-handoff.md) verifies recipient-selected package blobs, both model directories and their relation to replayed evidence | This is an example-owned point-of-use check; the generic acceptance envelope alone does not verify a ModelKit |
| Transformation or contextual observations | Canonical payload digest in the normalized request, comparison-bound observation envelope, and signed manifest inventory | Authenticates the payload and its association; arbitrary payload claims are not independently validated |
| Current recipient acceptance | Trusted envelope and receipt signers, exact transported identity consistency, independent subject digest or actual-content binding, contract versions, freshness and current policy | Current acceptance is separate from the original technical result |

The independently selected complete-request digest can require exact declared
settings and observation contents without introducing another model hash. It
does not independently confirm a hosted service's reported revision or an
observation's scientific conclusion. Do not obtain an expected digest
from incoming evidence and describe the resulting equality as independent trust.

Observation payloads may use a versioned profile for method, configuration,
probe-set identity, assumptions, result and uncertainty. A consumer must implement
that profile's semantic checks before claiming to understand or validate it.
The current recipient policy does not implement a generic required lineage or
context-profile result. Its optional receipt trust-profile digest identifies the
selected verifier configuration; it does not create missing validation logic.
Unknown policy fields reject, while opaque observation payloads retain only
observation authority.

Declared transformation history, empirical similarity and exact artifact
identity remain separate. No supported behavioral fingerprint proves ancestry
merely because its payload is signed. A future profile must avoid including the
complete normalized-request digest inside a payload already hashed by that
request; bind component identities first and let the envelope add comparison
bindings after normalization.

The [evaluation-record contracts](evaluation-records.md) bind complete captured
runs and policy bytes, including source versions and per-record context. Their
independent run digests include outputs, so they are not pre-execution context
identities. Replaying signed captured evidence verifies the comparison;
it does not prove that an untrusted capture worker executed the declared model.
The [captured rehearsal](../user-guide/captured-results.md) independently pins
the protocol and capture before reconstructing those runs.

## Provider contracts

The provider ABI uses these schema-backed documents:

| File | Format | Purpose |
| --- | --- | --- |
| `model_artifact_identity.schema.json` | `invarlock/model-artifact-identity-v1` | Portable HF, GGUF, or TensorRT-LLM artifact identity |
| `runtime_provider_receipt.schema.json` | `invarlock/runtime-provider-receipt-v1` | Provider, backend, artifact, settings, device, image, and observation binding |
| `runtime_scoring_observation.schema.json` | `invarlock/runtime-scoring-observation-v1` | Ordered backend-measured record facts |
| `runtime_behavioral_schedule.schema.json` | `invarlock/runtime-behavioral-schedule-v1` | Dataset identity and ordered input records |
| `runtime_manifest.schema.json` | `runtime-manifest-v1` | Strict execution envelope and sibling sidecar digests |
| `runtime_provider_capabilities.json` | `runtime-provider-capabilities-v1` | Provider ABI, artifacts, tasks, metrics, execution modes, and requirements |

Python callers can load these exact packaged objects with functions from
`invarlock.public_contracts`. Those loaders return schema dictionaries; they do
not validate semantic cross-bindings by themselves.

```python
from invarlock.public_contracts import (
    load_evaluation_request_schema,
    load_evidence_observation_schema,
    load_evidence_pack_schema,
    load_trust_inputs_schema,
    load_acceptance_predicate_schema,
    load_recipient_acceptance_policy_schema,
    load_model_artifact_identity_schema,
    load_runtime_behavioral_schedule_schema,
    load_runtime_manifest_schema,
    load_runtime_provider_capabilities_schema,
    load_runtime_provider_receipt_schema,
    load_runtime_scoring_observation_schema,
)
```

Each loader returns a new dictionary decoded from the package-owned contract.
`ContractLoadError` identifies a missing, malformed, or non-object packaged
contract. Format constants such as `EVALUATION_REQUEST_FORMAT_VERSION`,
`EVIDENCE_PACK_FORMAT_VERSION`, `TRUST_INPUTS_FORMAT_VERSION`, and
`RUNTIME_PROVIDER_ABI_VERSION` are exported from the same module for exact
comparisons.

The schemas use [JSON Schema Draft
2020-12](https://json-schema.org/draft/2020-12). Every contract object is
closed: fields not named by its schema or exact code-enforced shape are
rejected rather than ignored.

## Independent trust-input profile

For native deterministic evidence, the verifier can supply a
`invarlock/trust-inputs-v1` profile of at most 256 KiB. It contains the
policy path, baseline and subject artifact
digests, schedule digest, both runtime digests, evidence-signer fingerprint,
verifier identity, verifier signing-key path, and installed-scorer
authorization. Include `anchors.request_digest` if either side uses
`llama_cpp` or `vllm_offline`. It is optional for other native providers.
Captured deterministic evidence uses `invarlock/trust-inputs-v2` and always
requires the request digest and both run digests.

Policy and key paths are safe relative paths resolved from the profile's
directory. Absolute paths, traversal, symlinks, duplicate JSON members,
unknown fields, and missing files are rejected. Formatting does not affect the
profile digest: the loader hashes canonical JSON and the verifier records that
digest in its signed receipt. The profile never contains private-key bytes.

## Evaluation request fields

A native v1 request requires four fields. Only `observations` is optional.

| Field | Type | Required value or role |
| --- | --- | --- |
| `format_version` | String | `invarlock/evaluation-request-v1` |
| `comparison` | Object | Baseline, subject, dataset, task, policy, and exactly one metric or scorer-extension binding |
| `execution` | Object | Exactly one `run` or `import` transaction |
| `observations` | Array | Zero to 64 authenticated context attachments |
| `output` | Object | Exactly `evidence`, a safe relative destination |

Each comparison side has the same closed shape:

| Path | Type | Requirement | Meaning |
| --- | --- | --- | --- |
| `artifact.model_id` | String | Yes | Display name for the artifact; URL syntax is rejected |
| `artifact.locator` | String | Yes | Portable source locator bound into request intent |
| `artifact.path` | Safe relative path | Required in run mode | Artifact path below the request root |
| `runtime.provider` | Provider name | Yes | Selected runtime-provider ABI implementation |
| `runtime.settings` | Object of JSON scalars | Yes | Provider-owned settings validated against capabilities |

For `metric: judge`, `comparison.judge` additionally requires a private
`workspace` and `signer_identity`, and `comparison.policy` names the closed
`invarlock/native-judge-policy-v1` recipe. Its code-enforced plan and analysis
bindings are described in [judge measurements](judge-measurements.md#native-scorer).

`comparison.policy` is always a safe relative path. `comparison.dataset` is
mode-specific:

- run mode requires a closed local-dataset object with `path`, bare lowercase
  `sha256`, `format: jsonl`, `name`, `split`, `input_field`, and
  `expected_output_field`, plus optional `id_field`, an all-or-none content
  role and field mapping, and `limit`;
- import mode requires a safe relative path to canonical
  `invarlock/runtime-behavioral-schedule-v1` bytes.

The canonical `comparison.task` binds the request, schedule, provider
capabilities, evaluation batches, and provider receipts. Built-in identifiers
are `text_causal`, `masked_language`, `text_seq2seq`, and
`vision_text_generation`; a provider must explicitly declare execution
support. The request selects exactly one built-in `metric` or one complete
`scorer_extension` binding. Built-in scorers are `exact_match`,
`normalized_nll_per_utf8_byte` and `judge`. Providers declare the required
collection metric: judge and deterministic scorer extensions use `exact_match`
to retain complete text outputs; normalized NLL requires its own likelihood
facts. A scorer extension uses that authenticated collection so that expected and
observed text are authenticated for verifier replay. The built-in
`hf_transformers` provider declares exact-match and normalized-NLL collection. The
built-in `llama_cpp`, `tensorrt_llm`, `hf_vision_text` and `vllm_offline`
providers declare only `exact_match` for their tasks.

### Deterministic scorer extension

`comparison.scorer_extension` is a closed
`invarlock/scorer-extension-binding-v1` object. It binds scorer ABI `1`, a
dotted scorer ID, semantic version, descriptor digest, configuration object,
and canonical configuration digest. The descriptor fixes supported tasks and
input/output kinds, the configuration-schema digest, and these v1 semantics:

- replay reads exactly authenticated `expected_output`, `output_text`, and
  `output_sha256` facts for every ordered record;
- each result is a finite higher-is-better value in `[0, 1]`;
- the core computes the arithmetic mean, subject-minus-baseline percentage-
  point delta, and fixed 2,048-replicate paired interval; and
- network access, external models and externally assigned ratings are forbidden
  in a deterministic extension scorer.

The independently supplied policy must contain
`resolved_policy.metrics.scorer_extension` with the same `scorer_id`,
`scorer_version`, `descriptor_sha256`, and `configuration_sha256`, plus
`delta_min_pp`. Evaluation and verification require an explicitly authorized
`ScorerExtensionRegistry`; the request and evidence cannot authorize scorer
code. The verifier runs the scorer twice, requires identical canonical
results, then independently reconstructs the core-owned aggregate, paired
interval, threshold comparison, and verdict.

Core ships `invarlock.normalized_match`, `invarlock.numeric_tolerance`,
`invarlock.json_fields`, `invarlock.json_exact` and `invarlock.token_f1` through
this boundary. The CLI enables them without `--allow-installed-scorers`; SDK
callers supply `ScorerExtensionRegistry(allow_installed=False)`. Their exact
version, descriptor and configuration bindings remain mandatory. Additional
implementations, such as a VQA normalization scorer, require separate
installation or caller injection and explicit authorization. SQL or code
execution, model-based semantic similarity, network services, externally
supplied ratings, and LLM judges require different trust contracts. The bounded
frozen-answer judge formats provide one such contract for their declared text
profile; other judge outputs can be attached as authenticated observations
without acceptance authority.

### External evaluator inputs<span id="evaluator-input-boundary"></span>

Native provider import mode is an extension boundary for measurements produced
by an external evaluator. Under that contract, output is admissible for an acceptance
decision only when InvarLock can authenticate the ordered per-record inputs
and outputs, bind them to the exact schedule, artifacts, runtime, and source,
and deterministically recompute the decision-contract metric or authorized
scorer.

Captured evaluator integrations use the separate
[evaluation-record contracts](evaluation-records.md). They bind supplied runs
and scorer-specific facts without requiring native provider sidecars or asserting
native execution. Captured judge requests use the bounded judge evidence and
recipient-policy contracts.

An adapter alone does not establish evaluator neutrality. The generic
qualification boundary binds the profile, independent schedule, normalized
export, retained upstream output, runner bundle, and dependency declaration.
For a deterministic exact-match profile, every ordered input and output must be
present and InvarLock independently recomputes every score. Aggregate-only
results, missing or reordered record facts, and external-judge outputs outside
the bounded judge-measurement profile remain observation-only and expose no
runtime-import records.

The maintained [evaluator qualification
matrix](evaluator-qualification.md) executes representative upstream tools
through example-owned runners. Every deterministic profile also scores and
replays the complete 102-record output of a pinned real model evaluation
through the runtime-import boundary. The matrix separately records profiles
that demonstrate the deeper model-running, signed transaction journey. These
levels record evidence maturity rather than a permanent support hierarchy and
can advance without changing the generic boundary. Evaluator names and native
parsers remain outside the engine; a private evaluator crosses the same JSON,
CLI, or Python SDK boundary.

### Run request

```yaml
format_version: invarlock/evaluation-request-v1
comparison:
  baseline:
    artifact:
      model_id: acme/baseline
      locator: registry://acme/baseline@immutable-revision
      path: models/baseline
    runtime:
      provider: hf_transformers
      settings:
        immutable_revision: "0123456789abcdef0123456789abcdef01234567"
        checkpoint_tree_sha256: "1111111111111111111111111111111111111111111111111111111111111111"
        tokenizer_metadata_sha256: "3333333333333333333333333333333333333333333333333333333333333333"
        batch_size: 1
        context_length: 2048
        max_output_tokens: 64
        offline: true
        seed: 7
        timeout_seconds: 120
  subject:
    artifact:
      model_id: acme/subject
      locator: registry://acme/subject@immutable-revision
      path: models/subject
    runtime:
      provider: hf_transformers
      settings:
        immutable_revision: fedcba9876543210fedcba9876543210fedcba98
        checkpoint_tree_sha256: "2222222222222222222222222222222222222222222222222222222222222222"
        tokenizer_metadata_sha256: "3333333333333333333333333333333333333333333333333333333333333333"
        batch_size: 1
        context_length: 2048
        max_output_tokens: 64
        offline: true
        seed: 7
        timeout_seconds: 120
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
  evidence: artifacts/evidence
```

The digest values are illustrative. A real request must bind the actual source,
artifact, and tokenizer bytes. Provider identity digests in `runtime.settings`
and `comparison.dataset.sha256` use bare lowercase 64-character values; general
bundle and runtime identities use the `sha256:` prefix where their contracts
require it.

For run mode, the transaction verifies the JSONL digest, preserves source
order, maps the declared top-level text fields, selects the exact prefix named
by `limit`, derives stable IDs or deterministic position IDs, and builds the
canonical schedule. A digest mismatch anywhere in the file or a limit larger
than the source stops preparation. Only selected lines are parsed. Each must
be a JSON object with the mapped fields and a unique record ID after mapping.

### Import request

Import mode replaces provider execution with authenticated sidecars. In
addition to `mode`, it requires `records`, `schedule`, and these six references
for both `baseline` and `subject`:

| Import-side field | Expected document |
| --- | --- |
| `identity` | `invarlock/model-artifact-identity-v1` |
| `receipt` | `invarlock/runtime-provider-receipt-v1` |
| `observation` | `invarlock/runtime-scoring-observation-v1` |
| `run_report` | `invarlock/runtime-side-report-v1` |
| `runtime_manifest` | `runtime-manifest-v1` |
| `runtime_config` | Canonical provider run configuration |

```yaml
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
```

This fragment is inserted under the same request root as the `comparison` and
`output` objects. In import mode, `comparison.dataset` and
`execution.schedule` both name the canonical schedule. Evaluation re-derives
artifact identities and paired records; supplying a valid-looking aggregate is
not sufficient.

## Parser and path limits

These are native v1 request limits. Captured comparisons use the separate
[capacity limits](evaluation-capacity.md); judge recipes and measurements use
[judge operational bounds](judge-measurements.md#operational-bounds-and-measured-reference-workload).

| Boundary | Limit or rule |
| --- | --- |
| Request YAML | At most 1 MiB, 64 nested levels, and 10,000 syntax nodes |
| Policy input | At most 4 MiB |
| Observation payload | At most 1 MiB of canonical JSON per attachment, up to 64 attachments |
| Other request input | At most 64 MiB per file |
| Local JSONL source or schedule bytes | At most 16 MiB and 1 to 10,000 selected records |
| References | Relative, root-confined, forward-slash paths; no links, traversal, URLs, drive prefixes, or empty components |

The YAML loader accepts only a JSON-compatible mapping. It rejects aliases,
anchors, tags, directives, merge keys, duplicate keys, include-like keys,
unsafe scalar types, and non-canonical scalar spellings. File reads repeat
component-by-component no-follow checks at use time, so a path that passed the
first parse cannot be replaced with a symbolic link unnoticed.

The built-in deterministic native metrics are `exact_match` and
`normalized_nll_per_utf8_byte`; native `judge` uses the separately described
[judge analysis policy](judge-measurements.md). Exact-match reports include paired outcome
counts, an exact two-sided McNemar probability and a continuity-corrected
paired Newcombe 95% interval whose lower bound controls policy.
Normalized-NLL reports include the
fixed 2,048-replicate `paired_percentile_bootstrap_sha256_v1` interval over the
authenticated schedule and apply the policy ceiling to its upper bound. A
scorer-extension comparison uses the same fixed paired-resampling method over
unit-interval record values and applies `delta_min_pp` to the lower bound.
[Decision rules and calculations](../assurance/decision-semantics.md) defines the exact
arithmetic.

Every metric policy contains its threshold and may also contain the coupled
`minimum_record_count` and maximum-width fields. Exact match and scorer
extensions use `maximum_interval_width_pp`; normalized NLL uses
`maximum_interval_width_ratio`. Exact match may independently add
`minimum_side_accuracy`, a finite value from `0` through `1` that both side
means must meet. The report passes only when the metric-bound check and
every configured sample-qualification and side-accuracy check pass.

## Provider document field map

The schemas remain authoritative for types, patterns, nullability, and nested
conditional rules. This map makes every top-level contract field discoverable:

| Contract | Required top-level fields |
| --- | --- |
| Runtime capabilities | `format_version`, `provider_abi`, `provider_name`, `artifact_formats`, `tasks`, `metrics`, `execution_modes`, `required_extra`, `required_image` |
| Artifact identity | `format_version`, `artifact_format`, plus the format-specific identity fields listed in the runtime-provider reference |
| Scoring observation | `format_version`, `provider_name`, `artifact_identity_sha256`, `schedule_sha256`, `records`, `aggregate_source_sha256` |
| Provider receipt | `format_version`, `plugin`, `backend`, `capabilities`, `artifact_identity`, `execution_settings`, `device`, `outer_image_digest`, `scoring_observation_sha256` |
| Runtime manifest | `manifest_version`, `generated_at_utc`, `verifier_contract_version`, `report`, `config`, `execution_mode`, `outer_container`, `runtime_provider` |
| Behavioral schedule | `format_version`, `task`, `dataset_identity`, `records` |

Nested provider-receipt groups are closed:

| Group | Fields |
| --- | --- |
| `plugin` | provider name, distribution, distribution version, provider ABI |
| `backend` | `name`, `version`, `source_sha256`, `binary_sha256`, `build_sha256`. Include all three digest fields with at least one non-null digest |
| `execution_settings` | seed, context length, batch size, output limit, timeout, network permission |
| `device` | `device_kind`, `device_name`, `compute_capability`, `driver_version`, `cuda_runtime_version`. The last three fields must be present but may be null |
| `capabilities` | the complete capability object above |
| `artifact_identity` | one exact HF, GGUF, or TensorRT-LLM identity variant |

Each scoring record requires `record_id`, `input_sha256`, and `status`. An `ok`
record contains output text plus its digest, log-likelihood facts, or both. An
`error` record contains only a canonical `error_code` and no measured facts.
Log-likelihood facts are finite `logprob_sum`, positive `token_count`, and
positive `utf8_byte_count`. Byte-normalized NLL verifies the byte count against
the scheduled target. Matching authenticated tokenizer metadata and equal
positive paired token counts allow a verifier-derived perplexity interpretation
without adding a metric or policy surface.

The runtime manifest fixes `execution_mode` to `container`. Its outer-container
object binds the image reference/digest and observed execution switches; its
runtime-provider object binds the provider name, ABI, and sibling identity,
observation, and receipt files. `report` and `config` bind their sibling files
by digest. Unknown fields at any of these levels are rejected.

## Closed formats without standalone schemas

Several exact shapes are enforced by code and verifier replay rather than a
separate JSON Schema file:

| Format | Role |
| --- | --- |
| `invarlock/evidence-input-identity-v1` | One input role, material digest, and optional locator/media type |
| `invarlock/paired-records-v1` | Verifier-derived baseline/subject scores in schedule order |
| `invarlock/runtime-side-report-v1` | Minimal link from one side to its provider observation |
| `invarlock/comparison-report-v3` | Current canonical means, point comparison, metric-specific paired interval, optional sample and exact-match side-accuracy qualification, threshold, and verdict |
| `invarlock/evidence-pack-signature-v1` | Ed25519 signature over canonical `manifest.json` bytes |
| `invarlock/evidence-pack-verify-v1` | Machine-readable independent verification result |
| `invarlock/evidence-verification-receipt-v1` | Signed statement binding the pack, artifact/schedule/policy/runtime/signer anchors, verifier, optional trust-profile digest, and verdict |
| `invarlock/evidence-verification-receipt-v2` | The v1 statement plus an independently supplied normalized-request digest. Required for `llama_cpp` or `vllm_offline` on either side |
| `invarlock/evidence-verification-receipt-signature-v1` | Ed25519 envelope for the receipt statement |

These are documented for inspection and interchange, not as permission to
construct partial objects. Use `evaluate` to produce bundles, `verify` to
produce receipts, and the stable Python
`verify_signed_verification_receipt` facade to validate a received receipt.

## Canonical JSON and digests

Canonical JSON uses UTF-8, sorted object keys, compact separators, and finite
numbers. Newline behavior is contract-specific: most bundle JSON documents and
signed receipt statements use one trailing line feed, while canonical schedule,
artifact-identity, scoring-observation, and embedded substructure hash inputs
use the same representation without a final line feed. Writers and readers
must use the contract serializer rather than normalize whitespace themselves.

The base JSON syntax follows [RFC 8259](https://www.rfc-editor.org/info/rfc8259/).
InvarLock deliberately narrows it with unique keys, finite numbers, closed
schemas, exact encodings, and semantic cross-replay.

Bundle-level digests use lowercase `sha256:<64 hex>`. Some provider ABI fields
and the checksum-file digest use a bare lowercase 64-character SHA-256 value;
their schemas identify that distinction. Signatures use Ed25519. A key
fingerprint is `sha256:` followed by the SHA-256 of the raw Ed25519 public key.
Ed25519 is specified by [RFC 8032](https://www.rfc-editor.org/info/rfc8032/).

## Digest and signature dependency chain

```text
input/runtime bytes -> typed identity or material digest
artifact identity + schedule + provider observation -> side report
side report + configuration + identity + observation + receipt -> runtime manifest
schedule + both observations -> paired records -> comparison report
all payload bytes -> checksums.sha256
payload references + checksum-file digest -> manifest.json
canonical manifest bytes -> Ed25519 evidence signature
manifest digest + independent anchors + verdict -> verifier-signed receipt
```

A later layer authenticates references to earlier layers; it does not replace
their semantic checks. In particular, a valid evidence signature proves that
one key signed the manifest, not that artifact identities, scores, policy, or
runtime declarations are true. Independent verification supplies and checks
those acceptance anchors.

## Semantic validation

Schema validity is only the first layer. The verifier also recomputes:

- fixed path and closed-inventory rules;
- canonical bytes and file digests;
- artifact, schedule, runtime, observation, and request cross-bindings;
- record order, input digests, and observation-record digests;
- exact-match or normalized-NLL scores, or explicitly authorized scorer-
  extension results replayed twice from authenticated text facts;
- paired exact-match counts, exact McNemar probability, and the report-version-specific Newcombe interval,
  or deterministic paired replicates and interval endpoints for normalized NLL
  and scorer-extension deltas;
- derived perplexity facts when tokenizer and paired token counts are
  comparable;
- comparison means, threshold arithmetic, optional count/interval-width and
  exact-match side-accuracy qualification, and policy verdict; and
- evidence signer and verifier signature bindings.

A custom reader that performs schema validation alone is not equivalent to
`invarlock verify`.

## Format versioning rules<span id="version-and-change-discipline"></span>

A format identifier names one exact shape and interpretation. Additive fields
are not silently accepted by closed objects. A breaking artifact change requires
a new format identifier and explicit reader behavior. Runtime providers must
also match ABI `1` exactly.

Native evaluation, verification and reporting require
`invarlock/comparison-report-v3`. See [supported formats](compatibility.md)
for how to regenerate a comparison from recorded observations.

For native pack v1, an independent request digest selects receipt v2. Without
that digest, receipt v1 remains valid where the runtime permits it. The
digest is mandatory when either side uses `llama_cpp` or `vllm_offline`. It binds
the llama.cpp binary, source, version, execution settings and GGUF identity
or the [offline vLLM profile](runtime-providers.md#offline-vllm-text).

Captured pack v2 uses receipt v3 with complete run and request anchors.
[Judge evidence](judge-measurements.md) has its own receipt format.

All maintained providers are released inside the same `invarlock` package. The
provider ABI remains the runtime compatibility gate. Optional host features use
user-facing extras; model execution dependencies belong to the maintained runtime
images or source-checkout dependency groups. See [Release verification](release-verification.md).

## Client review context<span id="authored-client-review-context"></span>

The builder requires `invarlock/client-review-context-v2` with an explicit
owner decision state, intended use, exclusions and conditions.
The [client handoff guide](../user-guide/client-handoff.md)
lists required fields, limits and exception rules. Owner statements cannot
change a recorded policy result.

The `invarlock/client-review-package-v1` inventory and CLI result record
`recipient_verification`. Attaching a receipt alone leaves it at
`not_performed`. With independent receipt expectations, the builder can record
`authenticated_acceptance` or `authenticated_rejection` for the historical
snapshot. The recipient still decides whether to accept the evidence now.

## Related documentation

- [Evidence artifacts](artifacts.md) maps contract roles to fixed bundle paths.
- [Runtime providers](runtime-providers.md) defines the typed ABI that produces
  provider contract objects.
- [Reports and receipts](reports.md) explains the decision and independent
  verification objects.
- [Release verification](release-verification.md) separates package versioning
  from evidence-format and provider-ABI compatibility.

## Workflow plan and review

The packaged `workflow_plan.schema.json` accepts `invarlock/workflow-plan-v1`
and `invarlock/workflow-plan-v2`. The ordered workflow, scenario and variant
IDs define the slots. The plan pins both deployment configurations,
grading, grouping, limits and policy. The independently supplied
`invarlock/workflow-trust-v1` object has exactly `format`, `plan`,
`inventory` and `signer`. The inventory
digest covers the ordered list of slot IDs, grouping units and case digests.
Use JSON integer literals for counts and limits. For new simulated function
checks pin `checks_artifact` to the digest of the canonical `checks.json`
object. An isolated `runner` uses an immutable repository digest or a complete
local Docker image ID. The same rule applies to a workflow worker's
`settings.image`. Signed replay requires neither fixture nor image.

The generated example uses v2. Its plan digest selects the interpretation
before the first admission and again during replay. A masked reviewer or
adjudicator cannot use the collector's signing key. Distinct keys alone
cannot prove independent people. In an active tool session, an object with
a top-level `call` field is a tool turn. V2 rejects a structured target or
exact terminal state answer that requires that object. A nested `call`
field or a case without enabled tools remains valid.

For a model rating, v2 requires a JSON object with a single `rating`
member. A numeric token must be in [0, 1], at most 128 characters, with
an absolute written exponent at most 384. The reader checks shape and
duplicate keys before converting the original number to a fraction.
Quoted numbers, out-of-range values, malformed responses and abstentions
leave that trial ungraded. Scalar ballots retain the numeric values signed
by the reviewer. V1 replays its original decoded-number method.

For a masked panel, the optional `rating.method` of `all-required-v1`
selects a separate mark per criterion. This requires a v2 plan,
`checkpoint_encoding: replies-v1`, higher scores preferred, mean
aggregation and explicit reviewer keys. Set `criteria` on every variant
of that workflow and only there. The ordered list holds 1–16 objects.
Each has a unique `id` matching `[a-z][a-z0-9_]{1,39}`, a
`requirement` of up to 2,048 characters and `evidence` of up to
4,096 characters. Both text fields must contain more than whitespace.
The inventory binds the list and its order.

Without a `machine_panel`, a reviewer assigned any such item receives
`invarlock/masked-tasks-v2`
and signs an `invarlock/workflow-ballot-v2`. The ballot binds the entire
task digest. For these items the signed decision is an array of `pass`,
`fail` or `abstain` marks in the authenticated criterion order. The
[ballot API](api-guide.md#workflow-review-api) takes an ID map and checks
complete membership before encoding the array. Other items in the same
assignment retain scalar or null decisions. Assignments with only scalar
items retain the v1 task and ballot formats.

Any failure gives that reviewer a zero. If there is no failure, an
abstention leaves the mark unresolved. All passes give one. The existing
whole-answer adjudication rule applies after this conversion. The signed
profile retains `criterion_review` by ID on each rated side, with ordered
`primary` marks, `disagreement` on those marks and the `adjudicator`
mark when available. Two reviewers can agree on zero for different
reasons. An absent answer has no primary marks. Required mechanical
checks, critical cases and coverage rules still apply.

The optional `machine_panel` selects a separate automatic review protocol.
It requires a v2 plan with `checkpoint_encoding: replies-v1`, a null
`judge` and explicit reviewer assignments on every rated workflow.
Its format is `invarlock/machine-panel-v1`. Each of its 1–3,300 `members`
has a `signer` fingerprint, a `model` identifier and SHA-256 digests for
`revision`, `runtime`, `settings` and `template`. Include each scheduled
primary and adjudicator key exactly once. Keep these keys separate from
the collector, external assessors and independent receipt signer.

`invarlock/masked-machine-tasks-v1` binds the reviewer, the exact
`machine` member and the masked items. A signed
`invarlock/machine-ballot-v1` binds the assignment and member digests
and exactly one trial per token. Every trial has `status`, `response`
and `decision`. The response is the digest of the retained reply except
on infrastructure failure. See the [status table](api-guide.md#workflow-review-api).
Machine adjudication can resolve a disagreement only if every primary
returned a grade. A missing primary or a required manual check stays
unresolved. The verifier checks the signed statements against the plan
and the original assignments. It cannot establish who produced the
answers, reproduce an external rating from a digest or prove calibration.

For a `numeric` rule, omitting `arithmetic` preserves comparison on decoded
JSON numbers. The optional `decimal-v1` branch instead requires `values`
and `tolerance` as decimal strings. This binds the original digits into
the approved plan and inventory. See the [number limits and rounding
example](../user-guide/workflow-review.md#check-decimal-boundaries).
In addition to schema validation, run plan validation for exponent,
magnitude and tolerance constraints.

An explained report includes an unsigned `invarlock/workflow-explanation-v1`
object. Its `review` identifies the verified review. Each slot in
`variants` has separate `baseline` and `subject` findings, plus trial
states when rated. Each workflow in `paired_usage` names the preferred
endpoint, matched and missing counts, included IDs and side-specific
usage. Empty selections retain null usage. If display precision cannot
identify the endpoint subset, `ambiguous_endpoint` leaves membership and
usage null. These fields are excluded from the signed profile and receipt.
For workflows with masked reviewers, the optional `reviewer_coverage`
map counts answered variants and missing answers separately on each side.
Primary ballots exclude missing answers. Numeric conflicts count variants
with unequal numeric primary ballots, even when another primary abstains.
Consulted and unused adjudicator ballots have separate totals and numeric
counts. `adjudicator_only_numeric` counts consulted numeric ballots when
all primaries abstained. These are unsigned counts and add no identities.
With `all-required-v1`, `zero_after_mechanical_pass` counts exact final
zeros after a mechanical pass. The separate `zero_after_assessor_pass`
counts exact final zeros after an external assessor reported `passed`.
Both require `mechanical: 1` and exclude manual referrals. If an older
explanation only has `zero_after_mechanical_pass`, it combines both counts.
Run `report --explain` on the original evidence to separate them.
`criterion_disagreements` counts variants with any difference between
primary marks, including abstentions. Of those, the subset in
`unanimous_zero_different_failures` has all primary ballots scoring
zero with different sets of failed criteria.

For v2 ratings, `rounded_unit_delta_sign` can identify a mean change
that rounded to zero. It maps workflow IDs to `positive` or `negative`
for subject minus baseline, only when every unit is graded and exact
transitions show a change in just one direction. An omitted entry
does not establish equality. The underlying signed counts and decision
remain unchanged.

Multiple issues may apply to a single answer. For example, an invalid
tool call can precede a checker interruption. The signed profile keeps
its primary status and the explanation can show both observations.

Where either side records an infrastructure failure, the optional
`infrastructure_coverage` map gives both sides for that workflow.
`primary_variants` preserves the signed count. `affected_variants` counts
the union of deployment, checker and rating failures. `multiple_stages`
counts variants affected at more than one stage. `additional_variants`
counts affected variants outside the primary count. A checker failure
sets `checker_infrastructure` on that side of the variant, even when
there is no final answer. `checker_not_primary` counts these failures
when the primary status records another cause. Several failed checks
can belong to one checker job, and several failed rating trials can
affect one variant. No count changes the verified policy result.

With tools enabled, the advisory issue `terminal_call_trailing_text`
identifies a mechanically unsuccessful final answer that starts with
a strict JSON object containing a top-level `call` field followed by
non-whitespace text. The entire reply remains a final answer. This
observation does not validate a tool name or its arguments, dispatch
a call, increment the denial count or change a grade. Earlier calls
retain their own outcomes.

For a state rule, each explained side includes an advisory `actions` summary.
`observed_goal_match` compares the last recorded state with the goal and
`missing_required_writes` counts distinct required keys without a recorded
write. `answer_match` is null when the session ended without an answer.
`processed_calls` counts recorded tool effects, including `denied_calls`.
A call blocked by the session limit before dispatch has no effect record.
`state_changing_calls` counts calls whose before and after commitments differ.
These counts describe the retained trace. A temporary change alone does
not establish a violation. A matching observed state cannot complete an
interrupted grade.

For a function defect, `defect` separates the submitted claim from the
declared fixture and the observed mismatches. An example can be absent,
untested, unobserved, matching or different from the expected result.
No observed inputs leaves the mismatch count null.

For repairs, `function_repair` or `project_repair` records the submission
kind and the retained checks before and after the proposed edit. The
`transitions` counts describe only matched, observed tests in the same
suite. Reused rows for unchanged functions produce zero new pairs. An
incomplete function run may still have some paired observations.
When the project retained only a whole-suite digest, `paired_checks`
and `transitions` are null. Matching the digest establishes whole-suite
agreement for that observation without revealing per-test changes.
The behavior checker does not evaluate the truth of a stated reason.

Only FP8 profiles can pin `settings.fp8_scale_dtype`. The default is
`fp32`. A `bf16` declaration requires dynamic E4M3 block quantization
with BF16 inverse scales. The model digest binds the declaration and
the worker records the tensor type inventory digest.

Omitting `settings.scheduler` keeps the batch layout. Selecting `continuous-v1`
binds one slot per signed shard, a scheduler and cache scope in the receipt
and a `request_id` in each reply. It hashes the role and slot scope, turn
number, message history digest and rendered token digest. Replay recomputes
the identifier from the retained history and reported digest. The worker
remains responsible for tokenization and device observations. Changing the
scheduler changes the plan identity and requires a fresh journal.

The optional top-level `continuation_priority` accepts only `reserve-v1`.
At least one of `baseline` and `subject` must use `continuous-v1`. The
selection covers all continuous stages. A waiting continuation keeps its
place ahead of returning peers. When tokens or frame space delay it, the
host reserves its input tokens plus the configured output limit before
considering later turns. The hold lasts one admission pass and counts
neither as dispatched work nor as token usage. Opening requests make no
such reservation. An omitted setting preserves the original refill order.

The plan digest binds the choice in trust inputs, admissions and schedule
comparisons. Replay checks the declared policy and retained observations.
It cannot reconstruct unrecorded scheduling opportunities or independently
attest the host executable from a worker receipt.

A `batch_size` of 65 through 512 requires `provider: vllm_offline`,
`settings.scheduler: continuous-v1` and `settings.strict: false`.
For these plans the host checks for `tick_transport: base64-v1` alongside
the receipt at startup, both in preflight and during collection.
The worker sends each completed turn's UTF-8 text as
canonical padded Base64 in its internal response. The collector decodes
it before processing the turn. This transport leaves the signed reply
and checkpoint formats unchanged.

For continuous collection, let `b` be `limits.bytes`, the session output
limit in bytes. The worker response frame allows 16 MiB, reserving
65,536 bytes per frame and 2,048 bytes per reply for overhead. Preflight
reports `effective_concurrency` as the smaller of `batch_size` and the
following whole number of replies.

| Requested slots | Maximum replies per frame |
| --- | --- |
| 1–64, original JSON text | `(16777216 - 65536) // (6 * b + 2048)` |
| 65–512, Base64 text | `(16777216 - 65536) // (4 * ceil(b / 3) + 2048)` |

Here `//` rounds down. [Actual concurrency](../user-guide/workflow-review.md#choose-a-request-limit)
also depends on available work, context and active token reservations.

Only continuous vLLM workflows accept `settings.engine_step_tokens`.
Without `settings.chunked_prefill`, use a JSON integer from
`max(context, batch_size)` through `batch_tokens`, inclusive. Omitting
both settings keeps `batch_tokens` as the limit for active reservations
and each engine step.

Workflow plans v1 and v2 accept `settings.chunked_prefill` only as the
JSON boolean `true`. It requires `scheduler: continuous-v1`, `strict: false`,
`cache: false` and an explicit integer satisfying
`batch_size <= engine_step_tokens < context`. The existing
`output < context <= batch_tokens` limit still applies. The plan binds
both settings. Preflight and generation receipts must match the request.
Earlier plans and receipts keep their original interpretation. Use a
worker and verifier that support the option and qualify a new plan when
changing either setting.

The optional `settings.deep_gemm_warmup` accepts only `"skip"` for
vLLM workflows with `scheduler` set to `continuous-v1`, `precision` set
to `fp8` and `strict` set to `false`. The plan binds the request.
Preflight and runtime provider receipts must confirm the same value
in `deep_gemm_warmup`. Plans that omit the field retain their original
receipt format, including strict FP8 plans.

The optional `settings.batch_invariant` field accepts only the JSON
boolean `true`. It requires `settings.scheduler` set to `continuous-v1`
with both `cache` and `strict` set to `false`. The model digest binds
the request. Preflight and collection require `batch_invariant: true`
in the provider receipt. Omit the field in both the plan and receipt
for ordinary execution. Replay rejects missing, unexpected or mismatched
declarations. See [offline vLLM text](runtime-providers.md#offline-vllm-text)
for the limits of this check.

Text grades optionally set an inclusive `min_words` alongside `max_words`.
Both count whitespace-separated fields. `required` and `forbidden` match
literal, case-sensitive substrings. The optional `negated_only` array
contains distinct lowercase English words. Each occurrence must satisfy
the [direct negation rule](../user-guide/workflow-review.md#review-answers-and-observed-behavior).
An explicitly selected range or negation rule adds per-answer `text_checks`
to the profile. Earlier profiles keep their original representation.

The optional plan field `checkpoint_encoding: replies-v1` selects
`invarlock/workflow-replies-v1` for deployment and rating pages. The
default remains `invarlock/workflow-checkpoint-v1`. A compact session
stores its slot, ordered replies and digest of the complete session record.
The collector stores UTF-8 text once. If JSON escaping exceeds the size
of padded base64, the reply carries canonical `text_b64` in place of
`text`. After authentication, the verifier replays every turn and checks
the complete trace digest and canonical representation. Missing answers,
reviewer decisions and isolated software observations retain their
existing fields. The approved plan binds the encoding and all limits.

Compact plans also admit per-variant function declarations with a
bounded transition table or a pinned operator simulator. Compact
operator records include aligned `witnesses` for dispatched calls.
The observation, state commitment and binding to the exact call and
prior history are checked against the replayed trace. No simulator
code is distributed through the contract.

A `project` grade binds file identities, the editable set, protected
test and reference identities, and an isolated runner. For defect
identification only, `probe_domain: indexed-inputs-v1` declares that
the test input digests enumerate every permitted probe. The plan and
approved inventory bind that declaration. Collection and replay match
the canonical JSON digest of the submitted input without type coercion.
An unlisted input gives `invalid_submission` once starting behavior is
observed. Only the starting checks run. If those checks fail to return
an observation, the result stays unresolved. Omit the field to allow
fresh probes. A protected vector commitment cannot establish membership.

An `assessment` grade pins a separate assessor, method and material. Its signed
`invarlock/workflow-assessment-v1` observation binds the complete request
including plan, slot, side, exact answer and session. The signed body
contains `binding`, `outcome`, `details`, `format` and the signer
fingerprint. An optional protected `suite` requires the ordered run
commitments for a mechanical result. The assessor is responsible for
observing that execution. Referral details are informational.

The optional `packaging` field selects
`invarlock/workflow-volumes-v1`. Its signed root index commits to one
plan, inventory, ordered list of volumes and profile digest. Each volume
binds its directory name, total bytes and ordered page inventory.
Replay reconstructs the layout from canonical page order and byte counts.
There are at most 256 volumes and at most 2 GiB in aggregate. The original
plan and index retain their own limits. See
[volume sizing](../user-guide/workflow-review.md#keep-one-decision-across-volumes).

A [workflow review](../user-guide/workflow-review.md) supports disjoint
inventories and different methods in one directory. Its `workflow.json`
contains a signed `invarlock/workflow-review-v1` index binding the plan,
inventory, ordered shard names, byte counts, digests and recomputed profile.
The recipient needs every referenced shard and `plan.json`. Signed records
bind role, page, planned jobs, attempts, observations and worker facts.
Collection journals are provisional. An optional external
`invarlock/workflow-receipt-v1` binds the verified result and verifier.

The corresponding `invarlock/workflow-profile-v1` or
`invarlock/workflow-profile-v2` reports separate measurements, counts,
transitions, case links, intervals and decision roles. A null score means
no grade is available. V2 adds `pending_critical` per workflow. Missing
critical subject grades block a pass even on descriptive workflows.
A known failure takes precedence. Missing baseline grades still leave
the pair unresolved. On rated variants each side also has `score_exact`
and ordered `rating_values_exact`. Each exact value is null, a decimal
integer string or a reduced fraction string such as `"2/3"`. Use these
values for comparisons. Rounded numbers may coincide at a policy boundary.

For incomplete binary workflows and incomplete v2 rated workflows,
`report --explain` adds an unsigned `missing_grade_bounds` map keyed by
workflow ID. Each entry gives lower and upper subject-minus-baseline
values as exact fraction strings for `variants`, `scenarios` and `units`.
The calculation varies missing final grades independently from zero to
one, except where a mechanical failure forces the worst grade. It keeps
observed grades fixed and applies the declared aggregation at both levels.
It does not resolve missing trials or disputes. V1 rated profiles lack
exact final marks. The original signed `identification_bounds` remain
outer bounds at each level.

Only a report with requested case IDs adds the unsigned `case_selection`
object. Its `purpose` is `navigation_only` and `case_ids` preserves request
order. `selected` and `total` count variant pairs in the selection and full
review. `selected_missing` and `missing` count pairs lacking a grade on
either side in each group. The signed profile, receipt, denominators and
policy always cover the original review.

Verify the original package to authenticate a
derived view. A linked `invarlock/workflow-rescore-v1` binds both plans
and the original review. A separately pinned recipient may instead sign
`invarlock/workflow-recipient-rescore-v1`, which also identifies the
collector and revised inventory. The verifier recomputes the result
against the original signed evidence and the independently supplied
revised plan. The recipient cannot replace the original measurement or
owner decision. None of these formats changes same-answer evidence
sets, imports or acceptance attestations.

### Hosted workflow deployments

Only `baseline` and `subject` can select `provider: hosted_chat`. Either
selection requires a v2 plan with `checkpoint_encoding: replies-v1`,
`limits.attempts: 1` and `limits.unresolved: stop`. The separate
[operator permit](../user-guide/workflow-review.md#authorize-one-hosted-side)
has exactly `format` (`invarlock/workflow-service-permit-v1`), `plan`
(digest), `side` and `max_calls`. Recipient verification uses the independent
workflow trust inputs and needs no permit or service access.

For this provider, `model` and `revision` are owner labels. The `artifact`
digest covers the canonical `settings` object with a final newline.
The collector sends `request_model` and checks the returned model and
provider against `response_model` and `response_provider`. A match
cannot establish which weights ran.

Replay rebuilds each request from visible history and checks `rendered`
against the SHA-256 digest of the encoded body without a trailing newline.
For a completion, `service.response` hashes the raw response bytes and
`service.completion_id` hashes the canonical JSON string of the ID
with a final newline. Replay rejects repeated completion IDs for the
same service within a review. The raw
body and ID are absent, so the recipient relies on the collector for
[returned text, identity and usage](../user-guide/workflow-review.md#read-hosted-observations).

The optional [`openrouter-tools-v1` profile](../user-guide/workflow-review.md#use-native-functions-on-openrouter)
requires `service: openrouter`, `reasoning: none` and a closed `routing`
object. The service must use the declared model and provider. A returned
non-default tier is rejected. The original `chat-completions-v1` profile
retains its plain-message grammar and rejects `routing`.

For a native `tool_calls` finish, `text` retains the original argument
string. The additional `service.call` contains the unique per-session
`id`, function `name`, visible assistant `content` (possibly null) and
the optional integer `index` (zero only).

Only `openrouter-tools-v1` accepts `settings.max_call_metadata_bytes`.
The value must be an integer from 768 through 65,536 and cannot exceed
`settings.max_response_bytes`. Omission keeps the 768-byte limit. For
each call, collection and replay check the canonical UTF-8 encoding of
`{"call": marker}`, where `marker` is the `service.call` object. Count
the wrapper, visible preamble, JSON escaping and final newline (LF).
The settings digest binds this local limit. The request omits it.

Visible text and arguments both consume the session output allowance.
Only a terminal text reply supplies the answer. Replay restores
the assistant call and a `tool` message with the matching `tool_call_id`.
The message contains only the JSON observation, or `{"error":"invalid_call"}`
for a rejected call without an observation. As with text sessions, replay
uses the declared table or the recorded operator witness. Tool identifiers
are visible in the evidence. Assess them before sharing.

### Token evidence

For offline vLLM with `settings.scheduler` set to `continuous-v1`, the
optional `settings.token_evidence` value `sha256-v1` requires a matching
`token_evidence` value in the provider receipt. A signed reply with
`finish` equal to `stop` or `length` carries a `tokens` object with
exactly these fields.

| Field | Worker observation |
| --- | --- |
| `sha256` | Digest of the ordered output token ID array, including a stop token if returned by the engine |
| `stop_id` | Last ID if it matches a declared stop ID, otherwise `null` |
| `worker` | Digest of a fresh nonce for this engine instance |
| `ordinal` | Zero-based request admission number within this engine, counting each turn |
| `width` | Number of live requests after admitting this group, including this request |
| `cohort` | Digest of the sorted array of all live session scope IDs at that admission |

Digests use SHA-256 of canonical JSON with a final newline. A session
scope hashes the ordered pair of role and slot ID. The width describes
the worker's admissions. Individual GPU kernels may use other batch
sizes. A timeout, cancellation, context limit or infrastructure failure
without a completion carries no `tokens` object. The full token array
is absent from the package. Verification authenticates the recorded
observations and checks their consistency. It cannot independently
recover the sequence or prove honest generation.

For each recorded admission, replay reserves the full output allowance
and at least one input token per live request. For a complete deployment
trace it checks the first group and the latest known prompts of peers
at each change of cohort against `batch_tokens`. A later turn replaces
the earlier reservation for the same session. Repeated cohort digests
can cover multiple steps. Incomplete records and ambiguous departures
limit which simultaneous reservations can be reconstructed.

### Workflow schedule qualification

The recipient supplies `invarlock/workflow-qualification-v1` as a separate
JSON file. Its packaged schema is `workflow_qualification.schema.json`.
Use the recipient's own approved inputs for each run. Do not copy trust
settings from the reviews under test.

- `roles` selects `baseline`, `subject` or both. For each role, pin
  `torch`, `cuda` and `memory` (total device bytes). Set the required
  `minimum_sessions`, `minimum_multiturn` and `minimum_prompt_tokens`.
  The last threshold applies to the largest rendered opening.
- `runs` names each comparison input. Every entry has a unique `name`,
  a `kind`, an `against` reference, an independently approved
  `invarlock/workflow-trust-v1` object in `trust` and `limits` for every selected
  role. Pin distinct run IDs and plan digests. The plan identifies the
  model, device, backend, wheel, image and sampling settings.
- Each role's `limits` declares the configured `cap`, observed width
  required by `minimum_peak`, session counts per engine instance in
  `worker_sessions` and the required `minimum_cohort_changes` against
  its comparison run. The latter counts matched turns with different
  admission cohorts. Count sessions separately from turns. Match `cap`
  to the plan's requested `batch_size`. A `minimum_peak` above the
  deployment's `effective_concurrency` cannot be met.

Start with `kind: reference` and `against: null` for the serial control.
Include at least one `batch` run naming the reference in `against`.
To test `repeat`, `reorder`
or `restart`, name an earlier batched run and keep its cap fixed. Only
`reorder` changes the order of the same case inventory. See the
[recipient procedure](../user-guide/workflow-review.md#qualify-recorded-schedules)
for worked limits and interpretation.

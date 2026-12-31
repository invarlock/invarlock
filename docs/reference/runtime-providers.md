# Runtime providers

> **Reference**
>
> **Surface:** Runtime provider ABI `1`, provider identities, settings,
> resources and discovery.
>
> **Stability:** Providers must match ABI `1` exactly. First-party settings
> and capability declarations are closed.
>
> **Use this page when:** Selecting, configuring, implementing or testing a
> provider.

Runtime-provider ABI `1` isolates backend-specific artifact identity and
execution from the evidence transaction. Hugging Face Transformers is built
into the core distribution. GGUF through `llama.cpp`, TensorRT-LLM, offline
vLLM and Hugging Face vision-text have optional backend dependencies.

For a workflow plan that sends chat messages to a service, see
[hosted chat](#hosted-chat-in-workflow-plans). That collector operates
outside the native provider ABI.

## Provider protocol

A provider implements `RuntimeProvider` with an exact `name` and
`abi_version`, then supplies:

```python
def validate_config(spec: ModelRuntimeSpec) -> None: ...
def capabilities() -> RuntimeProviderCapabilities: ...
def identify_artifact(spec: ModelRuntimeSpec) -> ModelArtifactIdentity: ...
def authenticate_artifact(
    spec: ModelRuntimeSpec,
    artifact_path: Path,
) -> ModelArtifactIdentity: ...
def prepare_execution(
    spec: ModelRuntimeSpec,
    resources: RuntimeArtifactResources,
) -> RuntimeExecutionContext: ...
def open(spec: ModelRuntimeSpec, context: RuntimeExecutionContext) -> RuntimeSession: ...
```

The optional `validate_evaluation_inputs(spec, resources, schedule)` hook
checks external inputs before loading a model. For example, `hf_vision_text`
uses it to authenticate and decode the selected images.

The opened session provides `score(batch)`, `runtime_receipt()`, and `close()`.
Provider state is opaque. Backend imports must be lazy so discovery and contract
inspection remain usable without loading a model runtime.

| Method | Input | Required result or effect |
| --- | --- | --- |
| `validate_config` | Closed `ModelRuntimeSpec` | Reject unknown, missing, malformed, or inconsistent settings |
| `capabilities` | None | Return closed artifact, task, metric, and execution-mode declarations |
| `identify_artifact` | Validated spec | Return a typed portable identity reproducible from authenticated inputs |
| `authenticate_artifact` | Validated spec and local artifact path | Read the local bytes without loading the backend, require their canonical identity to equal the spec, and return that identity |
| `prepare_execution` | Spec and caller-owned resources | Authenticate local resources and return an immutable execution context |
| `open` | Spec and context | Open one session without changing the authenticated identity |
| `session.score` | Ordered `EvaluationBatch` | Return one ordered `ScoringObservation` for that batch |
| `session.runtime_receipt` | Completed scoring state | Return a receipt bound to the latest complete observation |
| `session.close` | None | Release resources; repeated close calls must be safe |

## Capabilities and current scope

Capabilities are closed over:

- artifact formats: `hf_snapshot`, `gguf`, `tensorrt_llm_engine`;
- canonical tasks declared by each provider, currently `text_causal` and
  `vision_text_generation` across shipped integrations;
- collection metrics: `exact_match` and `normalized_nll_per_utf8_byte`; and
- execution modes: `in_process`, `local_process`, `container`.

The request loader checks the selected scorer's required collection metric
against the provider declaration. Native `judge` and deterministic extensions
collect authenticated output text through the existing `exact_match` path;
they do not require a new provider metric. The bounded text judge profile also
requires text task inputs and answers, so a vision-text capability alone
does not establish judge compatibility. An explicitly authorized deterministic
extension derives unit-interval values from those authenticated text facts
after collection.
Strict evidence execution requires a real offline container. Only
`vllm_offline` with `settings.strict` set to `false` permits a batch
size above one. That generation setting leaves container isolation in place.

| Shipped provider | Distribution | Artifact | Metric | Declared mode | Strict device |
| --- | --- | --- | --- | --- | --- |
| `vllm_offline` | `invarlock` | `hf_snapshot` | `exact_match` | `container` | `cuda` in an authenticated side worker |
| `hf_transformers` | `invarlock` | `hf_snapshot` | `exact_match`, `normalized_nll_per_utf8_byte` | `in_process` | `cpu` or `cuda`, inside its authenticated side worker |
| `llama_cpp` | `invarlock` | `gguf` | `exact_match` | `container`, `local_process` | `cpu`; strict evidence uses an authenticated side worker |
| `tensorrt_llm` | `invarlock` | `tensorrt_llm_engine` | `exact_match` | `container` | `cuda` in an authenticated side worker |
| `hf_vision_text` | `invarlock` | `hf_snapshot` | `exact_match` | `container` | `cuda` in an authenticated side worker |

The retained [container engine execution reference](https://github.com/invarlock/invarlock/blob/main/examples/qualification/container-engines/README.md)
provides signed packs and offline replay for these observed configurations:

| Executed path | Docker 29.8.1 | Rootful Podman 5.7.0 | Scope |
| --- | --- | --- | --- |
| HF exact match, normalized NLL and native judge capture | CUDA passed | CUDA passed | Three unchanged scorer tests per engine; judge measurements are fixed offline fixtures |
| TensorRT-LLM BF16/FP8 comparison | Passed | Passed | Same prepared engines, 102 records and unchanged policy |
| HF vision-text 2B/7B comparison | Passed | Passed | Same checkpoints, four tutorial cases and permissive policy |

These results bind source `59d9bbc048d1fe10083e912b32912445cb7bb974`, its
recorded wheel and image digests, and one H100 host. They establish execution
and signed replay within that scope, not general model quality, rootless GPU
support, or qualification of another source revision. Docker GPU selection and
Podman CDI device selection are explicit; there is no silent engine fallback.

The built-in HF scorer computes log-probability facts by teacher-forcing a
target token sequence that must decode as the exact schedule `expected_output`
when appended to the prompt tokens. Boundary-unstable encodings fail closed.
It binds the target token count and verifier-checkable UTF-8 byte count in each
scoring record. Normalized NLL divides by expected-output bytes, so it remains
comparable across tokenizers. It measures teacher-forced expected-continuation
likelihood regression rather than general model quality. When authenticated
tokenizer digests and paired token counts match, the verifier may render a
token-weighted perplexity ratio as an interpretation without giving it policy
authority. The GGUF provider
does not declare normalized NLL: its authenticated execution surface is
the raw `llama-completion` executable, which emits generated bytes but no
deterministic per-target-token log probabilities. TensorRT-LLM and Hugging Face
vision-text likewise expose only exact-match collection; authenticated text
outputs can also support a compatible scorer extension or native judge profile. A provider may not emit a metric it did not advertise, and
request loading rejects that mismatch before execution.

## Artifact identity

Providers return one typed identity:

- Hugging Face binds a model ID, immutable revision and/or checkpoint tree,
  plus tokenizer metadata;
- GGUF binds the regular file bytes, GGUF metadata, tensor inventory, and
  tokenizer metadata; and
- TensorRT-LLM binds the engine tree, file inventory, builder configuration,
  tokenizer metadata, engine metadata, and target compute capability.

The identity must be reproducible from the request-side `ModelRuntimeSpec` and
the exact artifact. The transaction compares imported identities with a fresh
provider derivation.

| Artifact format | Identity fields beyond `format_version` and `artifact_format` |
| --- | --- |
| Hugging Face snapshot | `model_id`, `immutable_revision` and/or `checkpoint_tree_sha256`, `tokenizer_metadata_sha256` |
| GGUF | `artifact_name`, `sha256`, `byte_length`, `gguf_metadata_sha256`, `tensor_inventory_sha256`, `tokenizer_metadata_sha256` |
| TensorRT-LLM engine | `bundle_name`, `engine_bundle_tree_sha256`, `file_inventory_sha256`, `builder_config_sha256`, `tokenizer_metadata_sha256`, `engine_metadata_sha256`, `target_compute_capability` |

Identity fields describe authenticated bytes, not merely a user-facing model
name. GGUF and TensorRT-LLM use privacy-safe digest-derived model IDs in their
runtime specs so local filenames and host paths cannot enter public evidence.

## First-party settings

Settings are JSON scalars in `request.yaml`. Unknown keys fail closed.

### `hf_transformers`

| Setting | Requirement | Meaning |
| --- | --- | --- |
| `immutable_revision` | Identity: revision or checkpoint tree required | Immutable upstream revision |
| `checkpoint_tree_sha256` | Required for local execution | Authenticated checkpoint-directory tree digest |
| `tokenizer_metadata_sha256` | Required | Authenticated tokenizer contract digest |
| `batch_size` | Required for strict receipt; must be `1` | Scoring batch size |
| `context_length` | Required, positive integer | Maximum input context |
| `max_output_tokens` | Required, positive integer | Maximum generated output |
| `offline` | Required and `true` | Backend offline intent |
| `seed` | Required, non-negative integer | Deterministic seed |
| `timeout_seconds` | Required, positive integer | Per-call timeout |

The provider loads only local files, disables remote code, requires
SafeTensors-compatible loading, and authenticates the checkpoint tree and
tokenizer contract against the declared digests. Hugging Face documents the
underlying library's [offline-mode
controls](https://huggingface.co/docs/transformers/installation#offline-mode);
InvarLock additionally binds its own strict runtime and receipt conditions.

### `hf_vision_text`

| Setting | Requirement | Meaning |
| --- | --- | --- |
| `immutable_revision` | Required when the artifact identity includes it | Immutable upstream revision |
| `checkpoint_tree_sha256` | Required | Authenticated checkpoint-directory tree digest |
| `tokenizer_metadata_sha256` | Required | Authenticated tokenizer contract digest |
| `processor_metadata_sha256` | Required | Authenticated multimodal processor contract digest |
| `batch_size` | Required for strict receipt; must be `1` | Scoring batch size |
| `context_length` | Required, positive integer | Maximum input context |
| `max_output_tokens` | Required, positive integer | Maximum generated output |
| `offline` | Required and `true` | Backend offline intent |
| `seed` | Required, non-negative integer | Deterministic seed |
| `timeout_seconds` | Required, positive integer | Per-call timeout |

The closed set is the Hugging Face text contract plus
`processor_metadata_sha256`, with `checkpoint_tree_sha256` mandatory for every
vision-text request. The provider authenticates the checkpoint, tokenizer, and
processor before execution and resolves image bytes through the caller-owned
content store described in the user guide.
Both Hugging Face providers reject a tokenized input that exceeds the declared
`context_length`; they do not silently shorten the input before scoring.

### `llama_cpp`

Inspection and independent verification require
`artifact_byte_length`, `artifact_sha256`,
`backend_binary_sha256`, `backend_source_sha256`, `backend_version`,
`batch_size`, `context_length`, `cpu_threads`, `gguf_metadata_sha256`,
`max_output_tokens`, `prompt_batch_size`, `prompt_microbatch_size`, `seed`,
`tensor_inventory_sha256`, `timeout_seconds`, and `tokenizer_metadata_sha256`.
No additional settings are accepted. Digest values are lowercase bare SHA-256
values. Verification rejects GGUF requests that omit any of the three backend
execution controls listed below.
The provider authenticates the GGUF bytes, typed metadata and tensor inventory,
tokenizer metadata, and the pinned `llama.cpp` executable and source archive.
The strict path scores one record at a time. The following controls affect
processing within that record.

| Setting | Accepted positive integer |
| --- | --- |
| `cpu_threads` | At most 256 |
| `prompt_batch_size` | At most 4,096 and no larger than `context_length` |
| `prompt_microbatch_size` | No larger than `prompt_batch_size` |

Independent verification also requires the normalized-request digest from the
reviewed preflight result. It reconciles every GGUF identity, backend, and shared
execution setting in that request with the authenticated provider receipt.

### `tensorrt_llm`

Every key is required: `backend_build_sha256`, `backend_version`, `batch_size`,
`builder_config_sha256`, `context_length`, `engine_bundle_tree_sha256`,
`engine_metadata_sha256`, `file_inventory_sha256`, `max_output_tokens`,
`runner_binary_sha256`, `seed`, `target_compute_capability`, `timeout_seconds`,
and `tokenizer_metadata_sha256`. The target compute capability uses
`major.minor` notation and is checked against the observed GPU. The provider
binds the engine tree, build configuration, file inventory, runner, backend,
tokenizer, engine metadata, and GPU target. See NVIDIA's [TensorRT-LLM
documentation](https://nvidia.github.io/TensorRT-LLM/) for backend concepts;
the InvarLock provider defines the evidence bindings above.
Submitted batches must fit the declared `batch_size` and authenticated engine
capacity; oversized batches are rejected before generation.

## Scoring obligations

For every schedule record, a provider emits one record with the same
`record_id` and `input_sha256`, in exactly the same order. Successful records
carry output facts, log-probability facts, or both. Failed records carry an
error code and no measured output facts; canonical evidence rejects them.

| Scoring-record field group | `ok` record | `error` record |
| --- | --- | --- |
| `record_id`, `input_sha256`, `status` | Required | Required |
| Output text and output digest | Required for `exact_match`, native judge and scorer-extension collection | Forbidden |
| `logprob_sum`, positive `token_count`, positive `utf8_byte_count` | Required for normalized NLL | Forbidden |
| `error_code` | Forbidden | Required |

The exact schema determines the allowed combinations. A batch must contain
exactly one record for every schedule entry, with no reordering, duplication,
omission, or replacement by positional IDs.

The observation binds the provider name, artifact-identity digest, schedule
digest, ordered records, and an aggregate-source digest computed from those
records. Providers report facts; InvarLock owns aggregate scores and policy
arithmetic.

Provider discovery does not authorize scorer extensions. An embedding that
selects `comparison.scorer_extension` must supply an explicit
`ScorerExtensionRegistry` to both evaluation and verification. That registry
may contain caller-injected scorers or may explicitly enable discovery from
the separate `invarlock.scorers` entry-point group.

The runtime receipt must agree with the provider's capabilities and bind:

- plugin distribution and version;
- backend identity with at least one source, binary, or build digest;
- artifact identity;
- deterministic execution settings;
- device facts;
- the outer image digest; and
- the scoring-observation digest.

## Caller-owned resources

Requests cannot grant host permissions or name executable support resources.
For each side, the caller supplies an absolute, non-symbolic resource root, a
primary artifact, closed support-resource names, device kind, and container
image digest through `RuntimeArtifactResources`. Each access repeats
component-by-component no-follow validation.

The public CLI environment resolver uses the variables listed in
[Environment variables](environment.md). A programmatic caller can supply its
own resource resolver to `evaluate_request_file`.

## Per-side OCI execution

The host owns the canonical schedule and launches one independently configured
worker for baseline and one for subject. A shared image, digest, device, and
entrypoint profile can provide defaults; every value also has a per-side
override. The selected image reference and digest must agree before launch.

Each worker receives only:

- its read-only job and canonical schedule;
- its read-only primary artifact and closed support resources;
- an isolated writable side-output directory; and
- the device mapping selected for that side.

The evidence-signing and verifier keys remain on the host. After both workers
exit successfully, the host loads exactly the six expected side files,
reproduces the artifact and runtime bindings, derives paired records, and signs
the closed evidence bundle.

CPU workers may run concurrently. Workers on two different explicit CUDA
indexes, such as `cuda:0` and `cuda:1`, may also run concurrently. Generic CUDA,
a shared explicit index, and CPU/CUDA pairs run sequentially. The selected CUDA
device only exposes hardware; the image must already contain a CUDA-capable
runtime. See [Environment variables](environment.md#canonical-hugging-face-runtime-images)
for the separate canonical CPU and x86_64 CUDA image targets.

The host applies the same caller-owned `OciWorkerLimits` to each side: a
positive CPU decimal, an integer MiB memory ceiling, and a numeric non-root
`UID:GID`. Defaults are four CPUs, 65536 MiB, and `65532:65532`. The submitted
request cannot alter them. A worker also receives a finite outer deadline
derived from its validated per-record `timeout_seconds` and the authenticated
schedule length, capped at 24 hours; expiry stops or kills the exact container
before the side fails closed.

## Discovery and authorization

Providers register in the `invarlock.runtime_providers` entry-point group. The
registry validates entry-point name, distribution identity, module/class path,
module-declared ABI, instance ABI, and provider name before use.

Python entry-point discovery follows the [PyPA entry-points
specification](https://packaging.python.org/en/latest/specifications/entry-points/).
For example:

```toml
[project.entry-points."invarlock.runtime_providers"]
example_runtime = "example_invarlock.provider:ExampleProvider"
```

Entry-point metadata belongs to an installed distribution. Making a source
tree importable with `PYTHONPATH` does not register a provider and cannot
satisfy this authorization boundary. The interpreter that performs provider
discovery must contain the matching-version core distribution and the exact
provider runtime selected for the transaction.

The listed built-in runtime providers are recognized without
enabling arbitrary plugins. Other installed entry points are ignored unless
`INVARLOCK_ALLOW_THIRD_PARTY_PLUGINS` is explicitly enabled. Strict evidence
execution records that setting and requires it to be false, so enabling
arbitrary plugins is not compatible with the strict evidence path.

## Built-in runtime providers

Install the core wheel into the qualification host interpreter and check
discovery through that interpreter:

```bash
"$PYTHON" -m pip install invarlock
"$PYTHON" -m invarlock.runtime_providers.llama_cpp_conformance
```

Check the built-in TensorRT-LLM provider the same way:

```bash
"$PYTHON" -m pip install invarlock
"$PYTHON" -m invarlock.runtime_providers.tensorrt_llm_conformance
```

Install and check the vision-text extra. Its Pillow dependency supports host
preflight; the inference stack remains in the runtime image:

```bash
"$PYTHON" -m pip install 'invarlock[vision-text]'
"$PYTHON" -m invarlock.runtime_providers.hf_vision_text_conformance
```

Each command returns a JSON object whose `ok` value must be true and whose
provider and ABI must match the installed core. Conformance checks packaging,
entry-point identity, protocol structure, and lightweight contract behavior; it
does not execute a representative model or certify GPU compatibility.

Artifact inspection for either native provider executes backend code. Run it in
the exact digest-pinned, network-disabled runtime image with read-only artifact
mounts. TensorRT-LLM inspection also requires the target GPU. See the [provider guide](../user-guide/runtime-providers.md) for the
binding constructors and inspection examples.

The conformance output is one JSON object:

```json
{
  "abi_version": "1",
  "errors": [],
  "ok": true,
  "provider": "llama_cpp"
}
```

`ok: true` proves lightweight packaging, discovery, and protocol compatibility.
It does not prove that a model artifact loads, that native binaries match an
image, or that a representative score succeeds. Follow it with a digest-pinned
runtime canary for the exact artifact/backend/device combination.

### Candidate wheel manifest

Maintained qualification executes caller-selected wheel artifacts, not an
arbitrary first-party installation already visible to the host interpreter.
Build the core distribution, then use the maintained helper to create
one no-clobber manifest. The same core wheel contains all maintained providers,
including GGUF:

```bash
make dist-check
install -d -m 700 qualification
python scripts/qualification_candidate_wheels.py \
  --wheel dist/invarlock-*.whl \
  --output "$PWD/qualification/gguf-candidate-wheels.json"
export CANDIDATE_WHEEL_MANIFEST="$PWD/qualification/gguf-candidate-wheels.json"
```

The helper accepts `--wheel` paths, resolves only real `.whl` files, captures
their SHA-256 digests, and creates a new
`invarlock/qualification-candidate-wheels-v1` document with restrictive file
permissions. The current driver accepts exactly one `invarlock` distribution
whose contents match the authenticated source archive; separate provider wheels
are not accepted. Provider backend dependencies, artifacts and support resources
remain separate runtime inputs. Recreate the manifest whenever the wheel changes,
and pass the same
`CANDIDATE_WHEEL_MANIFEST` to canary, readiness, and evidence qualification.

`PYTHON` owns the third-party dependency environment used by qualification.
It must provide the dependencies declared by the candidate wheels, such as
cryptography and JSON Schema support from the core or Pillow for vision-text
host preflight. It does not select the first-party candidate. The driver
extracts the authenticated wheels into a private site, places that site before
the interpreter's dependency paths, and probes the expected distribution and
provider entry-point metadata before running the public transaction. An older
installed InvarLock runtime therefore cannot substitute for a
manifest candidate. Model-runtime dependencies such as Torch, Transformers, or
TensorRT-LLM remain inside the digest-pinned runtime image.

Use the [GGUF example](https://github.com/invarlock/invarlock/blob/main/examples/integrations/gguf-llama-cpp/README.md)
to compare two real GGUF artifacts with `llama.cpp`. The
[vision-text example](https://github.com/invarlock/invarlock/blob/main/examples/integrations/hf-vision-text/README.md)
runs a prompt-and-image comparison with local checkpoints and an authenticated
content store. Its host preflight uses the same
frozen caller-owned side resources as execution and authenticates every
schedule-selected media object before any worker or GPU starts; workers repeat
the check before model preparation. The core wheel includes
`python -m invarlock.runtime_providers.tensorrt_llm_canary`, which checks the authenticated
engine bundle, exact runner protocol, selected GPU, image digest, and one
representative request. Run each qualification only inside its intended
digest-pinned runtime. None of these commands supplies or qualifies a
production model fixture.

Maintained qualification adds a signed canary prerequisite around those
provider checks. Run `runtime-qualification-canary` at the repository root for a small representative request
through one exact image digest. Retain its evidence, signed strict-pass receipt,
original verifier-owned trust profile, and referenced verifier private key.
Subsequent readiness and evidence targets require `CANARY_EVIDENCE`,
`CANARY_RECEIPT`, and `CANARY_TRUST_PROFILE`. They authenticate the saved receipt,
check the evidence inventory and checksum chain, and require matching image
digest, per-side runtime-provider identities, task, acceptance binding, and
CPU/CUDA device class. Acceptance matching requires the same built-in metric or
the same scorer ID, version, descriptor digest and configuration digest; CUDA
indices may differ. A change to any required match needs a new signed canary.
This prerequisite does not rerun full semantic verification. These targets still
require the original verifier private key; standalone receipt checking can use
an independently trusted public key.

This signed canary is a real end-to-end transaction. By contrast, readiness is
execution-free and starts no model worker. The sequence prevents many jobs
from being launched through an image that cannot complete one representative
strict transaction. It does not prove that another model loads, fits device
memory, satisfies backend-specific compatibility, or completes its own run.

The maintained qualification targets delegate to one repository driver rather
than assembling separate shell transactions. The driver authenticates the Git
source archive against the execution files in the named local Git commit,
requires matching source labels on the runtime
image, executes every child from a private archive-backed source snapshot and
empty working directory, matches the caller-digested candidate wheels to that
source, and executes the core provider code through an isolated
interpreter bootstrap. The qualification summary binds the candidate manifest,
candidate wheel digests, and selected interpreter digest in addition to the
normalized request digest returned by preflight.

Qualification assumes a controlled host: the selected Python dependency
closure, container daemon, kernel, driver, and device stack remain trusted
computing base. Release qualification therefore uses a fresh hash-locked Linux
environment, the real container journey, and a signed canary for each claimed
provider/task class. Stronger host claims require an independent rerun or
measured-execution attestation.

Completion also requires strict pack verification plus an independent check of
the signed receipt and the renderer-observed pack identity. Readiness mode
performs the same source, image, request, trust, output, provider, and
runtime-availability checks without starting a model worker, after reverifying
the required signed canary. Create the exact archive with
`scripts/qualification_source.py create`; maintained image builds reject absent
or malformed source bindings before invoking Docker or Podman.

For these targets, `QUALIFICATION_DRIVER_PYTHON` launches the standard-library
driver while `PYTHON` supplies the dependency paths used by provider discovery,
preflight, and the public CLI children. First-party distribution and
entry-point metadata come from `CANDIDATE_WHEEL_MANIFEST`, not from
`PYTHONPATH` or an installed core package. The vision-text host
environment additionally needs Pillow; its Torch and Transformers inference
dependencies remain in the runtime image.

The providers use the repository-root targets. Supply
`QUALIFICATION_DEVICE` explicitly. Optional `QUALIFICATION_CPUS`,
`QUALIFICATION_MEMORY_MIB` and `QUALIFICATION_USER` apply to each worker.
Keep the image, digest and worker limits fixed across the signed canary,
readiness check and evidence run.

The TensorRT-LLM runner reads one canonical JSON evaluation request from
standard input and returns one canonical JSON response on standard output.
A nonzero exit or an unknown response field fails the call. Single-rank engines
require `world_size`, `tp_size` and `pp_size` to equal 1. The optional `cp_size`
defaults to 1. Inspection and execution both reject booleans in these fields.

| Runner operation | Limits |
| --- | --- |
| Inspection | 120 seconds and 16 KiB each for standard output and standard error |
| Evaluation | 1 MiB request, 2 MiB standard output and 256 KiB standard error |

## Third-party provider requirements<span id="authoring-an-abi-provider"></span>

Third-party authors implement the protocol against the stable ABI module, keep
backend imports behind `prepare_execution` or `open`, and publish one entry
point. This minimal shape illustrates the boundary; it omits the required typed
constructors and validation logic:

```python
from invarlock.core.runtime_provider import INVARLOCK_RUNTIME_PROVIDER_ABI


class ExampleProvider:
    name = "example_runtime"
    abi_version = INVARLOCK_RUNTIME_PROVIDER_ABI

    def validate_config(self, spec):
        ...

    def capabilities(self):
        ...

    def identify_artifact(self, spec):
        ...

    def authenticate_artifact(self, spec, artifact_path):
        ...

    def prepare_execution(self, spec, resources):
        ...

    def open(self, spec, context):
        ...
```

Use the exported typed value classes rather than free-form dictionaries.
Provider authors own their conformance harnesses and can use the first-party
provider suites as examples.
Tests should cover unknown settings, byte-authentication and each identity mismatch,
no-follow resource access, record order and failure shapes, receipt-to-observation
binding, deterministic canonical bytes, session cleanup, and discovery without
importing the backend.

A non-first-party provider can be discovered only when
`INVARLOCK_ALLOW_THIRD_PARTY_PLUGINS` is enabled. Strict evidence execution
requires that switch to be false. Consequently, the public ABI supports
experimentation and conformance, but a third-party distribution does not become
an authorized strict-evidence provider merely by installing an entry point.

The execution transaction observes this switch before opening any provider and
rejects when it is enabled. It never records a disabled value merely because a
provider returned otherwise valid records. A deployment that adds a provider
to its authorized first-party set must change and test its own
authorization boundary; environment opt-in is deliberately insufficient.

## Provider conformance checklist

A provider is suitable for the strict path only when it:

1. declares and matches ABI `1` at module and instance level;
2. keeps discovery free of eager backend imports;
3. returns only closed typed capabilities and identities;
4. authenticates local artifact and support resources without following links;
5. runs offline in an observed digest-pinned container;
6. emits one schedule-ordered scoring record per input;
7. binds its receipt to the exact artifact, observation, settings, device, and
   outer image; and
8. closes the session on both success and failure.

## Related documentation

- [Public contracts](contracts.md) defines the provider-emitted document
  schemas and canonical-byte rules.
- [Environment variables](environment.md) lists caller-owned GGUF and
  TensorRT-LLM resources.
- [Python API](api-guide.md) identifies the provider ABI types exported through
  the stable facade.
- [Release verification](release-verification.md) explains package version and
  conformance checks.

## Hosted chat in workflow plans

The [hosted workflow collector](../user-guide/workflow-review.md#plan-a-hosted-deployment-offline)
uses `hosted_chat` with `chat-completions-v1` on the fixed `openai` and
`openrouter` endpoints. OpenRouter also accepts the
[serial function profile](../user-guide/workflow-review.md#use-native-functions-on-openrouter).
Collection
requires a separate permit for each hosted side and explicit network
access. It sends the visible chat history, including simulated tool
observations, and can incur charges. Preflight estimates input size
from request bytes plus a declared allowance. Only collection obtains
service-reported usage. See the [replay limits](contracts.md#hosted-workflow-deployments).

An OpenAI-compatible URL, even on localhost, remains a service. For a
custom endpoint, use [captured results](../user-guide/hosted-service-requalification.md)
or the [compatible judge profile](judge-measurements.md#openai-compatible-judge-services)
for ratings. Offline vLLM loads authenticated local artifacts directly.

## Offline vLLM text

`vllm_offline` accepts local safetensors, greedy text generation and one
visible CUDA device. It does not supply likelihoods. In the native provider
ABI, `profile` is the JSON-encoded model object from the
[workflow plan](contracts.md#workflow-plan-and-review). Match `seed`,
`batch_size`, `context_length` and `max_output_tokens` to the profile and
set `timeout_seconds`. Pin the immutable artifact revision, tree, tokenizer,
chat template, image, candidate wheel, backend version, precision and
device. The ABI takes pre-rendered prompts. Session collection renders
chat messages inside the worker.

For a deterministic native pack, pin `anchors.request_digest` in the
[trust profile](contracts.md#independent-trust-input-profile) when either
side uses `vllm_offline`. The [workflow review](../user-guide/workflow-review.md#approve-the-inputs)
uses its own approved plan, inventory and signer.

Workflow preflight checks the worker's artifact, tokenizer, backend, image, wheel
and precision before accepting rendered counts. Each FP8 weight requires
one scale tensor. Scale storage defaults to FP32. For a dynamic E4M3
block checkpoint with BF16 inverse scales, pin `settings.fp8_scale_dtype`
to `bf16`. The worker checks the inverse scale inventory, positive finite
values and grid geometry before loading the model. Each BF16 grid can
contain at most 8,388,608 elements. Declared block dimensions must be
positive. Per-tensor FP32 scales use a scalar or a one-element vector.
These storage checks cannot certify a device's execution path.

The vLLM worker requires offline Docker execution and a matching
`/candidate.sha256` wheel digest in the image. The workflow GPU worker
uses a private 4 GiB temporary filesystem for compiler caches that load
shared objects. General scratch space remains non-executable. The compiler
mount is absent from tokenizer preflight. The model stays read-only and
network access stays disabled.

The default native ABI side worker uses `python` and places the
`TRITON_CACHE_DIR` and `TORCHINDUCTOR_CACHE_DIR` caches under
non-executable `/tmp`. A backend that needs to load compiled
objects from those paths may fail. Check this route with its own authorized
canary before relying on it. A CPU tokenizer check cannot establish CUDA
compatibility, generation repeatability or memory fit.

For strict FP8 execution the worker sets `VLLM_DEEP_GEMM_WARMUP=skip`
before importing vLLM and checks the effective value. The pinned backend
must support this setting. A first request can still incur compilation
latency. Measure time to first admission and the longest request under
the planned deadline. The worker drains live requests before shutting down the
in-process vLLM V1 core, which releases distributed process groups.

For non-strict FP8 workflows using `continuous-v1`, set
`settings.deep_gemm_warmup` to `skip` to request the same preference.
The worker checks vLLM's effective `VLLM_DEEP_GEMM_WARMUP` during
preflight and before loading the model. An unavailable or mismatched
setting fails the check. Omitting the field leaves the non-strict
policy to the image and backend. This check cannot establish which
kernels run or how long compilation takes.

Set `settings.memory_fraction` for each deployment and judge separately.
The worker checks vLLM's effective `gpu_memory_utilization` against the
plan. This fraction budgets weights, runtime allocations and the KV cache.
Sampled device memory can exceed this target. With a fixed
fraction a smaller checkpoint may simply leave more space for cached
tokens. Check the backend's available cache capacity against the longest
active prompts plus their output reserves. Allow for block rounding,
temporary allocations and observed variation. Record the peak during
loading, long prompts and decoding before selecting a smaller device.

The profile reserves prompt plus output tokens per request. The native
provider ABI and batch workflows accept 1 to 64 requests within the
token budget. Strict generation uses one request, eager execution and
no prefix cache. Only non-strict `continuous-v1` workflows can request
65 to 512 slots. The [response frame limit](contracts.md#workflow-plan-and-review)
can reduce the number admitted together. Check cache block rounding
and per-request recurrent state on the target backend. Repeat controls
on the same device and image before relying on fresh outputs.

For workflow collection, set `settings.scheduler` to `continuous-v1` to use
a single vLLM V1 engine across successive requests. It must expose
`add_request`, `step`, `abort_request`, `has_unfinished_requests` and
final-only outputs. At generation startup the worker requires an explicit
null `speculative_config` from the running engine. An unobservable setting
or an active draft decoder stops the worker before its first request.
Tokenizer-only preflight cannot establish this runtime property.
Enabling prefix caching requires `TokensPrompt.cache_salt`.
The worker salts each session independently per process. Only matching
prefixes within that session are eligible for reuse. No cache survives a
restart. Recurrent-state reuse depends on backend and model support.
The native provider ABI keeps batch execution and requires a repository
digest. Omit `scheduler`, `engine_step_tokens`, `chunked_prefill`,
`deep_gemm_warmup`, `batch_invariant` and `token_evidence` there.

At continuous generation startup, the collector offers `admission-v1`
on the private pipe. If the worker acknowledges it, each request commits
to both the rendered prompt digest and its reported token count. The
worker checks both against the frozen token IDs before applying any
changes in that tick. A mismatch interrupts collection and leaves
uncommitted admissions unresolved. This avoids a second tokenization
of an active request on cancellation or timeout.

An older peer keeps the earlier message format. With an older worker,
the collector checks each aborted count again separately. A repeated
counting error can survive that check. The signed reply format and replay
rules are unchanged. The receipt alone does not identify the negotiated
pipe protocol. Qualify the collector and the worker image together. The
recipient still relies on worker observations for tokenization and execution.

For continuous workflows, `settings.engine_step_tokens` sets vLLM's
`max_num_batched_tokens`. The worker checks the effective value at
engine startup. The admission budget remains `batch_tokens` across all
active requests. A [separate step limit](../user-guide/workflow-review.md#set-a-separate-engine-step-limit)
does not guarantee higher throughput.

For steps smaller than `context`, `settings.chunked_prefill: true` requests
that vLLM process long prompts across multiple steps. Tokenizer preflight
records the request. At generation startup the worker requires both
`model_config.is_chunked_prefill_supported` and
`scheduler_config.enable_chunked_prefill` to be `true`. A missing or
disabled setting stops collection before the first request. Omitting
the option leaves the backend's existing scheduling behavior unchanged.

For continuous workflows, `settings.batch_invariant: true` requests
vLLM's batch invariance mode. Set `cache` and `strict` to `false` in
that profile. The worker sets `VLLM_BATCH_INVARIANT=1` before importing
vLLM and checks the effective flag during preflight and again after
engine startup. A conflicting environment or an unavailable requested
flag fails the check. A model or device can still lack a compatible
kernel and fail at startup. Keep that failure with the run.

When requested, the provider receipt records the effective flag. Even
with isolated session state, different batch shapes can change numerical
results. [Compare fresh generations](../user-guide/workflow-review.md#test-batch-invariance)
and report agreement or differences for the cases, device and schedules
tested. A match cannot guarantee identical future outputs.

For `continuous-v1`, set `settings.token_evidence` to `sha256-v1` to
record [output token digests and admissions](contracts.md#token-evidence).
This works with or without `batch_invariant`. The receipt must confirm
the requested token evidence mode. The worker hashes the IDs it receives
from the engine before handing the reply to the collector. Re-encoding
the answer text can give different IDs or omit a stop token.

See the [offline recipe](https://github.com/invarlock/invarlock/tree/main/examples/workflow_review)
for image preparation and qualification limits.

# Environment variables

> **Reference**
>
> **Surface:** Environment variables for the CLI, OCI launcher, providers and
> security controls.
>
> **Stability:** Only documented operator inputs are public. Test and internal
> variables are private.
>
> **Use this page when:** Configuring keys, trust anchors, runtime images,
> devices or provider resources.

InvarLock keeps environment configuration narrow. Comparison intent belongs in
`request.yaml`. Environment variables are alternatives for command options that
supply secrets, independent verification anchors, OCI launch choices, and
caller-owned provider resources.

An explicit command option wins over its environment alternative. Empty values
do not satisfy required paths, digests, fingerprints, or identities.

Run-mode `evaluate --runtime-profile FILE` also accepts explicit host resource
settings. In profile mode, explicit CLI values take precedence over profile
values, then environment values and defaults. Per-side resolution is detailed
in [Runtime profiles](cli.md#reusable-runtime-profiles). There is no profile
environment variable or automatic discovery. Use `--preflight` to inspect the
effective settings and their origins. Profiles cannot supply signing keys,
verification anchors or scorer authorization; import requests reject them.

## Transaction inputs

| Variable | Command | Meaning |
| --- | --- | --- |
| `INVARLOCK_SIGNING_KEY` | `evaluate` | Ed25519 evidence-signing private-key path |
| `INVARLOCK_POLICY` | `verify` | Independently sourced policy file |
| `INVARLOCK_EXPECTED_BASELINE_ARTIFACT` | `verify` | Approved baseline artifact-identity `sha256:...` digest |
| `INVARLOCK_EXPECTED_SUBJECT_ARTIFACT` | `verify` | Approved subject artifact-identity `sha256:...` digest |
| `INVARLOCK_EXPECTED_SCHEDULE` | `verify` | Approved canonical schedule `sha256:...` digest |
| `INVARLOCK_EXPECTED_BASELINE_RUNTIME` | `verify` | Expected baseline `sha256:...` runtime-image digest |
| `INVARLOCK_EXPECTED_SUBJECT_RUNTIME` | `verify` | Expected subject `sha256:...` runtime-image digest |
| `INVARLOCK_EXPECTED_BASELINE_RUN` | `verify` | Approved complete baseline run digest for captured evidence |
| `INVARLOCK_EXPECTED_SUBJECT_RUN` | `verify` | Approved complete subject run digest for captured evidence |
| `INVARLOCK_EXPECTED_SIGNER` | `verify` | Expected Ed25519 evidence-signer fingerprint |
| `INVARLOCK_EXPECTED_REQUEST_DIGEST` | `verify` | Approved normalized-request digest. Required for captured evidence and when either native side uses `llama_cpp` or `vllm_offline` |
| `INVARLOCK_VERIFIER_SIGNING_KEY` | `verify` | Ed25519 verifier private-key path |
| `INVARLOCK_VERIFIER_IDENTITY` | `verify` | Stable verifier identity included in the receipt |

Captured `evaluate --unsigned` ignores the signing-key environment alternative
and rejects an explicit signing key. Captured verification uses run/request pins;
native artifact, schedule, and runtime anchors cannot be mixed with them.
`verify --trust-profile` uses only its own policy, anchors, and verifier inputs;
environment values do not override the profile.

The receipt destination intentionally has no environment alternative. It must
be an explicit new path outside the immutable evidence pack.

Variables contain key paths, not private-key bytes. Keep the evidence-signing
key in a separate, caller-controlled location. For host-launched workers, the key stays on the host. The host validates
both side results, signs the evidence and publishes the pack. The
[inline local judge](judge-measurements.md#native-local-judge-collection)
uses a different arrangement. Its signing key is available inside the
already running container.

## Optional host JSON encoder

`INVARLOCK_NATIVE_CANONICAL` selects how the host produces canonical evidence
bytes. Leave it unset or set it to `0` for the standard Python implementation.
Set it to `1` before starting the process to request the separately built
[native encoder](https://github.com/invarlock/invarlock/tree/main/runtime/native-canonical).
Install it from a trusted build for the same Python interpreter and platform.
The core wheel requires no compiler. The evaluator and the recipient choose
their settings independently. Evidence cannot request the extension.

An invalid selection, missing extension or incompatible startup probe stops
the requested operation. The encoder can return individual values to the
standard implementation, for example a deeply nested structure or a large
integer. The JSON parser, canonical byte requirements, signatures, size limits
and policy remain the same. This setting does not control model generation.

## Host OCI worker launch

When the host CLI receives a valid `execution.mode: run` request, it
launches a worker for each side in Docker or Podman, except for the inline
local judge described above. These variables mirror the `evaluate` options.

| Variable | Default | Meaning |
| --- | --- | --- |
| `INVARLOCK_RUNTIME_IMAGE` | None | Local OCI reference; use `repository@sha256:...` or an exact `sha256:...` image identity |
| `INVARLOCK_RUNTIME_IMAGE_DIGEST` | Embedded image digest when present | Pinned lowercase `sha256:...` runtime-image identity |
| `INVARLOCK_BASELINE_RUNTIME_IMAGE` | Common image | Baseline image override |
| `INVARLOCK_BASELINE_RUNTIME_IMAGE_DIGEST` | Common digest, otherwise embedded | Baseline image-digest override |
| `INVARLOCK_SUBJECT_RUNTIME_IMAGE` | Common image | Subject image override |
| `INVARLOCK_SUBJECT_RUNTIME_IMAGE_DIGEST` | Common digest, otherwise embedded | Subject image-digest override |
| `INVARLOCK_CONTAINER_ENGINE` | `docker` | Closed engine selection: `docker` or `podman` |
| `INVARLOCK_RUNTIME_DEVICE` | `cpu` | Shared device: `cpu`, `cuda`, or `cuda:<index>` |
| `INVARLOCK_BASELINE_RUNTIME_DEVICE` | Shared device | Optional baseline override |
| `INVARLOCK_SUBJECT_RUNTIME_DEVICE` | Shared device | Optional subject override |
| `INVARLOCK_RUNTIME_ENTRYPOINT` | `auto` | Shared entrypoint profile: `auto`, `python`, or `nvidia` |
| `INVARLOCK_BASELINE_RUNTIME_ENTRYPOINT` | Shared profile | Optional baseline entrypoint override |
| `INVARLOCK_SUBJECT_RUNTIME_ENTRYPOINT` | Shared profile | Optional subject entrypoint override |
| `INVARLOCK_RUNTIME_CPUS` | `4` | Per worker, greater than zero and at most 4,096 CPUs, with up to three decimal places |
| `INVARLOCK_RUNTIME_MEMORY_MIB` | `65536` | Per worker, an integer from 128 through 4,194,304 MiB |
| `INVARLOCK_RUNTIME_USER` | `65532:65532` | Numeric `UID:GID` with each value from 1 through 4,294,967,294 |

An embedded digest must match any explicit digest for that image. For a
local build, use the same full `sha256:...` image ID for both values.
A tag requires a separate **repository manifest digest**. The selected
engine must list that repository and digest for the local image. A local
configuration ID cannot pin a tag.

Each side image must already exist locally. The launcher uses `--pull=never`,
disables networking, sets a read-only container root, drops capabilities,
enables `no-new-privileges`, bounds process count, and provides a temporary
filesystem. It also applies caller-owned CPU and memory ceilings and a numeric
non-root identity. The prepared job and schedule, side artifact, and side support
resources are mounted read-only. Each worker receives its own writable output
directory and cannot read the other side's artifact. The host validates the
closed side results before it computes, signs, or publishes evidence.

The submitted request cannot set these host controls. Its validated provider
`timeout_seconds` and authenticated schedule length determine a finite outer
worker deadline, capped at 24 hours. Timeout cleanup addresses the exact
engine-issued container ID before terminating the attached engine process.

`cuda` exposes all available GPUs to the selected side worker. An indexed
selection such as `cuda:1` exposes that host GPU as `cuda` inside that worker.
CPU/CPU and distinct explicit CUDA indexes may run in parallel. Generic CUDA,
the same explicit CUDA index, and CPU/CUDA pairs run sequentially. These rules
control worker scheduling; the authenticated schedule and record IDs establish
the measurement pairing.

The `auto` entrypoint selects the NVIDIA entrypoint profile for TensorRT-LLM
and the Python profile for the other first-party providers. Image, digest,
device, and entrypoint defaults are resolved independently for baseline and
subject after applying their per-side overrides.

Image-digest agreement identifies declared image bytes. It is not execution
attestation and does not prove which physical host executed them.

## Canonical Hugging Face runtime images

The repository has distinct CPU and CUDA image definitions. They are not
interchangeable. All build targets require the authenticated source commit,
bundle path, and bundle digest described in the
[runtime-provider guide](../user-guide/runtime-providers.md#build-or-obtain-the-runtime-image):

| Runtime | Definition | Build | Smoke check |
| --- | --- | --- | --- |
| CPU | `runtime/Dockerfile` | `make runtime-image` | `make runtime-smoke` |
| x86_64 CUDA 12.6 | `runtime/Dockerfile.cuda` | `make runtime-image-cuda` | `make runtime-smoke-cuda` |
| x86_64 CUDA 12.9 | `runtime/Dockerfile.cuda` | `make runtime-image-cuda129` | `make runtime-smoke-cuda129` |

`--runtime-device cuda` and the matching environment variables expose a GPU to
the selected worker. They do not install CUDA-enabled PyTorch in an image.
Select an image built from `runtime/Dockerfile.cuda` for CUDA Hugging Face
evaluation. Run the matching smoke check on the intended NVIDIA host
before relying on that image and device.

## Example run environment

```bash
export INVARLOCK_RUNTIME_IMAGE='registry.example/invarlock-runtime-cuda@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
export INVARLOCK_RUNTIME_IMAGE_DIGEST='sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
export INVARLOCK_CONTAINER_ENGINE=docker
export INVARLOCK_RUNTIME_DEVICE=cuda
export INVARLOCK_SIGNING_KEY=keys/evidence-signer.pem

invarlock evaluate release-check/request.yaml
```

Replace the illustrative digest with the exact local CUDA image identity. Keep
the signing-key path in a caller-controlled location; the host validates it
during preflight and uses it to sign the validated evidence bundle.

Equivalent explicit options are often clearer for one-off runs:

```bash
invarlock evaluate release-check/request.yaml \
  --signing-key keys/evidence-signer.pem \
  --runtime-image registry.example/invarlock-runtime-cuda@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa \
  --runtime-image-digest sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa \
  --container-engine docker \
  --runtime-device cuda
```

Import requests do not launch OCI workers and do not require these image,
engine, device, or entrypoint inputs.

## Optional provider resources

The GGUF (`llama_cpp`) provider requires all three values together:

| Variable | Meaning |
| --- | --- |
| `INVARLOCK_GGUF_RESOURCE_ROOT` | Caller-owned absolute root containing artifact and support files |
| `INVARLOCK_GGUF_BACKEND_EXECUTABLE` | Safe relative `backend_executable` resource beneath that root |
| `INVARLOCK_GGUF_BACKEND_SOURCE` | Safe relative `backend_source` resource beneath that root |

The TensorRT-LLM provider requires both values together:

| Variable | Meaning |
| --- | --- |
| `INVARLOCK_TENSORRT_LLM_RESOURCE_ROOT` | Caller-owned absolute root containing the engine and tokenizer contract |
| `INVARLOCK_TENSORRT_LLM_TOKENIZER_CONTRACT` | Safe relative tokenizer-contract resource beneath that root |

The Hugging Face vision-text provider requires both values together:

| Variable | Meaning |
| --- | --- |
| `INVARLOCK_HF_VISION_TEXT_RESOURCE_ROOT` | Caller-owned absolute root containing both artifacts and image content |
| `INVARLOCK_HF_VISION_TEXT_CONTENT_STORE` | Safe relative image-content directory beneath that root |

Resource roots must be absolute non-symbolic directories. Support values must
be portable relative paths beneath the root. Missing members, extra partial
configuration, path escape, and symbolic-link transitions fail closed.

The primary artifact path remains in `request.yaml`. Executable, source, and
tokenizer-support resources remain caller-controlled when they are provider
inputs. The TensorRT-LLM runner is instead installed in and authenticated from
the selected runtime image; a submitted request cannot replace it.

## Hosted workflow collection

Leave network access disabled for `hosted_chat` preflight, verification,
receipt signing and reporting. These operations need no service key.
Only an explicitly approved [hosted collection stage](cli.md#hosted-workflow-collection)
can send model inputs to a service and incur charges. It requires a
separate `--workflow-service FILE` permit for the selected side and the
following inputs in the collection process.

| Variable | Requirement |
| --- | --- |
| `INVARLOCK_ALLOW_NETWORK=1` | The literal value `1` and an active policy allowing network access. Other truthy values fail the hosted collector's check. |
| `OPENAI_API_KEY` | Required for `settings.service` set to `openai` |
| `OPENROUTER_API_KEY` | Required for `settings.service` set to `openrouter` |

Scope the network opt-in and the selected credential to that invocation.
Keep credentials out of the plan, permit and evidence. The judge opt-in
`INVARLOCK_ALLOW_JUDGE_NETWORK` cannot authorize a hosted deployment.
See [authorize one hosted side](../user-guide/workflow-review.md#authorize-one-hosted-side)
for request limits and recovery after an uncertain call.

## Optional judge collection

The installed Inspect judge collector has a separate, explicitly budgeted hosted
collection boundary. Native model workers remain offline.

| Variable | Behavior |
| --- | --- |
| `INVARLOCK_ALLOW_JUDGE_NETWORK=1` | Allows network only in the configured judge lifecycle; native capture and other tasks retain the default guard |
| `OPENAI_API_KEY` | Credential selected by an `openai/...` grader |
| `ANTHROPIC_API_KEY` | Credential selected by an `anthropic/...` grader |
| `GOOGLE_API_KEY`, `GEMINI_API_KEY` | Credential aliases selected by a `google/...` grader; `GOOGLE_API_KEY` takes precedence when both are present |
| `OPENROUTER_API_KEY` | Credential selected by an `openrouter/...` grader |
| Provider base-URL variables | Presence is rejected, including an empty value; configured collection uses the provider's official endpoint |
| Provider alternate-auth variables | OpenAI safety identifiers, Anthropic auth tokens, and Google Vertex/ADC controls are rejected for this key-only collection path |

The grader prefix selects exactly one credential; judge code does not assume an
OpenAI key. Credentials are never retained in requests or evidence. Collection
reads `INVARLOCK_ALLOW_JUDGE_NETWORK` only from the process environment, accepting
`1`, `true`, `yes`, or `on`. It grants a temporary context-local permission during
judge initialization, collection and cleanup; it does not remove the global
socket guard or change strict native execution switches. Request fields and
credential mappings cannot grant this permission. Collection
preflight checks credential and endpoint configuration and the pinned optional
dependencies without making calls. The network opt-in is required for collection,
not for offline preflight. Offline retained-measurement import, verification and reporting
need neither credentials nor these SDKs. See
[judge measurements](judge-measurements.md#frozen-answer-requests-and-preflight)
for the configuration and reservation limits.

Other collector profiles have different inputs.
`INVARLOCK_JUDGE_RUNTIME_DEVICE` selects the native local judge device, falling
back to `INVARLOCK_RUNTIME_DEVICE`; it does not change either answer model's
device. The OpenAI-compatible service profile reads
`INVARLOCK_OPENAI_COMPATIBLE_API_KEY` only for `authentication: bearer_env` and
also requires the scoped network opt-in for actual collection. Neither profile
requires the Inspect SDK extra. See [local judges](judge-measurements.md#native-local-judge-collection)
and [compatible services](judge-measurements.md#openai-compatible-judge-services).

## Client review PDF export

`INVARLOCK_REPORT_BROWSER_EXECUTABLE` optionally selects the installed browser
for [PDF delivery](../user-guide/client-handoff.md). The exporter still needs
the Playwright module. Rendering a PDF does not verify evidence.

## Security switches

These variables are false unless set to `1`, `true`, `yes`, or `on`:

| Variable | Effect outside the strict run path |
| --- | --- |
| `INVARLOCK_ALLOW_NETWORK` | Removes the root CLI outbound-socket guard |
| `INVARLOCK_ALLOW_REMOTE_CODE` | Records permission for remote code in runtime provenance |
| `INVARLOCK_ALLOW_THIRD_PARTY_PLUGINS` | Permits discovery of non-first-party runtime entry points |
| `INVARLOCK_ALLOW_INSTALLED_SCORERS` | Equivalent to `--allow-installed-scorers`; authorizes host-side loading of the exact scorer bound by a request and policy |

The strict run path explicitly disables network, remote code, and third-party
runtime discovery inside each side worker. An installed scorer instead runs in
the host evaluation or verification process after provider facts are
authenticated. Authorize it only after reviewing the exact descriptor and
package identity pinned by the request and policy. Independent verification
must make its own authorization decision.

## Validation and failure behavior

| Problem | Transaction behavior |
| --- | --- |
| Missing required command option and environment alternative | Command rejects before completion |
| Key path is missing, symbolic, or not a regular file | Transaction rejects before key content is loaded |
| Runtime image lacks a pinned digest, is unavailable or disagrees with its digest | OCI launch rejects |
| Container engine is unavailable or not `docker`/`podman` | OCI launch rejects |
| Invalid or conflicting device selection | OCI launch rejects |
| Partial GGUF, TensorRT-LLM, or vision-text resource group | Runtime construction rejects |
| Support path escapes its root or crosses a link | No-follow resource validation rejects |
| Provider does not support the request metric | Request loading rejects |

## Operational guidance

- Prefer explicit options for one-off invocations and narrowly scoped
  environment variables in automation.
- Keep private-key bytes out of environment variables.
- Keep artifact, schedule, runtime, signer, and policy anchors outside the
  submitted bundle and source them through a separate trusted path.
- Keep dataset mapping, policy, built-in metric or scorer binding, and provider settings in the
  authenticated request, not environment variables.
- Record the exact image digest and engine/device selection with the comparison
  record; do not infer them from a mutable shell profile later.

Variables used only by repository tests, image builds, or provider runner
internals are not part of this public inventory. Treat this page and
`invarlock COMMAND --help` as the supported operator surface.

## Related documentation

- [Command-line interface](cli.md) lists the matching command options.
- [Write an evaluation request](../user-guide/evaluation-request.md) separates comparison
  intent from host authority.
- [Runtime providers](runtime-providers.md) defines provider-specific identity
  and resource requirements.
- [Evaluation lifecycle and failures](lifecycle.md) describes validation and publication
  boundaries.

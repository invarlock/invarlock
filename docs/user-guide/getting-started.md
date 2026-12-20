# Compare two local Hugging Face models

> **User guide**
>
> **Outcome:** Compare two checkpoints, sign the evidence and verify the
> result independently.
>
> **Audience:** Engineers running a model comparison or adding it to a release
> workflow.
>
> **Prerequisites:** Python 3.12+, Docker or Podman, a local InvarLock runtime
> image pinned by digest, two local SafeTensors snapshots, a pinned JSONL
> dataset and separate Ed25519 evidence and verifier keys.

Run both models on the same cases and check whether prediction loss stays
within your chosen limit. This tutorial runs inference in a container.

**Want to start without a model?** The [CPU quickstart](https://github.com/invarlock/invarlock/tree/main/examples/quickstart)
verifies a saved comparison and produces a signed receipt and an HTML report.
If you have per-case outputs, [import existing results](captured-results.md).
If someone sent you a signed pack, [verify their evidence](evidence-and-verification.md).

This example uses `normalized_nll_per_utf8_byte`. To compare exact answers,
use `exact_match`. For a rubric, [configure a judge](evaluation-request.md#judge)
or [use frozen answers](../reference/judge-measurements.md#frozen-answer-requests-and-preflight).
For a hosted endpoint, [capture fresh responses](hosted-service-requalification.md#capture-new-service-responses)
with your own harness.

Use [matching wheels and examples](#matching-wheels-and-examples) throughout.
If you have complete provider sidecars from a controlled run, skip inference
and follow the [offline import example](#try-an-offline-import).

## 1. Install the host CLI

```bash
python -m pip install invarlock
invarlock --version
invarlock evaluate --help
```

The core includes the HF provider. Model execution dependencies are supplied by
the runtime image, including the source-derived hardened Accelerate wheel.
For host-side model preparation from a source checkout, use the
[repository runtime setup](runtime-providers.md#hugging-face-transformers).

Build or obtain the runtime image from the same release you intend to run. It
must be available locally under a digest-bearing reference or exact image ID.
The host launcher uses `--pull=never`, so evaluation never substitutes an image
download for caller-controlled preparation.

For a source checkout, first create and authenticate the exact Git source archive using the
[runtime-image procedure](runtime-providers.md#build-or-obtain-the-runtime-image).
Pass its commit, path and digest to the build target for your worker device.

| Device | Dockerfile | Build and smoke |
| --- | --- | --- |
| CPU, including the matching Apple Silicon closure | `runtime/Dockerfile` | `make runtime-image && make runtime-smoke` |
| x86_64 NVIDIA CUDA 12.6 | `runtime/Dockerfile.cuda` | `make runtime-image-cuda && make runtime-smoke-cuda` |
| x86_64 NVIDIA CUDA 12.9 | `runtime/Dockerfile.cuda` | `make runtime-image-cuda129 && make runtime-smoke-cuda129` |

The CUDA device flag only exposes a GPU to a CUDA-capable image. It does not
add CUDA libraries to the CPU image.

For a complete journey that compares a pinned Qwen3.5-0.8B checkpoint with an
explicit behavioral derivative and derives all verifier inputs independently,
run the checked-in
[Hugging Face example](https://github.com/invarlock/invarlock/tree/main/examples/integrations/hf-transformers).
The remaining sections
explain the same transaction field by field for a real release workspace.

Record the full `sha256:...` identity from the selected engine. Another
operator cannot fetch an image by its local ID. Use a pinned repository
manifest reference when the run must be reproduced elsewhere.

## 2. Prepare the request workspace

Use a new directory for one comparison:

```text
release-check/
├── request.yaml
├── artifacts/
│   ├── baseline/                 # local HF SafeTensors snapshot
│   └── subject/                  # candidate snapshot
├── inputs/
│   └── release-regression.jsonl
└── policy/
    └── acceptance.json
```

The evidence destination declared in `request.yaml` is created beneath this
directory by the host transaction. Keep the evidence-signing private key
outside the tree. It remains host-only and is never mounted into a model worker.

### Pin the evaluation source

Each selected JSONL line must be a JSON object. For example:

```jsonl
{"case_id":"release/001","prompt":"Return the capital of France.","expected":"Paris"}
{"case_id":"release/002","prompt":"Complete: 2 + 2 =","expected":"4"}
```

Hash the exact file bytes:

```bash
python -c 'import hashlib, pathlib; print(hashlib.sha256(pathlib.Path("release-check/inputs/release-regression.jsonl").read_bytes()).hexdigest())'
```

Do not sort, serialize again, or edit the file after recording the digest. Run mode
preserves source order, maps the declared top-level fields, and constructs
canonical `invarlock/runtime-behavioral-schedule-v1` bytes. If `id_field` is
omitted, IDs are deterministically generated as `record/00000000`,
`record/00000001`, and so on. Stable source IDs are preferable for review.

### Pin both Hugging Face snapshots<span id="pin-both-hf-snapshots"></span>

Derive `checkpoint_tree_sha256` and `tokenizer_metadata_sha256` from each exact
local snapshot with the public helpers shown in
[Configure runtime providers](runtime-providers.md#hugging-face-transformers). The tree
digest rejects links, special files, and changes during traversal. The
tokenizer digest binds the tokenizer contract used to interpret target text.

Normalized NLL remains comparable across authenticated tokenizer contracts
because the target loss is normalized by expected-output UTF-8 bytes. When the
two tokenizer digests match and each pair also has the same positive target
token count, the report can add a verifier-derived token-weighted perplexity
ratio as a likelihood interpretation.

### Write a one-metric policy

This example permits a normalized expected-continuation NLL ratio up to `1.05`:

```json
{"resolved_policy":{"metrics":{"normalized_nll_per_utf8_byte":{"ratio_max":1.05}}}}
```

The interval’s upper bound must be at most `1.05`. A point ratio of `1.02`
with an upper bound of `1.07` fails this example policy. See
[Set the schedule and policy](schedule-and-policy.md) before selecting a production
threshold.

## 3. Write the run request

Replace every illustrative digest with the value derived from the exact input.
Use the full lowercase hex digest for the dataset. HF settings accept
that form or a `sha256:` prefix. Runtime-image identities require the prefix.
Quote revision IDs to preserve leading zeros.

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
  policy: policy/acceptance.json
  task: text_causal
  metric: normalized_nll_per_utf8_byte
execution:
  mode: run
output:
  evidence: evidence/release-001
```

The request contains comparison intent, not host authorization. It cannot
select an OCI engine, grant network access, name arbitrary executables, or
embed private-key bytes.

## 4. Evaluate through OCI

Run the command below from the directory containing `release-check/`.
The example uses two CUDA devices and separate images. For one CPU image,
replace the four image options with `--runtime-image sha256:IMAGE_ID`
and `--runtime-image-digest sha256:IMAGE_ID` using the same full local ID.
Omit both device options to use the CPU default.

```bash
invarlock evaluate release-check/request.yaml \
  --signing-key evidence-signer.pem \
  --baseline-runtime-image registry.example/invarlock-runtime-cuda@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa \
  --baseline-runtime-image-digest sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa \
  --subject-runtime-image registry.example/invarlock-runtime-cuda@sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd \
  --subject-runtime-image-digest sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd \
  --container-engine docker \
  --baseline-runtime-device cuda:0 \
  --subject-runtime-device cuda:1
```

Run `evaluate` with `--preflight --json` to inspect the setup before
either worker starts. Preflight checks the request, referenced inputs,
schedule, policy, runtime capabilities, signing key, output destination,
OCI engine and both pinned local images. It starts no container and writes
no evidence.

Once you are ready to run the models, remove `--preflight`. The command
repeats these checks before starting the workers.

For repeated run requests, put the image, device and
resource settings in an explicit
[runtime profile](../reference/cli.md#reusable-runtime-profiles), then use:

```bash
invarlock evaluate release-check/request.yaml \
  --signing-key evidence-signer.pem \
  --runtime-profile runtime.json --preflight
```

Create `runtime.json` using that reference and your actual pinned images before
running this command. Preflight text output shows the effective settings and
where they came from. Explicit CLI overrides take precedence over profile
values. The profile does not contain signing keys or acceptance policy and is
not accepted for import requests. Remove `--preflight` to execute the same
resolved setup.

Use `--container-engine podman` when appropriate. Device values are `cpu`,
`cuda`, or `cuda:<index>`. Shared `--runtime-image`,
`--runtime-image-digest`, `--runtime-device`, and `--runtime-entrypoint`
options provide defaults for both sides. Per-side options override those
defaults. Workers that share a generic or identical CUDA device run
sequentially; explicitly different CUDA indexes can run in parallel.

When invoked from the host, `evaluate` authenticates the source and prepares
the canonical schedule, then launches a constrained worker for each side. Each
worker receives only its artifact and support resources read-only, an isolated
writable output directory, a read-only container root, and the selected
CPU/CUDA resources. Networking is disabled and capabilities are dropped. The
host validates both outputs, atomically publishes
`release-check/evidence/release-001`, and signs the bundle with its host-only
key.

A successful publication exits `0`, prints `Evidence created`, and shows the
recorded policy result and evidence directory. A policy failure can still be
published successfully; use independent `verify` to gate acceptance. The bundle
contains the prepared canonical schedule, both provider observations, paired
records, the comparison report, runtime bindings, checksums, manifest, and
evidence signature.

## 5. Verify with independent anchors

The verifier must obtain these values through its own trusted channel:

- the exact policy file;
- expected baseline and subject artifact-identity digests;
- the expected canonical schedule digest;
- expected baseline and subject runtime-image digests;
- expected evidence-signer fingerprint;
- expected normalized-request digest when either side uses `llama_cpp`;
- its verifier identity and private key.

```bash
invarlock verify release-check/evidence/release-001/ \
  --policy release-check/policy/acceptance.json \
  --expected-baseline-artifact sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc \
  --expected-subject-artifact sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee \
  --expected-schedule sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff \
  --expected-baseline-runtime sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa \
  --expected-subject-runtime sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd \
  --expected-signer sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb \
  --receipt release-check/verification.receipt.json \
  --verifier-signing-key verifier.pem \
  --verifier-identity release-verifier \
  --json
```

Acceptance requires exit status `0`, `ok: true`, `integrity_ok: true`, a
passing policy verdict, the expected signer authenticity, and a valid signed
receipt. An integrity-valid policy rejection may still produce a signed
rejection receipt and then exit nonzero.

## 6. Render the report

```bash
invarlock report release-check/evidence/release-001/
invarlock report release-check/evidence/release-001/ \
  --html release-check/evidence.html \
  --explain
```

The terminal summary leads with the recorded policy result. Compare the
baseline and candidate scores, observed change and paired interval. Use
`--explain` for the full checks and evidence bindings, or expand the details
in `release-check/evidence.html`.
`report` checks the embedded evidence signature and bundle integrity before
rendering. Retain the signed receipt from step 5 as the independent verification
record.
Successful rendering exits `0` even when the recorded policy failed. Use
`--json` for a machine-readable rendering status and HTML path; do not parse
the terminal layout to decide acceptance.

## Interpret the result

Native exact-match and normalized-NLL `invarlock/comparison-report-v3` reports
record:

- a point estimate over all authenticated records;
- a paired Newcombe 95% interval plus regression/improvement counts and an
  exact McNemar probability for exact match, or the fixed 2,048-replicate
  `paired_percentile_bootstrap_sha256_v1` interval for normalized NLL;
- the selected policy limit; and
- optional record-count and interval-width qualification when the policy binds
  those coupled requirements;
- optional baseline and subject accuracy qualification for exact match when the
  policy binds `minimum_side_accuracy`; and
- a verdict controlled by the conservative interval bound and any configured
  sample and side-accuracy qualification.

For exact match, the lower bound must meet or exceed the percentage-point floor.
For byte-normalized NLL, the upper bound must be at or below the ratio ceiling. Its
interval resamples paired schedule positions, so each baseline observation
stays coupled to its subject observation.

Preflight can establish that the authenticated schedule meets a configured
minimum count, but interval width remains pending until execution. Strict
verification also preserves v2 reports without side-accuracy qualification and
v1 evidence with its original exact-match method.

Normalized NLL is teacher-forced expected-continuation likelihood regression,
not a general model-quality measure. A displayed token-weighted perplexity
ratio is derived interpretation only; it has no policy, interval, or verdict
authority.

The NLL interval describes sensitivity to paired resampling of the fixed
schedule. Broader claims require a sampling design and supporting evidence;
see [What the tested cases establish](../assurance/decision-semantics.md#what-the-tested-cases-establish).

## Try an offline import<span id="secondary-offline-import-smoke"></span>

The repository's
[`examples/`](https://github.com/invarlock/invarlock/tree/main/examples)
directory contains complete synthetic provider sidecars. It makes no network
calls and performs no model inference, but exercises the same evidence,
signature, interval, verifier, receipt, and rendering contracts:

```bash
cd examples
python generate_keys.py --output-dir .keys
invarlock evaluate request.yaml --signing-key .keys/evidence-signer.pem

EVIDENCE_SIGNER_FINGERPRINT="$(tr -d '\n' < .keys/evidence-signer.fingerprint)"
BASELINE_ARTIFACT_DIGEST="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["baseline_artifact"])')"
SUBJECT_ARTIFACT_DIGEST="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["subject_artifact"])')"
SCHEDULE_DIGEST="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["canonical_schedule"])')"
invarlock verify artifacts/evidence/ \
  --policy policy/acceptance.json \
  --expected-baseline-artifact "$BASELINE_ARTIFACT_DIGEST" \
  --expected-subject-artifact "$SUBJECT_ARTIFACT_DIGEST" \
  --expected-schedule "$SCHEDULE_DIGEST" \
  --expected-baseline-runtime sha256:1111111111111111111111111111111111111111111111111111111111111111 \
  --expected-subject-runtime sha256:2222222222222222222222222222222222222222222222222222222222222222 \
  --expected-signer "$EVIDENCE_SIGNER_FINGERPRINT" \
  --receipt verification.receipt.json \
  --verifier-signing-key .keys/verifier.pem \
  --verifier-identity local-example-verifier

invarlock report artifacts/evidence/ --html evidence.html --explain
```

Use this fixture to test key handling and artifact transport, not as evidence
that a runtime-backed model comparison works.

## Choose a workflow for a model change<span id="apply-the-transaction-to-a-release-change"></span>

The [model-change workflow guide](change-scenarios.md) maps fine-tuned, pruned,
quantized, GGUF, TensorRT-LLM, multimodal, harness, endpoint, and evidence
handoff inputs to the same transaction. The
[runnable examples](https://github.com/invarlock/invarlock/tree/main/examples)
execute the maintained Hugging Face, PEFT, TorchAO, GGUF/llama.cpp, LM
Evaluation Harness, and TensorRT-LLM journeys. A separate evidence-handoff
fixture exercises acceptance, policy rejection, and tamper rejection without a
model runtime. Artifact creation remains in the system that owns it.

## Recovery and next steps

Evidence, receipt, and HTML destinations are no-clobber. Do not repair a
published bundle in place. Retain a failed attempt when review policy requires
it, fix the source boundary, and use a new output name.

Choose the next step for your comparison.

- [Write an evaluation request](evaluation-request.md) to review each field.
- [Set the schedule and policy](schedule-and-policy.md) to choose cases
  and thresholds and interpret the interval.
- [Configure runtime providers](runtime-providers.md) to check artifact
  identities and qualify the runtime.
- [Verify evidence and receipts](evidence-and-verification.md) for an
  independent review.
- [Troubleshoot a comparison](troubleshooting.md) to recover after a failure.

## Matching wheels and examples

For a published wheel, follow the [quickstart](https://github.com/invarlock/invarlock/tree/main/examples/quickstart).
It reads the installed version with `importlib.metadata.version("invarlock")`
and downloads the GitHub archive for `v${INVARLOCK_VERSION}`. Stop if that
archive is unavailable. Using `main` or a different release can mix incompatible
examples and package code.

For a local build, use the exact checkout that produced the wheel. Its version
alone cannot identify the commit or local edits. Copy `examples/quickstart/run.py`
and `examples/acceptance-handoff/golden` to an empty directory outside the
checkout, clear `PYTHONPATH` and run with the wheel's interpreter.
`make install-smoke` automates the check, including captured evaluation and
recipient commands before optional backends are installed. Preserve the
original evidence if a check fails.

Use the core package to import saved ratings, verify the evidence and
render reports offline.

For new ratings, check the
[collection limits](../reference/judge-measurements.md#frozen-answer-requests-and-preflight)
first. Only Inspect-based collection needs the pinned SDKs. Install them
with `python -m pip install "invarlock[judge]"`. Local and OpenAI-compatible
collectors use their own runtime or service configuration.

## What each command writes<span id="what-each-command-owns"></span>

Use fresh output paths and keep the receipt outside the evidence directory.

1. `invarlock evaluate` signs the comparison, uncertainty interval, policy
   checks and verdict with the evidence key.
2. `invarlock verify` replays the comparison against independently approved
   artifacts, schedule, policy, runtimes and signer. The verifier signs the
   acceptance or rejection receipt with a separate key.
3. `invarlock report` displays the authenticated comparison in the terminal
   or writes an HTML report.

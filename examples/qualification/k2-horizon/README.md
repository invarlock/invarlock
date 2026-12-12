# K2 Horizon candidate campaign

This guide prepares a specific before-and-after checkpoint comparison for K2
Horizon models. It separates work you can do on a CPU from runtime preparation
and paid GPU capture, then shows how a recipient checks the captured results.

> **Outcome:** Prepare frozen comparisons, capture native responses, and verify
> signed captured results independently.
>
> **Audience:** ML engineers qualifying the declared K2 configurations.
>
> **Prerequisites:** The matching source checkout and candidate InvarLock wheel
> for CPU preparation; a reviewed, immutable runtime image and an approved
> compute budget before GPU execution.

**All five configurations still require qualification.** You can prepare the
protocol and test it with CPU fixtures. The [retained prompt studies](retained-results.md)
compared prompts on the same checkpoint. They cannot qualify a checkpoint
change or the runtime used to measure it.

The [earlier readiness record](runtime-readiness.json) describes a blocked
204-package resolution. The [maintained lock](../../../requirements/workflows/k2-campaign-py312.txt)
has 203 packages after [removing `orjson`](source-review.md). Inspect the
[exact image review](#finalize-the-exact-image)
for installed Python and OS findings. A clean lock scan alone cannot authorize
GPU use. Complete the image build, native import checks and security review
before provisioning GPU time.

This route uses SGLang's native K2 implementation to generate responses and
InvarLock's public evaluation interface to compare the captures. A signed result
authenticates the captured inputs, attributed measurements, and deterministic
scoring. It is not native InvarLock isolated-transaction evidence, proof of GPU
execution, or a general endorsement of a model's quality. The core provider's
remote-code restrictions remain unchanged.

## Choose your starting point

If you only want to learn captured evaluation, start with the CPU-only
[captured-results example](../../captured-results/README.md). Use this guide
when you intend to prepare or run the exact K2 checkpoint-pair protocol. To
inspect already completed prompt comparisons, use
[retained results](retained-results.md); those compare prompt variants on the
same checkpoint and are a different study.

Follow the stages in order. A file named `runtime-build.json` or a successful
command exit does not by itself mean the runtime is ready; inspect the recorded
status and the scope described at each stage.

| Stage | What you do | Output and meaning |
| --- | --- | --- |
| [CPU preparation](#cpu-preparation) | Generate a draft and run synthetic tests. | `draft-0.9b.json`; no model download or inference. |
| [Build the runtime](#build-the-candidate-runtime) | Authenticate build inputs, build an image and check native CPU imports. | An exact local image ID and probe results; no GPU qualification. |
| [Finalize the image](#finalize-the-exact-image) | Bind dependency findings and an attributed security decision to that image. | `runtime-build.json`; only `ready` permits the bounded GPU preflight. |
| [Materialize and freeze](#materialize-and-freeze-before-evaluation) | Download the pinned checkpoints, measure their bytes and freeze budgets. | Measured snapshots and `plan.json`; send the approved plan digest to the recipient. |
| [Capture](#native-preflight-and-decision-capture) | Run each role's preflight, then its decision cases. | Raw native responses and `capture.json`, including failures. |
| [Publish and verify](#publish-and-independently-verify) | Sign three cohort packs and replay them against independent inputs. | Evidence, reports, verification JSON and signed receipts; inspect each cohort decision. |

Commands use paths relative to the repository root. Use fresh output paths
throughout so a failed attempt remains available for inspection. The sections
below identify which steps download material, build containers or use GPUs.

## Frozen model pairs

The [catalog](catalog.json) contains immutable revisions and all 477 selected
file identities across the five pairs. Publisher-advertised file hashes are
inputs to verification, not measurements already made by InvarLock.

| Model | Baseline revision | Candidate revision | Tensor parallelism |
| --- | --- | --- | --- |
| `IFM/K2-Horizon-0.9B` | `92959a6834719d4fac3b8e3e080f48605c5cbe1f` | `02d0da0fefe5a2f8dc3db091cad29b15c9d8e4fa` | 1 |
| `IFM/K2-Horizon-3.7B` | `2cd32eff5bdcae05fea9cd665295e69c7d0d62fe` | `633f52ad28b17edeabd82afc61d2d13b4c59a561` | 1 |
| `IFM/K2-Horizon-7B` | `c0bab2cc96a6953d7fad4d828938c729ae8088b2` | `586b03f0fd1fbbf2f13eeafc33749e95ae34dd10` | 1 |
| `IFM/K2-Horizon-MoVA-36B-A4B` | `a37d42a0475d090feba15a69bef441f4b5caf43b` | `05cab0a4d7150c1c460a000b37ff40cc1af2feaa` | 2 |
| `IFM/K2-Horizon-32B` | `ac2f1a7b9fad9cf2d3815b3b5cc81501cf15dbb0` | `466db5f23c8a7c96b0b320b688612ee6f4446a35` | 2 |

The 7B label corresponds to approximately 9B total parameters in the published
metadata. The MoVA model stores approximately 37.4B parameters; its active
parameter label does not describe weight residency. The 32B pair compares
training stage 4 with the available Stage-1 release. Each pair's specific
change is recorded in the catalog.

The [model-card observations](model-card-observations.json) retain the license
fields at these exact revisions. The 0.9B candidate declares both `apache-2.0`
and `license_name: internal-only`, with a missing linked `LICENSE` file. The
five baseline revisions have no model-card license metadata. These facts need
clarification before commercial reference promotion; successful technical
qualification does not establish applicable model terms.

Materialization recomputes file hashes and logical BF16 tensor hashes, including
tensor names and shapes. Changing shard layout alone cannot satisfy the
required checkpoint change. A tensor-name or shape mismatch stops the campaign
for review instead of silently comparing a different architecture. Model
repository Python files are authenticated as artifact bytes; they are not
executed by this route.

## Protocol and limits

Each model has 576 original synthetic workflow cases: 192 routing decisions,
192 structured invoice extractions, and 192 integer arithmetic answers. Each
cohort contains 96 plain cases and 96 cases with irrelevant context. The stable IDs,
prompts, references, context labels, order, metric settings, and policy are
stored together in the generated plan. These cases qualify a workflow; they
are not a representative customer dataset or a general benchmark.

Routing uses literal match; extraction checks three declared JSON fields;
arithmetic uses zero-tolerance numeric comparison. All cohorts also record
request latency. Each overall result and context slice requires 96 usable
pairs, a candidate quality floor of 0.8, a maximum regression of 0.05, and a
95% interval no wider than 0.25. Latency permits at most a 5-second regression,
a 10-second interval width, and a 30-second candidate mean. Passing these
illustrative thresholds is not a production service-level commitment. Intervals
apply separately to each metric and slice; they do not provide a simultaneous
campaign-wide confidence guarantee or make these synthetic cases representative
of a customer population.

Generation fixes BF16, native `k2_horizon` reasoning parsing, low reasoning
effort, greedy sampling, seed 20260905, one request at a time, a 4096-token
context, and at most 512 generated tokens. Truncation, missing records, request
errors, and unsupported responses remain errors; they cannot become successful
answers through cleanup. Greedy sampling is not a claim of bitwise deterministic
GPU execution. Tool calling, FP8, alternative runtimes, expert parallelism
beyond 1, and maximum advertised context are outside this campaign.

The separate throughput preflight has 24 different cases. It retains its raw
responses and reports timing rather than quality decisions. A decision run
requires the matching completed preflight and a projected duration within the
frozen budget. A failed preflight requires a separately reviewed new plan;
retain the failed attempt and never change thresholds or select another pair
after observing a decision result.

## CPU preparation

Start with the matching source checkout and one built candidate wheel in
`dist/`. Follow the repository's
[development setup](../../../CONTRIBUTING.md#development-setup) for its build
environment. The commands below prepare the verified Hugging Face dependency
group for later downloads, then install that candidate wheel. Ensure the
`dist/invarlock-*.whl` pattern selects only the intended wheel:

```bash
python scripts/security/build_hardened_accelerate_wheel.py bootstrap
uv sync --locked --group ci --group hf
. .venv/bin/activate
python -m pip install --no-deps --force-reinstall dist/invarlock-*.whl
```

Run commands from this repository, with the installed candidate wheel available
to Python. Ordinary InvarLock onboarding remains GPU-free.

```bash
python -m examples.qualification.k2_campaign plan \
  --model 0.9b --output draft-0.9b.json

python -m pytest tests/examples/test_k2_campaign.py \
  tests/examples/test_k2_producer.py
```

The model selectors are `0.9b`, `3.7b`, `7b`, `mova-36b-a4b`, and `32b`.
The plan command neither downloads weights nor starts a container. Every
output path must be new. Inspect the draft's model revisions, cases, metric
settings and limits before continuing. A passing CPU test suite confirms the
planning and capture code's synthetic cases, not that any K2 model fits or runs.

## Build the candidate runtime

This stage needs Linux x86_64 container support, Docker, `curl`, GPG tools and
network access to acquire the pinned sources and dependency artifacts. It does
not run model inference. Keep all downloaded artifacts and the prepared context
for later image finalization.

The source helper authenticates the complete SGLang archive before extraction.
It removes the optional Outlines backend and the `orjson` dependency.
Selecting either excluded grammar operation raises an explicit error.
The restricted HTTP path uses a hash-pinned JSON helper. Review its
[scope and limitations](source-review.md#source-derivation-and-runtime-gate)
alongside the upstream and derived file hashes before relying on a build.

```bash
curl --fail --location --output sglang-source.tar.gz \
  https://codeload.github.com/sgl-project/sglang/tar.gz/392841f47cb7ef214601eeb528906a0abba02471
python -m examples.qualification.k2_runtime_source \
  --archive sglang-source.tar.gz --output runtime-source
```

Prepare the separate whole-release Expat input directory. The image preparation
command checks fixed archive, signature, and public-key hashes, then verifies
the exact upstream signing key in an isolated GPG directory with automatic
key retrieval and agent startup disabled:

```bash
mkdir expat-release
curl --fail --location --output expat-release/expat-2.8.4.tar.xz \
  https://github.com/libexpat/libexpat/releases/download/R_2_8_4/expat-2.8.4.tar.xz
curl --fail --location --output expat-release/expat-2.8.4.tar.xz.asc \
  https://github.com/libexpat/libexpat/releases/download/R_2_8_4/expat-2.8.4.tar.xz.asc
curl --fail --location --output expat-release/hartwork.gpg \
  https://github.com/hartwork.gpg
```

Resolve the Ubuntu packages using the exact base image and signed Ubuntu
repositories. The resolution container downloads packages but does not execute
models. Inspect the retained package versions, repository signatures, and
artifact hashes before accepting the resulting manifest identity. The index
helper uses `gpgv` and the public Ubuntu keyring pinned from that base, fetches
exact compressed indexes by their signed hashes, and retains them for replay.
Context preparation rechecks the signature-to-index-to-package chain for every
selected package; it rejects changed metadata or an unmatched artifact.

Before the build command, set `CORE_WHEEL` to the candidate wheel path,
`EXPECTED_CORE_WHEEL` to its independently approved SHA-256, and
`EXPECTED_OS_MANIFEST` to the reviewed package manifest's SHA-256. Both expected
hashes are lowercase hexadecimal without a `sha256:` prefix. The OS-resolution
steps below produce inputs for review, not an automatically approved hash.

```bash
mkdir runtime-apt
docker run --rm --platform linux/amd64 \
  --mount "type=bind,src=$PWD/runtime-apt,dst=/out" \
  --mount "type=bind,src=$PWD/examples/qualification/k2-horizon/runtime/resolve-os.sh,dst=/resolve-os.sh,readonly" \
  --mount "type=bind,src=$PWD/examples/qualification/k2-horizon/runtime/os-security-pins.txt,dst=/security-pins.txt,readonly" \
  nvidia/cuda@sha256:a85c9f5af049f0ab679c1669ae6fa8393022886739af7361e85bb96878e8cdd4 \
  bash /resolve-os.sh
python -m examples.qualification.k2_runtime_apt --bundle runtime-apt

python -m examples.qualification.k2_runtime_build \
  --archive sglang-source.tar.gz --core-wheel "$CORE_WHEEL" \
  --expected-core-wheel-sha256 "$EXPECTED_CORE_WHEEL" \
  --apt-bundle runtime-apt \
  --pip-wheel pip-26.2.2-py3-none-any.whl \
  --expat-bundle expat-release \
  --expected-apt-manifest-sha256 "$EXPECTED_OS_MANIFEST" \
  --output runtime-context
docker build --platform linux/amd64 --iidfile runtime-image-id.txt \
  --tag k2-candidate:reviewed runtime-context
docker run --rm --platform linux/amd64 --network none --read-only \
  --tmpfs /tmp:rw,nosuid,nodev,exec,size=1g \
  --user 65532:65532 --env HOME=/tmp --env XDG_CACHE_HOME=/tmp/cache \
  --env HF_HOME=/tmp/huggingface \
  --cap-drop ALL --security-opt no-new-privileges \
  --cpus 2 --memory 8g --pids-limit 512 --entrypoint timeout \
  "$(cat runtime-image-id.txt)" --signal=TERM --kill-after=10s 360 \
  python /opt/campaign/native_probe.py > native-imports.json
```

Supply the separately downloaded `pip-26.2.2-py3-none-any.whl`; preparation
checks its exact maintained hash and lock membership. The image installs its
Ubuntu bundle and upgrades the initial pip from that wheel with network access
disabled. The first networked Python installation therefore uses the reviewed
pip version and permits only hashed wheels from
the maintained Linux x86_64/Python 3.12 lock. This includes pinned NVIDIA CUDA
Tile, FlashInfer CUDA kernel binaries and CUDA 13 JIT assets. Runtime execution has no network
access; bundled kernels must suffice. Rust extensions are disabled for this
Python HTTP route, and the FA3 selection uses the bundled kernel implementation.
After installing the runtime wheels, the image removes the three Ubuntu
pip/venv bootstrap packages offline and records the resulting OS inventory.
The active pip installation, compiler and headers, native dependencies, and
bootstrap provenance records remain available.

The maintained Ubuntu package selection omits GLib. The selected text-only
runtime has no installed native consumer of it; optional GUI and diffusion
dependencies are outside this campaign. Removing GLib passed the native CPU
probe with all Python versions and other OS packages unchanged. GPU startup
and generated kernels still require the separate preflight.

The signed Expat release is built offline into locally derived `libexpat1`
and `libexpat1-dev` packages at version `2.8.4-0invarlock1`. Both narrow and
wide shared libraries, static archives, headers, and development metadata are
replaced together. The image retains the source authentication, package
artifacts, build logs, and installed-file hashes. Verification checks package
metadata, actual payload bytes, both loaded libraries, and Python's Expat
version; it rejects leftover older shared libraries.

The fresh private `/tmp` filesystem allows execution for JIT-generated host
libraries while retaining `nosuid` and `nodev`. The image filesystem stays
read-only. The native probe compiles a fixed C function through the installed
Triton host compiler, loads the resulting library, and checks its return value.
The subprocess has a 60-second wall limit, a 30-second CPU limit, and a 16MB
file-size limit; this checks host compilation and loading, not GPU kernels.

The native probe also checks installed source identities, actual imports, server help,
dependency consistency, and rejection of the excluded grammar operation through
the upstream test context. CPU imports do not exercise GPU-conditional kernels. Its
result explicitly has no GPU qualification authority. Retain both Python and
OS vulnerability reports for the final image, including applicability decisions
and unresolved findings. A prepared context or successful build alone cannot
produce a ready runtime receipt.

### Finalize the exact image

The finalization command reconstructs the prepared inputs, checks the exact local Docker
image ID, observes the installed 203-package lock plus SGLang and InvarLock,
and runs the native CPU probe without network access, root privileges, or a
writable image filesystem. It creates a fresh output directory and never
replaces previous evidence. Start with the CPU observation:

```bash
python -m examples.qualification.k2_runtime_finalize \
  --context runtime-context --archive sglang-source.tar.gz \
  --image "$(cat runtime-image-id.txt)" --output runtime-observation
```

With no security review, this writes `runtime-observation/runtime-build.json`
with `status: blocked`, `cpu_checks: passed`, and `gpu_qualified: false`.
Malformed inputs or failed execution exit with status 2 and publish no receipt.
A completed blocked observation exits with status 0; check the receipt's status
before proceeding. CPU success does not authorize GPU execution.

Retain four JSON artifacts beside a security review: the raw Python scanner
report (`components` count and `findings` list), the exact image's raw Trivy OS
report, the source verification report, and an applicability assessment. The
source report must identify `source_commit`, `archive_sha256`, and
`source_derivation_manifest_sha256` from the verified inputs, with
`all_derived_hashes_verified: true` only after the corresponding inspection.
The Python scanner's component count is not authenticated inventory; the
finalization command separately compares every observed installed version with the lock.

The applicability artifact has format
`invarlock/k2-runtime-applicability-v1`, `image_digest`, `os_scan_sha256`,
`scope: offline_fixed_qualification`, and a `findings` list. Every raw OS row
must have a corresponding entry, retaining its `advisory`, `package`,
`installed_version`, and `scanner_severity`. Each entry also needs a concrete
`rationale` and `decision`: `unresolved`, `not_applicable`, or
`accepted_for_scope`. These are attributed review decisions, not scanner
suppressions or independent proof. Retain evidence supporting applicability;
missing a named executable does not establish that its shared library is absent.

After reviewing those artifacts, assemble their byte bindings without editing
the generated runtime receipt. This example records a blocked decision:

```python
import hashlib
import json
from pathlib import Path

root = Path("security-review")
inputs_path = Path("runtime-context/build-inputs.json")
inputs = json.loads(inputs_path.read_text())
applicability = json.loads((root / "applicability.json").read_text())
artifacts = {}
for kind in ("python", "os", "source", "applicability"):
    name = kind + ".json"
    artifacts[kind] = {
        "path": name,
        "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
    }
review = {
    "format": "invarlock/k2-runtime-security-review-v1",
    "image_digest": Path("runtime-image-id.txt").read_text().strip(),
    "build_inputs_sha256": hashlib.sha256(inputs_path.read_bytes()).hexdigest(),
    "requirements_sha256": inputs["input_sha256"]["requirements.txt"],
    "decision": "blocked",
    "reviewer": "Replace with the responsible reviewer",
    "rationale": "Replace with the remaining findings and required action",
    "unresolved_findings": sorted({
        row["advisory"] for row in applicability["findings"]
        if row["decision"] == "unresolved"
    }),
    "artifacts": artifacts,
}
with (root / "review.json").open("x") as stream:
    json.dump(review, stream, indent=2)
    stream.write("\n")
```

Run the same finalization command with `--review security-review/review.json` and a fresh
`--output runtime-finalized`. It checks every artifact's actual bytes and
retains the full raw findings, severities, and applicability decisions. A
review may be `blocked`, `rejected`, or
`accepted_for_bounded_gpu_preflight`; acceptance requires no unresolved
applicability rows, an empty unresolved list, and no Python findings. The
reviewer must support each scoped decision before selecting acceptance.
Only that last decision yields `status: ready`, limited to the separately
budgeted offline qualification. It does not approve public serving, establish
independent execution attestation, or qualify a GPU model. All receipts remain
unsigned local observations with an operator-attributed security review.

## Materialize and freeze before evaluation

After the runtime is ready and execution has an approved budget, provision a
Linux x86_64 host with two matching full H100 80GB HBM3 or H200 141GB GPUs,
verified NVLink connectivity, at least 320 GiB host RAM, 32 vCPUs, and 2TB free
NVMe space. Run checkpoint roles and model pairs sequentially. These host
resource figures are planning requirements; actual startup and bounded inference
must establish whether each model fits. Both GPU configurations remain
unqualified candidates.

The worker accepts only the exact device names `NVIDIA H100 80GB HBM3` with at
least 80,000 MiB per device or `NVIDIA H200` with at least 135,000 MiB per device.
All visible GPUs must have the same accepted name and report MIG mode `Disabled`;
unknown names, mixed devices, partitions, and insufficient GPU counts fail
preflight. The launcher limits container memory to 280 GiB and CPU use to 32
cores, retaining private 16 GiB executable JIT storage and 32 GiB shared memory.
These memory-backed files count toward the container memory limit. Network
isolation, a read-only image, and non-root execution remain enforced. Run the
launcher as a non-root operator with Docker access; UID 0 is rejected before
plan reads, output creation, or Docker calls. The container uses the operator's
UID and GID so generated files retain that ownership.

The worker requires the reviewed R580 branch at version 580.159.03 or later.
Request 580.178.04; the minimum follows
[NVIDIA's driver security bulletin](https://nvidia.custhelp.com/app/answers/detail/a_id/5821).
Newer driver branches require their own verified security minimum before being
accepted. The image's CUDA requirements, actual loaded host driver libraries,
and NVLink topology must also pass host preflight.

Download only the catalog's selected files into fresh, regular-file snapshots:

```bash
python -m examples.qualification.k2_campaign download \
  --model 0.9b --role baseline --output baseline-model
python -m examples.qualification.k2_campaign download \
  --model 0.9b --role candidate --output candidate-model
python -m examples.qualification.k2_campaign measure \
  --model 0.9b --role baseline --snapshot baseline-model \
  --output baseline-measurement.json
python -m examples.qualification.k2_campaign measure \
  --model 0.9b --role candidate --snapshot candidate-model \
  --output candidate-measurement.json
```

The finalization command writes `runtime-finalized/runtime-build.json` with format
`invarlock/k2-runtime-build-v1`, status `ready`, the exact SGLang source commit
and reviewed source-file hashes from the catalog, its Docker image ID, source
archive digest, complete dependency-inventory digest, and security-review
digest. Retain the exact local image ID reported by the engine; its image store
may report a configuration digest or a manifest digest. Do not replace that
recorded identity with another engine's local ID or a registry manifest digest.
Retain the image archive and any registry manifest relationship separately. The
image must contain the candidate
InvarLock wheel and both campaign modules plus the catalog under an importable
`examples.qualification` directory. The plan binds both modules' actual bytes, including the hardware policy and
container resource limits. A launcher change requires a newly prepared image and
fresh plan; historical receipts retain their original identities.

Do not fabricate a ready receipt. The reviewed runtime closure and executable
image are still required; see the build strategy in
[the source review](source-review.md).

Set the two budget variables to the separately approved per-role limits. A
campaign-wide spending ceiling and explicit stop time must also be agreed
before paid execution; this example does not infer them.

```bash
python -m examples.qualification.k2_campaign freeze \
  --model 0.9b --runtime-build runtime-finalized/runtime-build.json \
  --baseline-measurement baseline-measurement.json \
  --candidate-measurement candidate-measurement.json \
  --maximum-wall-seconds "$APPROVED_ROLE_SECONDS" \
  --maximum-output-tokens "$APPROVED_ROLE_TOKENS" \
  --output plan.json
```

Give the independent recipient the plan and its canonical digest before
decision runs. Keep signing keys outside all model, capture, and container
mounts. The signing key is used only by the later host-side publication step.

## Native preflight and decision capture

The capture worker starts a new network-disabled, read-only container using the
frozen image ID and read-only model and plan mounts. It checks actual model and
server configuration before and after requests, observes latency, retains
native JSON responses, and removes only its own named container after success
or timeout. It rechecks model bytes after the run. These are enforced capture worker
controls; the resulting external evidence still relies on the capture worker's
attributed observations.

For each role, run the preflight, inspect its resource estimate, then run the
decision capture only within the approved ceiling:

```bash
python -m examples.qualification.k2_producer run \
  --plan plan.json --role baseline --snapshot baseline-model \
  --phase preflight --output baseline-preflight
python -m examples.qualification.k2_producer run \
  --plan plan.json --role candidate --snapshot candidate-model \
  --phase preflight --output candidate-preflight

python -m examples.qualification.k2_producer run \
  --plan plan.json --role baseline --snapshot baseline-model \
  --phase decision --preflight baseline-preflight/capture.json \
  --output baseline-decision
python -m examples.qualification.k2_producer run \
  --plan plan.json --role candidate --snapshot candidate-model \
  --phase decision --preflight candidate-preflight/capture.json \
  --output candidate-decision
```

Each request has a timeout of at most 120 seconds. Wall-time and output-token
budgets stop further requests. Remaining scheduled records retain explicit
errors, producing insufficient evidence instead of a smaller selected sample.
The host terminates the container at the wall-time ceiling, including startup.
A hard timeout may leave only diagnostic logs; it never produces qualification.

## Publish and independently verify

Publish all three cohort decisions, including regressions and insufficient
evidence. Publication exit codes are 0 for pass, 1 for regression, 2 for an
input/runtime error, and 3 for insufficient evidence. Verification exits 0 when
evidence is valid, even when it records a regression or insufficient evidence;
its output retains each cohort decision. Invalid evidence exits 2.

```bash
python -m examples.qualification.k2_campaign publish \
  --plan plan.json --baseline baseline-decision/capture.json \
  --candidate candidate-decision/capture.json \
  --key evidence-private.pem --output evidence

python -m examples.qualification.k2_campaign report \
  --evidence evidence --output reports
```

Transfer the plan, raw captures, evidence, and separately trusted public key to
a clean recipient environment containing the installed candidate wheel and
this example. Supply independently obtained canonical digests for the plan
and both captures. Do not derive those expected values from the evidence being
verified. The public SDK's captured-record contract computes this
canonical JSON identity; a raw-file `sha256sum` has different semantics.

```bash
python -m examples.qualification.k2_campaign verify \
  --plan plan.json --baseline baseline-decision/capture.json \
  --candidate candidate-decision/capture.json --evidence evidence \
  --key evidence-public.pem --expected-plan "$EXPECTED_PLAN" \
  --expected-baseline-capture "$EXPECTED_BASELINE_CAPTURE" \
  --expected-candidate-capture "$EXPECTED_CANDIDATE_CAPTURE" \
  --verifier-signing-key verifier-private.pem --verifier-identity k2-recipient \
  --receipts verification-receipts \
  --output verification.json
```

Publication uses the shared evaluate service to produce one captured directory
pack v2 under `evidence/<cohort>/pack`, with its request and source inputs beside
it. There is no standalone signed results JSON. Reporting uses the shared report
service and does not replay or claim independent acceptance.

Verification reconstructs each captured run from the independently pinned raw native
response, checks the frozen request and configuration, verifies the signature
against the recipient's key, and replays each declared policy. It must reject
wrong keys, changed requests, substituted captures, changed model bindings,
and reordered or missing records. The tests include these boundary controls
and synthetic rejection/error cases; they are not K2 inference evidence. The
shared verify service derives run and normalized-request anchors from those
inputs and writes verifier-signed receipt v3 files outside each immutable pack,
including authenticated policy rejections. The verifier key is independent of
the publisher key. Historical K2 capture role names and raw responses are unchanged.

Retain the exact source, image, dependency inventory, materializations, frozen
plan, preflights, raw captures, signed results, independent verification,
negative controls, and observed resource use for every model. Publication of a
qualified reference requires reviewing those actual artifacts. A quality
rejection can demonstrate a working workflow; insufficient evidence cannot.
Keep the existing Qwen and other historical evidence and CPU onboarding path.

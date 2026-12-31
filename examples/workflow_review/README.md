# Offline workflow review

Use these original synthetic fixtures with the matching installed wheel.
The scripts create inputs and drive the public commands. The package owns
collection, measurement, verification and rendering. See the
[operator guide](../../docs/user-guide/workflow-review.md) for the decisions
and trust boundary.

## Inspect one regression

The [worked example](../../docs/user-guide/workflow-review.md#explain-a-result)
uses two synthetic workflows. Add `--explain` to a workflow `report`
command to inspect the missing field, the second matched intake variant
and the separate writing trials. Only the signed profile determines the
recorded policy result. The optional usage comparison covers cases where
both deployments reached the preferred endpoint.

## Check a claim against its sources

Run the following commands with the matching installed package and two
new output directories. The example uses separate temporary keys and
scripted marks for three exact answers. It needs no judge service.

```bash
python examples/workflow_review/criteria.py missed
python examples/workflow_review/criteria.py supported --control
invarlock verify missed/evidence --trust-profile missed/trust.json --json
invarlock report missed/evidence --trust-profile missed/trust.json --explain --html missed/detail.html --insights missed/detail.json
```

Both subject answers include both citations and pass the word limit.
In `missed`, the subject denies the two returns recorded in source B.
The primary reviewers disagree and the adjudicator records a failure.
The evidence verifies and policy reports `regression`. In `supported`,
the adjudicator resolves an abstention on a supported paraphrase and
policy reports `pass`. Neither result records an owner decision.

Inspect `workflows[0].variants[0].subject.criterion_review` in the
insights file. The report keeps `shipments` separate from `returns`.
Real reviews require [assigned reviewers](../../docs/user-guide/workflow-review.md#require-separate-marks)
and an independently approved plan, inventory and signer.

Try the same answers with the [automatic panel](../../docs/user-guide/workflow-review.md#use-an-automatic-panel).
The fixture uses three columns of one scripted table. It makes no model
calls and provides no evidence about the quality of a real judge.

```bash
python examples/workflow_review/criteria.py automatic-miss --machine-panel
python examples/workflow_review/criteria.py automatic-supported --machine-panel --control
invarlock verify automatic-supported/evidence --trust-profile automatic-supported/trust.json --json
invarlock report automatic-supported/evidence --trust-profile automatic-supported/trust.json --explain --html automatic-supported/detail.html --insights automatic-supported/detail.json
```

The false claim still produces `regression`. The supported answer now
produces `insufficient_evidence`. One primary abstained and the automatic
panel cannot fill that gap with the third mark.

## Replay independent receipts

Use `verify_batch.py` when several separate reviews already have signed
verifier receipts. Prepare an ordered JSON object `{"jobs": [...]}` under
recipient control. Each entry has six required string fields.

| Field | Recipient input |
| --- | --- |
| `id` | Unique short name such as `release-1` |
| `review` | Expected review identifier with its `sha256:` prefix |
| `trust_sha256` | Hex digest of the independently approved trust file |
| `receipt_sha256` | Hex digest of the exact receipt file |
| `verifier_identity` | Approved verifier name |
| `verifier_fingerprint` | Approved verifier key fingerprint with its `sha256:` prefix |

Use lowercase SHA-256 hex and hash the exact file bytes. Obtain the
manifest digest, verifier pins and trust inputs independently of the
delivery. Keep the inputs immutable during replay. For `release-1`,
place the evidence directory at `packages/release-1/evidence`, the receipt
at `packages/release-1/receipt.json` and the approved trust file at
`approved/release-1.json`. Use separate directories without symlinks.

```bash
python -I examples/workflow_review/verify_batch.py jobs.json --sha256 "$APPROVED_SHA256" --packages packages --expectations approved --workers 2
```

The example accepts up to 4,096 reviews in a 4 MiB manifest. It checks
only listed jobs. Choose at most one worker per review within your CPU and
memory budget (default one, maximum 256). Each worker calls
`workflows.verify_receipt` on a whole package. The pool admits at most
one job per worker. When a check fails, the driver lets outstanding jobs
finish and stops admitting work. A missing input, duplicate review or
verification failure gives a nonzero exit and no result. Successful
replay emits JSON in manifest order. Exit zero can
include regressions and insufficient evidence. Inspect each policy result
separately. The summary grants no release approval.

The standalone CLI checks for interruption between serial jobs and
while waiting for pool results. A serial review can finish its current
package before stopping. Each pool worker uses one thread to watch for
parent cancellation. Keep temporary storage private.

If you save the summary, capture stdout privately and wait for the
process to exit. Discard all bytes on a nonzero exit, even if they parse
as JSON. A stop during output can leave a prefix or a complete-looking
document. Require a single complete object, the expected manifest digest
and every verified job in manifest order before publishing the file.
Keep the previous summary until those checks pass.

## Measure the local path

Use fresh directories. Set `REVIEWER` to a separate environment's
`invarlock` executable. Omit `--recipient` for a single installation.

```bash
python examples/workflow_review/benchmark.py smoke --batch-size 2
python examples/workflow_review/benchmark.py capacity --full --recipient "$REVIEWER"
python examples/workflow_review/benchmark.py padded --full --answer-bytes 19600 --recipient "$REVIEWER"
```

The smoke test includes 28 sessions, a long opening, different initial states,
extra helpful reads, ratings and function checks. The full generator builds
84 themes, 1,008 scenarios, 2,016 paired variants and 4,032 sessions.
Each software workflow has 72 Python, 36 TypeScript and 36 Go scenarios.
There are 862 fixed and 146 interactive scenarios. Each rated workflow
has 1,152 rating slots. The CLI pauses and resumes one side, collects the
other, runs checks and ratings, publishes, copies the directory and verifies
and renders the copy. Only synthetic workers run by default. The small
batch in the smoke command leaves work to resume. If all openings fit
in one batch, the second invocation only rechecks completed results.

The generated `--full` example checks the planned counts before collection
and verifies completion and grading for each side of each workflow. The
summary separates rating slots (`trials`), attempts (`trial_attempts`),
evaluable ratings (`graded_trials`) and `trial_infrastructure_failures`.
Keep the approval file separate from the copied evidence. The benchmark
compares the parsed expectations with the original pins before each command and
runs the recipient from a separate working directory. A second installation
on the same machine still shares the host and its operating system.

By default, the benchmark runs each collection stage and publication
as separate commands. To resume and publish in one command after the
first baseline batch, use the benchmark's `--native-all` option.

```bash
python examples/workflow_review/benchmark.py combined --batch-size 2 --native-all --single-pass-report
python examples/workflow_review/benchmark.py combined-capacity --full --native-all --single-pass-report --recipient "$REVIEWER"
```

The example runs standalone preflight and pauses the baseline.
It then calls `invarlock evaluate --workflow-stage all` with the same
journal. That command runs its own serial preflight, checks the saved
batch, completes collection and publishes to `evidence/`. The benchmark
copies and verifies the result as usual. Use `--recipient` to select a
separate installation. With `--prepared`, adding `--uninterrupted` skips
the pause and keeps both preflight checks.

`--parallel-preflight` affects only the standalone check. Omit
`--check-workers` with `--native-all`, even for one worker. Use the
default separate commands to choose the number of check workers.

To measure concurrent preflight, bounded CPU checks and one recipient
verification with HTML and JSON output, use a matching recipient wheel.

```bash
python examples/workflow_review/benchmark.py concurrent --full --parallel-preflight --check-workers 4 --single-pass-report --recipient "$REVIEWER"
```

This still exercises recovery. For a separately approved `--prepared`
run, `--uninterrupted` omits the deliberate pause after the first batch.
Use it to time a single model load per deployment after testing recovery
separately. It leaves journal admissions, limits and failed attempts intact.
The summary records the selected options. A combined recipient command
has one `verify-and-report` timing. Check the profile against the published
result before comparing timings. Report startup and changes in generated
output alongside throughput.

Use `benchmark.py --prepared` only for plans that can finish unattended.
The benchmark copies the approved expectations to `trust.json` in its
fresh output directory before preflight. It checks every subsequent
stage against the same plan. Keep the original trust file separately
for independent review.
If any workflow needs reviewer ballots or external assessments, the script
exits 2 before preflight. [Collect in stages](../../docs/user-guide/workflow-review.md#collect-and-recover)
with the same journal. After both deployments finish, use the applicable
steps before continuing with `checks`, `judge` and `publish`.

- For [external assessments](../../docs/user-guide/workflow-review.md#check-projects-and-protected-observations),
  run `--workflow-stage assess --output DIR` with a fresh private directory.
  Omit `--signing-key` and `--resources` for this export. Return signed
  observations to `assessments/` under the resources directory before `checks`.
- For [masked review](../../docs/user-guide/workflow-review.md#assign-reviewers),
  run `--workflow-stage mask` with the collector signing key. Return signed
  ballots to the resources directory before `judge`.

The target opening distribution uses words before formatting. Whitespace
padding stresses answer bytes independently of token count. Exact state
answers stay short. `answer_bytes_target` gives the generator's padding
setting (default zero). For `--prepared` it is `null` because the plan
does not declare that setting. Omit all generation options in that mode,
even explicit defaults. Each deployment's `final_answer_bytes` counts
returned answers and missing finals separately. Its total, minimum and
maximum measure UTF-8 bytes including whitespace, excluding tool calls
and judge replies. Minimum and maximum are null if no final was returned.

`stages[role]` reports `final_answers`, `missing_finals`, `graded` and
`successful` separately. A length stop can be graded zero without a final
answer. The existing `incomplete` field counts ungraded sessions.
`infrastructure_failures` counts primary session failures. Check software
observations and rating trials separately for other interruptions.

`cli_invocations` counts the commands listed in `seconds`. `cli_seconds`
sums their rounded durations, excluding local copying and the final size
calculation. With separate commands, each deployment's `wall_seconds`
includes any gap between its first and last collection commands.

With `--native-all`, the summary sets `execution.native_all` to `true`.
Read `run-all.json` for the published profile and `seconds["run-all"]`
for the combined command's duration. The summary times standalone
preflight, any pause and the recipient commands separately. The
combined duration cannot be split by deployment. Both deployments keep
their counts and `final_answer_bytes`, with `wall_seconds` and
`tokens_per_second` set to `null`.

The maximum child resident set is a process peak. It excludes the parent and is not
a system-wide memory estimate. Session latency sums observed turn batch
times. Overlapping sessions must not be summed to estimate wall time.
For a different selection and a grouped sensitivity check, try

```bash
python examples/workflow_review/generate.py grouped --selection synthesis writing --scenarios 24 --variants 3 --group
invarlock evaluate grouped/plan.json --workflow-trust grouped/trust.json --preflight --json
```

Each workflow has 72 variants, 24 scenarios and two declared independent
units. The wide forecast is the reason to reconsider a statistical claim
before spending. Do not change the acceptance rule to rescue the result.

To size a compact review without starting collection, use the following
commands. The session allowance is unchanged by the encoding. The final
command exercises a small synthetic round trip at that allowance.

```bash
python examples/workflow_review/generate.py sized --full --compact --session-bytes 32768
invarlock evaluate sized/plan.json --workflow-trust sized/trust.json --workflow-stage storage --json
python examples/workflow_review/benchmark.py compact-smoke --compact --session-bytes 32768
```

## Exercise typed tools and volume planning

Use the optional typed function simulator to run a confirmation with
different starting states, including a harmless additional read. See the
[project checks](projects/README.md) for separate multi-file exercises.

```bash
python examples/workflow_review/generate.py typed --selection actions --typed-actions --volume-mib 1 --total-mib 16
invarlock evaluate typed/plan.json --workflow-trust typed/trust.json --signing-key typed/signing.pem --json
invarlock verify typed/evidence --trust-profile typed/trust.json --json
invarlock report typed/evidence --trust-profile typed/trust.json --html typed/review.html
```

Both variants have the same opening and different private order numbers.
Inspecting `requested` changes the private `inspected` flag from `no` to
`yes`. This counts as a state change. The `confirm` rule requires that flag
in `when`, so even a correct guess is denied before inspection. A later
correction can reach the goal, but the denied call still fails a completed
session. While the order is pending, either inspection order works and
checking `confirmed` is optional.

Use guards on writes when an intermediate condition matters. In the basic
`get` and `set` example, reading first is a suggested method. The grade
checks the final state, required write and reply. A corrected assignment
can pass even if an earlier assignment was wrong.

To estimate space for a different synthetic workload, use a fresh directory.
This example sizes 624 scenarios per workflow. Only the storage projection
runs. The estimate depends on the actual plan, tool history and review rules.

```bash
python examples/workflow_review/generate.py large --scenarios 624 --typed-actions --group --volume-mib 128 --session-bytes 32768
invarlock evaluate large/plan.json --workflow-trust large/trust.json --workflow-stage storage --json
```

For a separate scripted capacity test with longer openings, two variants,
and padded answers, use an empty destination and the installed recipient
CLI. These commands create 4,368 synthetic scenarios and exercise 17,472
deployment sessions. They do not run a model. The output includes private
test signing material in the input directory. Transfer only the evidence
and supply the approved trust file separately.

```bash
python examples/workflow_review/generate.py padded-inputs --full --scenarios 624 --variants 2 --typed-actions --group --volume-mib 128 --total-mib 2048 --session-bytes 32768 --batch-size 16 --answer-bytes 8192
invarlock evaluate padded-inputs/plan.json --workflow-trust padded-inputs/trust.json --workflow-stage storage --json
python examples/workflow_review/benchmark.py padded-output --prepared padded-inputs --single-pass-report --recipient "$REVIEWER"
```

The synthetic generator and benchmark accept `--batch-size` from 1 to 64.
To test a [higher request limit](../../docs/user-guide/workflow-review.md#choose-a-request-limit),
set it in an approved non-strict continuous vLLM plan and run the benchmark
with `--prepared`. Check the frame and token limits in preflight first.

The generator checks each serialized plan and script against the reader
limit before creating a signing key. The session byte budget includes
every reply, including simulated tool requests. The synthetic padding
preserves the opening word distribution at this size. Count tokens with
the actual deployment template before sizing a model run.

## Prepare offline images

Use an approved local base containing compatible Python, core dependencies,
PyTorch, Transformers, safetensors and vLLM. Use digest references and an
empty build context with only the candidate wheel and Dockerfile. For the
function runner choose compatible digest-pinned Debian stages with Python,
Node supporting type stripping and Go. These builds must work without
fetching dependencies.

```bash
make dist-check
mkdir qualification
python scripts/qualification_candidate_wheels.py --wheel dist/invarlock-*.whl --output qualification/candidate-wheels.json
mkdir qualification/context
cp dist/invarlock-*.whl runtime/workflow-vllm/Dockerfile qualification/context/
WHEEL_SHA256=$(shasum -a 256 dist/invarlock-*.whl | cut -d' ' -f1)
docker build --network=none --build-arg BASE="$BASE" --build-arg WHEEL_SHA256="$WHEEL_SHA256" -t workflow-runtime qualification/context
docker build --network=none --build-arg PYTHON="$PYTHON_IMAGE" --build-arg NODE="$NODE_IMAGE" --build-arg GO="$GO_IMAGE" -t workflow-checks runtime/workflow-checks
```

Pin a repository digest or the full local Docker image ID for each workflow
worker. The native provider ABI requires a repository digest. Verify that the exact references
resolve offline. Mutable tags alone cannot be used as plan identities. Never mount the journal or signing
material inside a worker. The function runner receives only one starting
or submitted function and one integer. It has a fresh temporary directory,
one CPU, 768 MiB of memory, bounded output and a 45-second outer deadline.
An unavailable isolation boundary stops collection. Test the local image
before using it with model submissions.

```bash
CHECK_IMAGE=$(docker image inspect --format '{{.Id}}' workflow-checks)
INVARLOCK_FUNCTION_IMAGE="$CHECK_IMAGE" python -m pytest -q tests/workflows/test_session_boundaries.py -k isolated_function_checks
python examples/workflow_review/generate.py functions --selection identification repair --scenarios 4 --batch-size 4 --function-image "$CHECK_IMAGE"
python examples/workflow_review/benchmark.py observed-functions --prepared functions --recipient "$REVIEWER"
```

These 32 sessions use scripted answers and real container checks in all
three languages. Preflight runs a trusted increment function per language.
The faulty variant fails at zero and preserves the two other examples.
The worker image includes compiled copies of Go's `fmt` and
`encoding/json` packages.
Each Go invocation copies the standard library cache into private scratch
space and writes its executable to a separate disposable 32 MiB filesystem.
Pin and check the new image ID after rebuilding the worker.
The test runner keeps the ordinary scratch directory non-executable. The
recipient needs only the evidence and separate trust input.

## Prepare a single-device qualification

Prepare the first plan without starting any workers. From a checkout with
the candidate installed, run the following command.

```bash
python -I scripts/prepare_workflow_canary.py qualification/draft --wheel dist/invarlock-*.whl
```

The default draft contains seven scenarios, fourteen paired variants,
28 sessions and 16 separate judge trials. Use `--selection intake actions`
for a smaller inventory. The output includes `plan.draft.json`,
`profiles.template.json`, `inventory.json` and `requirements.json`.
The draft deliberately lacks trust, signing keys and runnable profiles.
The version 4 fixtures keep the raw JSON requirement for object replies.
Action prompts explain that a successful write can return a null
observation. The assistant must still supply the requested final answer.
The stop instruction guides the example trajectory. The state rule checks
permitted effects, required writes, the final state and the answer. It
allows extra permitted reads within the limits. Inspect the trace
separately if that instruction matters to the decision.
Defect prompts ask for a comparison of expected and actual behavior
before the verdict. Clean and faulty variants receive the same review
instructions. The scorer still checks the reported fault and failing
input against isolated observations. It cannot certify the prose reason.

A prompt edit changes the case inventory. Preserve earlier plans, outputs
and trust files and collect into a fresh journal. Report changes on
previously inspected cases separately from results on unseen cases.

Fill a private copy of the profiles with verified inputs. A full local
Docker image ID from `docker image inspect --format '{{.Id}}' workflow-runtime`
can pin a locally built workflow image. Retain the build inputs and base
digest separately. Bind the completed profiles with the same selection.

```bash
python -I scripts/prepare_workflow_canary.py qualification/bound --wheel dist/invarlock-*.whl --profiles qualification/profiles.json --collector-fingerprint "$COLLECTOR_FINGERPRINT"
```

Independently approve the case inventory, plan digest and collector key.
Neither preparation step authorizes inference. Check a locally built image
with an installed candidate and a tiny synthetic tokenizer before providing
any real snapshots. Use the full local image ID, the wheel digest with its
`sha256:` prefix and the exact installed backend version. This check sends
only count requests through the worker protocol. It exposes no GPU.

```bash
IMAGE_ID=$(docker image inspect --format '{{.Id}}' workflow-runtime)
python -I tests/runtime_providers/test_vllm_image.py "$IMAGE_ID" "sha256:$WHEEL_SHA256" "$VLLM_VERSION"
```

To exercise continuous scheduling with deterministic test doubles, run
the following command in a development environment. It validates 4,032
sessions and 2,304 judge trials through the CLI and signed replay. The
test uses disposable synthetic credentials and simulated engine outputs.

```bash
INVARLOCK_FULL_CONTINUOUS=1 python -m pytest -q tests/workflows/test_continuous.py::test_continuous_capacity
```

These checks do not establish generation repeatability. See
[continuous collection](../../docs/user-guide/workflow-review.md#control-continuous-collection)
for admission limits, drain, cancellation and recovery.

Only run the following procedure on authorized compute with licensed
materialized inputs. Start with the disjoint smoke inventory, then separate
sustained workloads. Replace the synthetic model objects in each approved
plan, set `runner` to the exact check image, omit the synthetic
`checks_artifact` and pin a local model judge for any rated workflows in
the unattended benchmark. For masked review or external checks, follow
the [staged procedure](#measure-the-local-path) instead. Preserve prior
results and use fresh plan and output directories.

Store only model resources under each of `baseline/`, `subject/` and
`judge/`. Pin a 40 to 64 character lower-case hexadecimal revision.
Use `invarlock.runtime_providers.vllm_offline.identify(snapshot_path)` in
the preparation environment to calculate the tree and tokenizer identities.
Authenticate them against the intended snapshots. Pin the canonical JSON
digest of the actual tokenizer chat template. Reject remote code, unexpected
precision, wrong scales, unsupported architecture and truncated prompts.
Choose output and byte reserves from the approved workload. This sample
uses placeholders and requires those independently checked identities.

```json
{
  "provider": "vllm_offline",
  "model": "local-assistant",
  "revision": "REPLACE_WITH_COMMIT",
  "artifact": "REPLACE_WITH_TREE_DIGEST",
  "context": 32768,
  "output": 1024,
  "batch_size": 1,
  "batch_tokens": 32768,
  "seed": 7,
  "settings": {
    "image": "REPLACE_WITH_DIGEST_REFERENCE",
    "wheel": "REPLACE_WITH_WHEEL_DIGEST",
    "backend": "REPLACE_WITH_VERSION",
    "device": "REPLACE_WITH_EXACT_DEVICE_NAME",
    "precision": "bf16",
    "tokenizer": "REPLACE_WITH_TOKENIZER_DIGEST",
    "chat_template": "REPLACE_WITH_TEMPLATE_DIGEST",
    "cache": false,
    "stop_ids": [],
    "strict": true,
    "scheduler": "continuous-v1",
    "memory_fraction": 0.8,
    "parser": "json-call-v1",
    "reasoning": "disabled"
  }
}
```

Set `precision` to `fp8` only for authenticated weights already
quantized to FP8 with matching scale metadata. Keep the default FP32
scale storage unless the snapshot has dynamic E4M3 block weights and
BF16 inverse scales. For that format set `settings.fp8_scale_dtype` to
`bf16` explicitly. Review differences in templates, tokenizers,
quantization, architecture, sampling and runtime alongside the profile.
Differences beyond precision limit causal attribution. Consult the exact
backend version's [reproducibility](https://docs.vllm.ai/en/stable/usage/reproducibility/)
and [batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/)
guidance. No hardware configuration is qualified by this example.

For native text provider requests use the existing
[canary, readiness and evidence commands](../../docs/user-guide/runtime-providers.md#prepare-the-qualification-host)
with the exact committed source bundle, candidate wheel manifest, image and
device. The workflow build above sets no source labels. For the native
targets, build from the approved commit and matching wheel. Set the image
labels `org.opencontainers.image.revision` and `dev.invarlock.source-bundle-sha256`
to the verified `source_commit` and `source_bundle_sha256` reported by
`python scripts/qualification_source.py create --commit COMMIT --output ARCHIVE`. The driver rejects missing or
mismatched labels. Pin the repository digest and check the
[native worker prerequisites](../../docs/reference/runtime-providers.md#offline-vllm-text).

Run the separate workflow checks with `plan.json`, independent `trust.json`,
host `signing.pem` and the approved snapshots in each prepared directory.

```bash
invarlock evaluate approved/canary/plan.json --workflow-trust approved/canary/trust.json --preflight --json
python examples/workflow_review/benchmark.py observed-canary --prepared approved/canary --recipient "$REVIEWER"
```

Stop for review. Require exact evidence coverage, valid CPU replay, functional
checks and repeat controls before any sustained run. Pin each new scheduling
profile and trust file separately. For batched trials use `strict: false`
on both the concurrency-one reference and the batched controls. To
[test batch invariance](../../docs/user-guide/workflow-review.md#test-batch-invariance),
set `scheduler: continuous-v1`, `cache: false` and `batch_invariant: true`
on both. For a [step smaller than the context](../../docs/user-guide/workflow-review.md#set-a-separate-engine-step-limit),
also set `settings.chunked_prefill` to `true`. Keep `batch_tokens`,
`engine_step_tokens` and `chunked_prefill` fixed across runs in one
`verify --workflow-run` comparison. The separate `qualify.py`
diagnostic permits changes to `batch_tokens`. Record any such change.
The receipt confirms the requested setting. Test fresh generations in
separately approved reordered and interrupted controls.
Repeat the same deployment before comparing a
different one. The comparison script checks per-session outputs, history,
stops and environment against matching controls. It rejects incompatible
inputs, rejects a copied review as its own control and exits nonzero for
generation changes or incomplete observations. A change in ratings alone
appears in diagnostics and leaves the exit status unchanged. Prepare a
separate concurrency-one reference run. Distinct signatures alone cannot
establish fresh execution.

Inspect `diagnostics.by_role` and `diagnostics.differences` for each pair.
The comparison distinguishes answer changes, trace changes with the same
answer, mechanical checks and final grades. Equivalent JSON can differ in
whitespace, key order or escaping. Ambiguous objects do not qualify.
Number spelling and list order are preserved. Judge changes are grouped by
matched inputs, changed answers and different renderings. Only matched
inputs support a direct rating comparison. One run per setting cannot
separate scheduling effects from ordinary run-to-run variation.

```bash
python examples/workflow_review/benchmark.py observed-reference --prepared approved/reference --uninterrupted --recipient "$REVIEWER" || exit 1
for n in 1 4 8 16
do
  python examples/workflow_review/benchmark.py "observed-$n" --prepared "approved/$n" --uninterrupted --recipient "$REVIEWER" || exit 1
  python examples/workflow_review/qualify.py observed-reference/evidence approved/reference/trust.json "observed-$n/evidence" "approved/$n/trust.json" || exit 1
done
```

For a recipient check of exact output token digests, set
`settings.token_evidence` to `sha256-v1` on the selected continuous
deployments **before collection**. Pin the intended `stop_ids` as well.
For those deployments, the script checks each turn's rendered input, token
counts, output digest and terminal token even when the decoded text matches.
Inspect `diagnostics.token_controls` for per-deployment counts and
`incomplete_token_controls` for sessions with missing observations or
different inputs. A history change can make later turns incomparable.
A different batch width or peer group alone does not count as output drift.
Deployments without token commitments have no entry in this section.
For recorded token controls, compare `requested_caps` with
`observed_peaks`. The script rejects a reused worker identity or a
changed rendering of an identical history. Without worker observations,
`diagnostics.reused_worker` is null.

Check `outcomes` by deployment and workflow. It gives separate counts
for planned variants, final answers, answers with text, grades and
successes in each run. `shared_successful` counts the same variant IDs reaching
the preferred endpoint in both runs, or stays null when display precision
cannot identify the subset. Two runs can match perfectly while both
exhaust their tool limits. An exit of zero alone establishes neither
useful throughput nor attainment of the requested concurrency.

This setting works independently of `batch_invariant`. Prepare
[separate schedule requirements](../../docs/reference/contracts.md#workflow-schedule-qualification)
from the approved plans and trust inputs. Use `--uninterrupted` for
single-engine controls. Omitting it pauses the baseline after one
continuous slot. Test a planned split separately as a `restart` run.
With a serial reference and one batched run named `batch`, verify
their published directories on CPU.

```bash
invarlock verify approved/requirements.json \
  --workflow-run serial=observed-reference/evidence \
  --workflow-run batch=observed-16/evidence --json
```

The [recipient procedure](../../docs/user-guide/workflow-review.md#qualify-recorded-schedules)
distinguishes changes and insufficient evidence from verification failure.
Older reviews without token digests still support the separate
`qualify.py` comparison above.

Run only the profiles that fit. Time the judge separately. Capture device
telemetry for loading, switching, prefill, decoding, tool waits, persistence,
draining, peak device memory and retries. `benchmark.py` times each CLI
stage. Worker-reported turn latencies can overlap. Record any missing
device measurements explicitly.

### Recheck a recorded batch size

To decide whether to preflight a higher recorded cap, use `admission.py`
with the installed package. It repeats schedule verification offline.
Choose the pair before examining timings. Include the serial control and
every required schedule. Both selected runs must reach their requested
caps and have comparable outcomes on the same signed work.

```bash
python examples/workflow_review/admission.py requirements.json observations.json \
  "$OBSERVATIONS_SHA256" --workflow-run serial=serial/evidence \
  --workflow-run batch=batch/evidence --json
```

Use the independently retained lowercase SHA-256 hex digest of the exact
observation file. In Python, copy `admission.py` beside the caller and reuse
the same mapping of names to paths as `workflows.qualify_schedules`.

```python
from pathlib import Path
import os
from admission import recommend

runs = {"serial": Path("serial/evidence"), "batch": Path("batch/evidence")}
advice = recommend(
    Path("requirements.json"), runs,
    Path("observations.json"), os.environ["OBSERVATIONS_SHA256"],
)
```

This illustrative file shows the before and candidate measurements in order.

```json
{
  "before": "serial",
  "candidate": "batch",
  "role": "subject",
  "device": "example",
  "minimum_free_bytes": 128,
  "samples": [
    {"review": "sha256:<first review>", "role": "subject", "device": "example",
     "peak_bytes": 600, "wall_seconds": 12, "source": "illustration", "guard_stopped": false},
    {"review": "sha256:<second review>", "role": "subject", "device": "example",
     "peak_bytes": 780, "wall_seconds": 7, "source": "illustration", "guard_stopped": false,
     "extra_peak_bytes": 840}
  ]
}
```

Use the exact device label and role. Set `source` to `operator` only for
independently authenticated measurements. Use `benchmark.py` fields
`review` and `stages[role].wall_seconds` for the same
complete deployment stage on both runs. Include retries and pauses. Separately
record peak device use in bytes and any higher observed peak between samples
in `extra_peak_bytes`. Set `guard_stopped` to false only if monitoring covered
the run and never stopped it. Omit it for unknown coverage. These measurements
are outside the signatures. Samples can miss brief spikes. The lowest
observed free memory across both runs must meet `minimum_free_bytes`.

`observed_peak` measures requests active at admission. `turns_at_cap` counts
recorded turns admitted at that peak when it equals the request limit.
`turns_with_width` and `turns_without_width` show coverage. These counts
cannot establish the fraction of time spent at the cap. Some mixes of
long inputs or tool continuations may exceed the token limit and wait
even when shorter ones fill the batch.

Read `reservations.max_opening_concurrency` alongside the observed peak.
It applies the same best-case calculation as preflight to the recorded
opening counts, available sessions, frame limit and active token budget.
It does not model actual queue order, later turns or device memory fit. With
fewer sessions than requested slots, the shortest, worst and later-turn
token totals for a full batch are null. Missing or out-of-context opening
counts leave `reservations` null.

Use one uninterrupted operator clock and confirm its boundaries independently.
The complete stage must cover its longest session, the sum of signed session
durations divided by the requested cap and the span from the earliest signed
attempt start to the latest signed page completion for the role. Each lower
bound is rounded down to milliseconds. A shorter interval is rejected.
Even an interval that covers all three can omit loading or draining. Withhold
the comparison if the collector's clock jumped or the stages span unrelated
clocks.

Check `candidate_stops` and `nonblank_finals` alongside the measured time.
Identical runs can both exhaust their output limits. The helper withholds
advice when all answers are missing or blank and none passes its mechanical
check. A state rule can explicitly require silence.

Exit 0 nominates the candidate for a new preflight. Even a tiny measured
gain counts, so repeat close comparisons before treating them as stable.
Exit 1 withholds the nomination
for synthetic inputs, incomplete or changed controls, no measured gain,
unknown or tripped monitors or insufficient free memory.
Exit 4 rejects invalid evidence or observations. No settings change or
execution follows. Keep the live memory guard and review policy separately.

## Budget and stop rules

Use measured deployment times and explicit rates. Order low, central and
high by total seconds, including any judge time. This arithmetic example
uses illustrative seconds, an hourly rate and separate storage and transfer
charges in the same currency.

```python
from invarlock.engine import workflows

print(workflows.estimate(
    {
        "low": {"baseline": 3600, "subject": 3000, "judge": 600},
        "central": {"baseline": 4500, "subject": 3900, "judge": 900},
        "high": {"baseline": 6000, "subject": 5400, "judge": 1200},
    },
    hourly_rate=4, setup=900, switching=300, retries=600, idle=300,
    storage=2, transfer=3,
))
```

For sensitivity only, 4,032 sessions at 4,900 generated tokens each require
19,756,800 tokens. A ten-hour window less one hour of setup and switching
requires about 610 generated tokens per second effective across collection.
Reserve any extra judge time and failures separately. Never infer charges
or device speed from the synthetic test.

Before launch confirm rights, quota, rate, total ceiling, time for approval,
export destination, retention and cleanup. Stop on capacity pressure,
missing observations, unexplained variation, unexpected precision, a shared
measurement defect or budget risk. Preserve all attempts. Reproduce and
repair shared defects on disjoint fixtures before any authorized restart.
Require separate approval for a larger run. Verify the exported directory
on the recipient machine before disposing of compute. Confirm compute
billing has stopped and decide storage retention and deletion separately.

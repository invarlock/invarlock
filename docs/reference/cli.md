# Command-line interface

> **Reference**
>
> **Surface:** `invarlock evaluate`, `invarlock verify` and
> `invarlock report`.
>
> **Stability:** The public CLI is stable. Check command help for options in
> your installed version.
>
> **Use this page when:** Choosing flags, automating a command or interpreting
> output and exit status.

Use the same three commands for native runs, authenticated imports and
captured results. Each evidence family has its own verification inputs.

## Try a local comparison

With the core package installed, run these commands in a fresh directory.
The example uses synthetic results and makes no model calls.

```bash
invarlock evaluate --init demo
invarlock evaluate demo/request.yaml --unsigned
invarlock report demo/artifacts/evidence --html review.html
```

Open `review.html` in a browser. The terminal and HTML both show the recorded
decision, the relevant limits and a suggested next check. The original
files stay in `demo/artifacts/evidence`. This copy is for local inspection.

For an independently verifiable handoff, use the original inputs with
`--signing-key` and a fresh evidence destination. Obtain recipient trust
inputs independently. See [captured evaluation controls](#captured-evaluation-controls).

## Find an option

```text
invarlock --version
invarlock evaluate --help
invarlock verify --help
invarlock report --help
```

Start with the [CPU quickstart](https://github.com/invarlock/invarlock/tree/main/examples/quickstart)
for a complete offline example. For automation, supply the
[verification inputs](#verify) independently of the evidence. The
[Python facade](api-guide.md) uses the same transaction boundaries.

The deterministic captured-results flow compares existing records without inference while
retaining an explicit captured-evidence and verifier-receipt scope. See the
[captured-results guide](../user-guide/captured-results.md).

External evaluator qualification uses a separate companion executable so the
three-command release transaction remains unchanged:

```text
invarlock-qualify-evaluator qualify PROFILE SCHEDULE EXPORT RAW_OUTPUT \
  [--output RESULT] [--require-verdict-authority] [--json]
```

This command is evaluator-neutral: it never executes or dispatches to a named
evaluator. It authenticates one already-normalized export and independently
recomputes the supported deterministic metric declared by its profile. See [Evaluator
qualification](evaluator-qualification.md).

## Root command

| Form | Result |
| --- | --- |
| `invarlock` | Show help and exit `2` without running a transaction |
| `invarlock --help` | Show the three transactions and exit `0` |
| `invarlock --version` | Print `InvarLock <installed-version>` and exit |
| `invarlock COMMAND --help` | Show the exact arguments and options for one transaction |

Shell completion is deliberately not installed by the CLI. The root command
also applies the process security defaults used by every transaction before a
command implementation imports a runtime backend.

## `evaluate`

For a native run or import, use this form. See [captured evaluation controls](#captured-evaluation-controls)
for the setup actions, path overrides and unsigned local mode.

```text
invarlock evaluate REQUEST \
  --signing-key PATH \
  [--allow-installed-scorers] \
  [--runtime-profile FILE] \
  [--runtime-image IMAGE] \
  [--runtime-image-digest sha256:...] \
  [--baseline-runtime-image IMAGE] \
  [--baseline-runtime-image-digest sha256:...] \
  [--subject-runtime-image IMAGE] \
  [--subject-runtime-image-digest sha256:...] \
  [--container-engine docker|podman] \
  [--runtime-device cpu|cuda|cuda:<index>] \
  [--baseline-runtime-device DEVICE] \
  [--subject-runtime-device DEVICE] \
  [--runtime-entrypoint auto|python|nvidia] \
  [--baseline-runtime-entrypoint PROFILE] \
  [--subject-runtime-entrypoint PROFILE] \
  [--runtime-cpus DECIMAL] \
  [--runtime-memory-mib INTEGER] \
  [--runtime-user UID:GID] \
  [--preflight | --fail-on-policy] \
  [--json]
```

For native exact-match/NLL and deterministic-extension run/import requests,
`evaluate` loads one closed YAML request and runs
the complete execution-free preflight before any worker starts. It then prepares or validates the canonical
schedule, executes or imports paired runtime records, derives the selected
metric and its paired interval, applies the policy to the conservative bound,
applies any coupled count and width controls and exact-match side-accuracy
floor, and atomically publishes the evidence directory named by the request.

`--preflight` returns after that mandatory validation instead of continuing to
execution and publication. It validates the
request and every referenced path, prepares or authenticates the schedule,
checks the policy shape, reproduces both declared artifact identities, checks
provider task/metric capabilities, loads the evidence-signing key, and checks
the output destination without creating it. In run mode it also confirms that
the selected Docker or Podman executable and both digest-pinned images are
already available locally. It resolves the same frozen, caller-owned per-side
provider resources used by execution. Providers with the optional input hook
then authenticate every selected schedule-bound external object before a worker
or model starts. The vision-text provider validates the content ID, regular
no-follow file, length, SHA-256, media type, safe decode, frame count,
dimensions, and aggregate media limits. When a scorer extension is selected, preflight loads
the explicitly authorized scorer descriptor and configuration schema, then
checks the exact ABI, version, descriptor, configuration, task, input-kind, and
output-kind binding without replaying records. It does not pull an image, start
a container, load a processor or model, initialize CUDA, run inference, create
an output directory, or sign evidence. A successful preflight cannot prevent
later file replacement, so each worker reopens and authenticates the same
content before model preparation and the provider checks it again when scoring.

The machine-readable success and failure format is
`invarlock/evaluation-preflight-v2`. If the policy supplies coupled sample
qualification fields, preflight records the observed schedule count and checks
its minimum. It records the maximum interval width with status
`pending_execution`, because no interval exists before paired execution.

For a valid run request, the host prepares the canonical schedule and launches
one independently configured Docker or Podman worker for each comparison side.
Each worker loads only its side's artifact and support resources, scores the
same authenticated schedule, and returns a closed six-file side result. The
host validates both results, derives the comparison, signs the manifest, and
publishes the evidence directory. Import requests do not launch workers.

| Input | Required | Environment alternative | Purpose |
| --- | --- | --- | --- |
| `REQUEST` | Except setup actions | None | Native v1, captured v2 or frozen-answer judge v3 YAML, or a [workflow plan](#workflow-plan-commands) in JSON with `--workflow-trust`. The parent directory is the request root. |
| `--signing-key PATH` | For signed publication; native run/import requires it | `INVARLOCK_SIGNING_KEY` | Ed25519 evidence-signing private-key file; captured and frozen-answer judge requests permit explicit `--unsigned` |
| `--allow-installed-scorers` | Only for a separately installed scorer | `INVARLOCK_ALLOW_INSTALLED_SCORERS` | Authorize loading and executing the exact installed scorer bound by the request and policy |
| `--runtime-profile FILE` | No | None | Explicit closed JSON runtime settings for run requests; maximum 16 KiB |
| `--runtime-image IMAGE` | Host run unless both sides supply images | `INVARLOCK_RUNTIME_IMAGE` | Local OCI image reference with an embedded or separately supplied digest |
| `--runtime-image-digest DIGEST` | When not embedded in image; recommended explicitly | `INVARLOCK_RUNTIME_IMAGE_DIGEST` | Pinned lowercase OCI `sha256:...` identity |
| `--baseline-runtime-image IMAGE` | No | `INVARLOCK_BASELINE_RUNTIME_IMAGE` | Baseline image override; otherwise the common image is used |
| `--baseline-runtime-image-digest DIGEST` | No | `INVARLOCK_BASELINE_RUNTIME_IMAGE_DIGEST` | Baseline digest override. An explicit common digest must agree with an embedded digest unless overridden |
| `--subject-runtime-image IMAGE` | No | `INVARLOCK_SUBJECT_RUNTIME_IMAGE` | Subject image override; otherwise the common image is used |
| `--subject-runtime-image-digest DIGEST` | No | `INVARLOCK_SUBJECT_RUNTIME_IMAGE_DIGEST` | Subject digest override. The same precedence applies as for the baseline |
| `--container-engine ENGINE` | No | `INVARLOCK_CONTAINER_ENGINE` | `docker` or `podman`; defaults to `docker` |
| `--runtime-device DEVICE` | No | `INVARLOCK_RUNTIME_DEVICE` | Shared device: `cpu`, `cuda`, or `cuda:<index>`; defaults to `cpu` |
| `--baseline-runtime-device DEVICE` | No | `INVARLOCK_BASELINE_RUNTIME_DEVICE` | Baseline override |
| `--subject-runtime-device DEVICE` | No | `INVARLOCK_SUBJECT_RUNTIME_DEVICE` | Subject override |
| `--runtime-entrypoint PROFILE` | No | `INVARLOCK_RUNTIME_ENTRYPOINT` | Shared worker entrypoint: `auto`, `python`, or `nvidia`; defaults to `auto` |
| `--baseline-runtime-entrypoint PROFILE` | No | `INVARLOCK_BASELINE_RUNTIME_ENTRYPOINT` | Baseline entrypoint override |
| `--subject-runtime-entrypoint PROFILE` | No | `INVARLOCK_SUBJECT_RUNTIME_ENTRYPOINT` | Subject entrypoint override |
| `--runtime-cpus DECIMAL` | No | `INVARLOCK_RUNTIME_CPUS` | Per-worker CPU ceiling; defaults to `4` and accepts up to three decimal places |
| `--runtime-memory-mib INTEGER` | No | `INVARLOCK_RUNTIME_MEMORY_MIB` | Per-worker memory ceiling in MiB; defaults to `65536` |
| `--runtime-user UID:GID` | No | `INVARLOCK_RUNTIME_USER` | Numeric non-root worker identity; defaults to `65532:65532` |
| `--fail-on-policy` | No | None | Return a nonzero status after publication if the recorded decision fails or is unavailable. Incompatible with setup and preflight. |
| `--preflight` | No | None | Validate inputs before publication. Native run/import requests emit `invarlock/evaluation-preflight-v2`. Workflow plans may start CPU workers. |
| `--json` | No | None | Emit the selected workflow's versioned status JSON, described below |

Runtime image, device, entrypoint and resource controls apply only to run-mode
requests. Import evidence already records its runtime identity, so `evaluate`
rejects explicit run controls for an import request instead of silently ignoring
them. The command also fails if the request's execution mode changes between
mode detection and full loading.

The five shipped deterministic scorer IDs are available without
`--allow-installed-scorers`; see [scorer extensions](contracts.md#deterministic-scorer-extension).
The flag enables discovery of separately installed scorer code, which must still
match the request and policy bindings.

### Native judge scoring

A native request can select `comparison.metric: judge` with its own rubric,
analysis policy and private collection workspace. `evaluate` captures or imports
the native answers and calls the selected bounded collector, then publishes
judge evidence. Preflight makes no calls; interrupted judging retains its
checkpoint and leaves the final output absent for continuation. Native runtime
resources and artifact authentication still apply. `verify` replays the native
capture and judgments offline using a judge recipient policy; `report` displays
model, runtime, rubric, judge identity, outcomes and uncertainty. The native
local-judge profile requires an already running strict container and executes
all three model roles inline; OCI worker controls do not apply to that route. See the
[judge reference](judge-measurements.md) for the policy and supported profile.

### Captured evaluation controls

For a captured request, set `execution.mode: captured` in
`invarlock/evaluation-request-v2`.

- **Handoff.** Supply `--signing-key` or `INVARLOCK_SIGNING_KEY`.
  For local reporting, `--unsigned` rejects an explicit key.
- **Paths.** Resolve `--baseline-run`, `--subject-run` and `--output`
  relative to the caller. The paths must stay inside the request root.
  Overrides preserve the source identity pins.
- **Work limit.** Set `--max-bootstrap-draws` to control the captured
  comparison budget. The default is 102,400,000 draws. Native resource
  limits stay the same. Captured mode rejects runtime, container and
  scorer extension flags.

For setup, run `evaluate` without a request and choose exactly one action.

| Action | Purpose |
| --- | --- |
| `--init DIRECTORY` | Create a starter. Choose `--example` with `review`, `classification`, `extraction`, `judge` or `native-judge`. |
| `--keygen DIRECTORY` | Generate an Ed25519 key pair in a new directory. |
| `--freeze-cases FILE` | Freeze the cases. Optionally save the canonical set with `--case-set-output FILE`. |

With `--json`, these actions emit `invarlock/evaluation-setup-v1`. They
perform no evaluation and establish no assurance.

`--init` defaults to `review`, with gains, losses and a slower tail
on 80 synthetic pairs. Use `--example classification` for 40 matching pairs.
`--json` changes the setup output only. Both modes create identical files.
If you validate setup JSON, allow `review` in `details.example`. Scripts
that rely on the smaller fixture can select it explicitly.

```bash
invarlock evaluate --init matching --example classification --json
```

```bash
invarlock evaluate --freeze-cases cases.json --case-set-output frozen-cases.json --json
```

When `comparison.metric: judge` is selected, captured requests use the judge
recipe, private workspace and optional retained measurements. Preflight and
evaluation return judge result envelopes; `--max-bootstrap-draws` does not apply.
Without retained measurements, judging uses the installed collector under the
recipe's explicit budgets. Verification uses a judge recipient policy.

Deterministic captured preflight emits `invarlock/evaluation-preflight-v3`; captured publication
emits `invarlock/evaluation-result-v2`. The
[captured-results guide](../user-guide/captured-results.md) gives the request,
complete trust profile, and output fields. `--fail-on-policy` applies after either
native or captured publication. The success JSON still describes publication.
The gate exits `0` for `pass`, `7` for `fail`, `regression` or
`insufficient_evidence`, and `2` for an unavailable or unknown decision.
It cannot be combined with preflight or setup actions.

### Reusable runtime profiles

Use `--runtime-profile runtime.json` to reuse local runtime settings without
putting host resources into the signed request schema. Profiles are explicit:
there is no automatic file discovery. Import requests reject this option.

```json
{
  "format": "invarlock/runtime-profile-v1",
  "runtime": {
    "engine": "docker",
    "image": "registry.example/runtime@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "device": "cpu",
    "entrypoint": "auto",
    "cpus": "4",
    "memory_mib": 65536,
    "user": "65532:65532"
  },
  "subject": {
    "device": "cuda:0"
  }
}
```

`format` and the `runtime` object are required. `baseline` and `subject` are
optional objects accepting only `image`, `image_digest`, `device`, and
`entrypoint`. The common `runtime` object also accepts `engine`, `cpus`,
`memory_mib`, and `user`. Every value is a nonempty string except `memory_mib`,
which must be a positive JSON integer; `cpus` is a decimal string. Existing OCI
validation still enforces pinned local images, supported devices and
entrypoints, resource limits, and a non-root user. Profiles cannot authorize
network access, signing keys, or installed scorers.

For each side's field, all run requests use this precedence:

1. Explicit side-specific command-line option.
2. Explicit common command-line option.
3. Side-specific profile value.
4. Common profile value.
5. Side-specific environment variable.
6. Common environment variable.
7. The existing default.

Engine and resource fields use the applicable common steps. Without a profile,
the profile steps are omitted. Explicit common command-line options now take
precedence over side-specific environment variables even without a profile. This
corrects the former no-profile ordering; there is no legacy precedence mode. Image and digest
are resolved independently: if an overridden image embeds a digest that
conflicts with the selected separate digest, the command fails and asks you to
update the matching value. It never silently repairs the mismatch.

The engine executable is selected from the same environment snapshot as the
settings. Later changes to `PATH` do not select a different Docker or Podman
executable. An engine absent during resolution remains unavailable for that run.

Profiles must be regular, non-symlink files of at most **16 KiB**. This is a
configuration-file limit. Unknown fields, duplicate JSON keys, non-finite
numbers, and invalid value types are rejected. Run `evaluate REQUEST
--runtime-profile runtime.json --preflight` to validate the complete effective
launch before execution. Preflight text output shows the profile SHA-256,
resolved side settings, resource limits and each setting's origin. Existing
preflight JSON and signed request/evidence formats do not change.

The signing key must be a real regular file. The request and every referenced
input must remain beneath the request root. Keep the signing key in a separate,
caller-controlled location. It remains in the host process and is never mounted
into either worker. The output destination must not already exist.

Run-mode `comparison.dataset` is a digest-pinned local JSONL object. The
transaction verifies the source bytes and deterministically prepares the
canonical ordered schedule. Import-mode `comparison.dataset` is the canonical
schedule path and must match `execution.schedule`.

Each OCI worker uses its selected local image only (`--pull=never`), disables
networking, uses a read-only container root, drops capabilities, enables
`no-new-privileges`, bounds process count, and receives a temporary filesystem.
The launcher also applies the caller-owned CPU and memory ceilings and numeric
non-root identity above. Submitted request data cannot relax these host
controls.
The job description, canonical schedule, side artifact, and closed support
resources are mounted read-only. Only an isolated side-output directory is
writable. The worker never receives the other side's artifact or the signing
key.

Each provider's validated `timeout_seconds` setting remains a per-record
deadline. The host derives an additional worker-process deadline from that
value and the authenticated schedule size, including two timeout intervals for
startup and cleanup, with a final 24-hour cap. On expiry it stops the container
by its engine-issued ID, escalates to a kill when necessary, and reports a
failed side instead of waiting indefinitely.

CPU workers add no GPU mapping. `--runtime-device cuda` or a per-side CUDA
override exposes the selected GPU to that worker; it does not add CUDA support
to a CPU-only image. Use an image built from `runtime/Dockerfile.cuda` for the
canonical x86_64 CUDA Hugging Face runtime. Two CPU workers may run in parallel.
Two workers on distinct explicit indexes such as `cuda:0` and `cuda:1` may also
run in parallel. Generic CUDA selection, a shared explicit index, or a CPU/CUDA
pair runs sequentially so two workers do not contend for one GPU.

The `auto` entrypoint profile selects `nvidia` for TensorRT-LLM and `python` for
the other first-party providers. Explicit per-side profiles are available when
an authenticated image requires one of those known launch forms.

For native pack-v1 evaluation, text success output identifies the published
directory. JSON success output contains `format_version`, `ok`, `comparison_id`,
`evidence`, and the immutable
`pack_manifest_digest` calculated from the canonical manifest bytes before
publication. JSON failures use the same format version with `ok: false` and an
`errors` array.

```json
{
  "comparison_id": "cmp-...",
  "evidence": "artifacts/evidence",
  "format_version": "invarlock/evaluation-result-v1",
  "ok": true,
  "pack_manifest_digest": "sha256:..."
}
```

The displayed evidence path is the host-side destination from the request.
Treat it as an opaque location. The manifest digest, rather than the path name,
binds automation to the exact pack produced by this evaluation; the signed
manifest carries the comparison identity.

Preflight success reports the mode, relative output destination, schedule and
policy digests, record count, providers, completed check classes, and run-mode
runtime-image digests. `runtime_resources` appears in `checks` when both sides
were resolved against the inspected image digests; optional provider hooks also
authenticate schedule-bound resources. Preflight removes predictable configuration failures;
it cannot prove that a backend will initialize, that inference will finish, or
that the comparison will pass policy. Those claims require the real evaluation
and independently verified evidence.

## Recover from common errors

| What happened | What to do |
| --- | --- |
| No request was found | Check the path from your current directory. Use `--init` with a new directory for a working example. |
| The evidence destination exists | Keep that run. For a captured request, pass a fresh `--output` path inside the request directory. |
| A report file already exists | Choose a new file outside the evidence directory. Keep any outputs already written. |
| A manifest is missing | Point `report` at the evidence directory itself, such as `demo/artifacts/evidence`. |
| Verification needs a policy | For signed evidence, obtain the approved recipient inputs independently. For unsigned evidence, use `report` for local inspection. |

## `verify`

```text
invarlock verify EVIDENCE \
  --trust-profile PATH \
  --receipt verification.receipt.json \
  [--json]
```

For native exact match, normalized NLL or a deterministic extension, use
this `invarlock/trust-inputs-v1` profile. Replace every `sha256:...` with
an independently approved digest. For native judge evidence, use the
[judge recipient policy](judge-measurements.md#replay-authentication-and-acceptance).

```json
{
  "allow_installed_scorers": false,
  "anchors": {
    "baseline_artifact_digest": "sha256:...",
    "baseline_runtime_digest": "sha256:...",
    "evidence_signer_fingerprint": "sha256:...",
    "request_digest": "sha256:...",
    "schedule_digest": "sha256:...",
    "subject_artifact_digest": "sha256:...",
    "subject_runtime_digest": "sha256:..."
  },
  "format": "invarlock/trust-inputs-v1",
  "policy": {"path": "acceptance.json"},
  "verifier": {
    "identity": "release-verifier",
    "signing_key_path": "verifier.pem"
  }
}
```

Policy and key paths resolve relative to the profile. The loader rejects
absolute paths, traversal, symlinks, duplicate members, unknown fields,
missing files, and malformed anchors. Environment variables do not override a
profile. Supplying any explicit trust-anchor option with `--trust-profile` is
an error. The profile, its policy, and its verifier key must remain outside the
submitted evidence directory. The canonical profile digest is included in the
signed receipt.

For captured evidence, choose one of two ways to supply the trust inputs.

- **Profile.** Use `invarlock/trust-inputs-v2` with `kind: captured`.
  Include `baseline_run_digest`, `subject_run_digest`, `request_digest`
  and `evidence_signer_fingerprint`, plus the policy and verifier fields.
  See the [complete captured profile](../user-guide/captured-results.md#signed-handoff).
- **Individual options.** Supply `--expected-baseline-run` and
  `--expected-subject-run` alongside the policy, request, signer and
  verifier options. The run digests can also come from
  `INVARLOCK_EXPECTED_BASELINE_RUN` and `INVARLOCK_EXPECTED_SUBJECT_RUN`.

Both paths require the request digest. Captured inputs exclude native
runtime anchors and installed scorer authorization. Keep the two anchor
families separate. With either path the recipient can set
`--max-bootstrap-draws` as a local work limit. It grants no trust.

For native deterministic evidence, supply `request_digest` when either side
uses `llama_cpp` or `vllm_offline`. Other native providers allow omission.
Record it from the execution-free `evaluate --preflight --json` result
after reviewing the normalized request.

For systems that already keep each anchor separately, the equivalent explicit
form remains available:

```text
invarlock verify EVIDENCE \
  --policy PATH \
  --expected-baseline-artifact sha256:... \
  --expected-subject-artifact sha256:... \
  --expected-schedule sha256:... \
  --expected-baseline-runtime sha256:... \
  --expected-subject-runtime sha256:... \
  --expected-signer sha256:... \
  [--expected-request-digest sha256:...] \
  --receipt verification.receipt.json \
  --verifier-signing-key verifier.pem \
  --verifier-identity release-verifier \
  [--allow-installed-scorers] \
  [--json]
```

Native and captured directory-pack verification treats the bundle as untrusted,
requires all acceptance anchors from the caller, and writes a signed receipt
outside the bundle. Judge verification has an optional signed receipt, as
described under [Frozen-answer judge evidence](#frozen-answer-judge-evidence).

The following table describes native pack-v1 verification. With a trust profile,
the profile supplies the trust fields; the explicit alternatives are not also
required. Judge and evidence-set inputs use their separate policies.

| Input | Required | Environment alternative | Meaning |
| --- | --- | --- | --- |
| `EVIDENCE` | Yes | None | Existing readable evidence-pack directory |
| `--trust-profile PATH` | Preferred trust-input form | None | Closed verifier-owned policy, anchors, identity, key path, and scorer authorization |
| `--policy PATH` | Yes | `INVARLOCK_POLICY` | Independently sourced policy bytes |
| `--expected-baseline-artifact DIGEST` | Yes | `INVARLOCK_EXPECTED_BASELINE_ARTIFACT` | Approved baseline artifact-identity digest |
| `--expected-subject-artifact DIGEST` | Yes | `INVARLOCK_EXPECTED_SUBJECT_ARTIFACT` | Approved subject artifact-identity digest |
| `--expected-schedule DIGEST` | Yes | `INVARLOCK_EXPECTED_SCHEDULE` | Approved canonical schedule digest |
| `--expected-baseline-runtime DIGEST` | Yes | `INVARLOCK_EXPECTED_BASELINE_RUNTIME` | Expected baseline outer-image digest |
| `--expected-subject-runtime DIGEST` | Yes | `INVARLOCK_EXPECTED_SUBJECT_RUNTIME` | Expected subject outer-image digest |
| `--expected-signer FINGERPRINT` | Yes | `INVARLOCK_EXPECTED_SIGNER` | Expected Ed25519 evidence-signer fingerprint |
| `--expected-request-digest DIGEST` | For `llama_cpp` or `vllm_offline` on either side | `INVARLOCK_EXPECTED_REQUEST_DIGEST` | Approved normalized-request digest, including provider backend and execution settings |
| `--receipt PATH` | Yes | None | New receipt path outside the pack |
| `--verifier-signing-key PATH` | Yes | `INVARLOCK_VERIFIER_SIGNING_KEY` | Independent verifier Ed25519 private key |
| `--verifier-identity TEXT` | Yes | `INVARLOCK_VERIFIER_IDENTITY` | Stable verifier name placed in the receipt |
| `--allow-installed-scorers` | Only for a separately installed scorer | `INVARLOCK_ALLOW_INSTALLED_SCORERS` | Independently authorize loading and replaying the exact installed scorer pinned by the request and policy |
| `--json` | No | None | Emit one compact verification result |

Use either `--trust-profile` or all explicit trust-anchor options, never both.
`--receipt` has no environment alternative. The destination must be outside
the evidence directory and must not already exist.

Verification checks the closed manifest, evidence signature, checksums,
inventory, approved artifact and schedule identities, all input and evidence
references, normalized request, schedule, runtime manifests and provider
sidecars. For `llama_cpp` and `vllm_offline`, it also checks the approved
request digest and its artifact, backend and execution bindings. It checks
record order, input digests, derived paired scores, the canonical comparison
report and the policy verdict. The verdict includes any configured
record-count, interval-width and exact-match side-accuracy qualification.
A verdict of `fail` is a valid, integrity-checked result but is not command
success.

An installed scorer is executable code. The flag does not authorize an
arbitrary scorer: discovery still requires the exact scorer ID, ABI, version,
descriptor digest, configuration digest, task, and policy pins bound by the
transaction. Evaluation and independent verification must authorize and load
the same scorer identity separately.

For native evidence, `--json` emits `invarlock/evidence-pack-verify-v1`, the
signed-receipt path, verifier identity, and `pack_manifest_digest`. That digest is the same immutable
manifest identity signed into the receipt. Exit status `0` means the evidence
passed both integrity and policy verification. Any nonzero status must be
treated as rejection.

The result distinguishes integrity from acceptance. For example, a correctly
signed and internally consistent pack can have `integrity_ok: true`,
`policy_verdict: "fail"`, and `ok: false`. See [Reports and
receipts](reports.md#verification-result) for the complete field matrix.

## `report`

```text
invarlock report EVIDENCE [--compare-with EARLIER_EVIDENCE] [--html report.html] [--markdown report.md] [--junit results.xml] [--insights findings.json] [--explain] [--case-id ID]... [--json]
invarlock report EVIDENCE --package DIR --review-context FILE [--retained-receipt FILE [--receipt-expectations FILE]] [--include-scored-answers] [--json]
```

For native and captured directory packs, `report` checks the closed inventory,
checksums, reference digests, canonical JSON and embedded signature when signed,
then renders `reports/evaluation.report.json` without a full comparison replay.
Judge and evidence-set reports replay the retained judge measurements and
show whether a judge signature is present. Use `verify` to authenticate
that signature against the recipient's policy. Rendering an individual
report does not perform recipient acceptance. Package mode can authenticate
a retained receipt snapshot against independent expectations.

The default text view, HTML and Markdown include [case changes and resource
comparisons](reports.md#investigate-the-observed-change) when the evidence
supports them. HTML adds offline search and filters. No extra settings or model
calls are needed.

With paired records, look for recurring answer changes, groups with high
regression rates, shared sources and suggested regression test IDs. When
timings are available, the report also compares changes per case with the
overall mean. Run `invarlock report evidence/ --html review.html` for
side-by-side differences and charts. Answer and field labels keep raw values
out of the case index.

| Input | Required | Meaning |
| --- | --- | --- |
| `EVIDENCE` | Yes | Existing readable evidence-pack directory |
| `--html PATH` | No | Write a new self-contained HTML report outside the pack |
| `--markdown PATH` | No | Write Markdown outside the pack |
| `--junit PATH` | No | Write policy checks as JUnit XML outside the pack. Advisory judge metrics appear as skipped. |
| `--explain` | No | Show the full comparison, checks and evidence bindings |
| `--case-id ID` | No | Inspect a retained case in any evidence family. Repeat for up to 50 unique IDs |
| `--insights PATH` | No | Write local findings, all available case outcomes, measurements and retest IDs as JSON |
| `--compare-with EARLIER_EVIDENCE` | No | [Follow matched cases or identify repeated observations](reports.md#follow-cases-across-two-comparisons) in two signed native exact-match or two signed captured packs. Keep outputs outside both packs. |
| `--review-context PATH` | With `--package` | Read separately attributed client context |
| `--package PATH` | With `--review-context` | Publish a new client handoff directory and ZIP |
| `--retained-receipt PATH` | Optional with `--package` | Attach a matching historical receipt. Authentication also requires `--receipt-expectations`. |
| `--include-scored-answers` | Optional with `--package` | Show short expected, baseline and candidate answers on **Changed answers**. Use only for text cleared for sharing. |
| `--receipt-expectations PATH` | Optional with `--retained-receipt` | Authenticate the snapshot using independent family-specific expectations |
| `--json` | No | Emit one compact machine-readable rendering result instead of the text view |

Package mode requires `--review-context` and `--package` together and cannot mix
with individual report outputs, `--compare-with`, `--explain` or `--case-id`. It publishes a complete
new directory only after preparation and source checks. The ZIP includes the
original evidence even when **Changed answers** shows only case IDs. Review
the original records before sharing the archive. With `--json`, success
returns `invarlock/client-review-package-v1`, `ok`, `kind`, `output`, `brief`,
`archive`, `evidence_statement_sha256` and `recipient_verification` (`not_performed`,
`authenticated_acceptance` or `authenticated_rejection`). Successful rendering
exits 0 even for a recorded or authenticated rejection.
Failure returns the same format identifier, `ok: false` and `errors`, with exit 2.
See [client review packages](../user-guide/client-handoff.md) for context fields,
output contents and recipient instructions.

For individual reports, every output option refuses to overwrite an existing file. By default, `report`
emits the text view to standard output and prints the written path when HTML is
requested. With `--json`, it instead emits one compact
`invarlock/evidence-report-v2` object for native and captured evidence, for every
output selection. It contains `kind`, `ok`, `pack_manifest_digest`,
`requested_outputs`, `written_outputs`, `failed_output`, and `errors`.
Judge reports emit `invarlock/judge-evidence-report-v1` with `kind: judge`
and `evidence_digest`; evidence-set reports emit
`invarlock/evidence-set-report-v1` with `kind: evidence_set` and `index_sha256`.
Both include output maps and their scoped report facts. These formats do not
reuse the native manifest identity field.

All destinations are checked up front; a later write failure leaves earlier
completed outputs accurately listed. There is no automatic receipt discovery.
Unsigned captured reports remain explicitly local, without independent assurance.

Judge evidence and evidence sets show the first 50 case IDs by default. Repeat
`--case-id` to render any specific retained cases in HTML or in the expanded
text/Markdown view produced by `--explain`. Selection changes presentation only;
the report still covers the complete retained measurement set. Native and
captured reports also accept retained IDs. Interactive HTML search covers the
full retained case list for each indexed metric.

Use `--insights findings.json` for data to work with locally. The export
includes evidence identity, recorded decisions, checks, group counts and
retained case outcomes. For judge comparisons, `metrics[].judge_consistency`
includes observed disagreement and any sensitivity to the number of ratings.
Filters and case selections leave this file unchanged.
The separate `--json` result describes the reporting operation and any files
written. Both options can be used together. Review IDs and labels before
sharing the findings. See [case investigation](reports.md#investigate-the-observed-change).

The expanded captured text view (`--explain`), HTML and Markdown include both run
IDs, complete-run digests, attributed artifact digests and evaluator source
identities in their technical details. The comparison context also shows the
recorded model, workflow, dataset and prompt metadata when supplied. These
details identify what was compared without changing the report's assurance.

Hosted runs use `execution.mode: captured`, `artifact_digest: null` and explicit
service identity. Their complete-run pins cover the service configuration,
harness and observation window. They do not use native artifact or runtime
anchors. Captured `evaluate` consumes supplied service records; it does not
execute a hosted service. Offline verification does not refresh that observation.
See [hosted requalification](../user-guide/hosted-service-requalification.md).

Reporting does not accept independent artifact, schedule, policy, runtime, or
signer anchors and does not issue a verification receipt. It is therefore a
safe renderer, not a substitute for `invarlock verify`.

## Text and JSON output

Core text output separates operation completion, recorded policy result and
independent verification. `evaluate` prints `Evidence created` and the recorded
policy result. Publishing a policy failure exits `0` unless you request a
nonzero exit with `--fail-on-policy`. Publication does not establish
recipient acceptance. Preflight shows the mode, paired record count,
destination and number of validated checks without running models or
publishing evidence.

`verify` distinguishes an authentic policy rejection from evidence integrity or
input failures. On policy rejection, it shows failed checks with observed and
required values and the signed receipt location. Diagnostic text is rendered
literally, including brackets in signer fingerprints and paths.

`report` opens with the recorded policy result, then shows the metrics, checks
that need attention and a next step. For a single supported comparison, the
opening describes the observed difference. Match counts can move in both
directions even when accuracy stays the same. A loss increase is worse.
The interval and the configured limit explain the change check. Other
requirements can still prevent a pass. Use `--explain` for the full terminal
report with detailed evidence bindings. Selecting cases with `--case-id`
also keeps the detailed presentation. The concise terminal view does not
shorten exported Markdown, HTML or JUnit files. A successful render says
nothing about recipient acceptance or release approval.
For native, captured, judge and evidence-set reports, `--json` emits a rendering
result object on success or an application error object with `ok: false`
and `errors` on failure. See [workflow plan commands](#workflow-plan-commands)
for the verified profile and output errors. Native evaluate and verify
JSON contracts are unchanged; captured evaluation and verification use v2 result
formats. CLI syntax, option and path-validation failures
that occur before the command handler still use usage diagnostics on stderr and
exit `2`; `--json` does not convert those parser errors into result objects.
The [schedule qualification mode](#qualify-workflow-schedules) handles
its own argument errors as verification failures.

Runtime resources and explicit trust anchors are grouped separately in command
help. Grouping changes presentation only; flag defaults and environment-variable
resolution remain unchanged.

## Exit and write behavior

Check the exit status and the output separately. `evaluate --fail-on-policy`
can return `7` after publishing a complete pack. `verify` can sign a rejection
receipt. A later report write can fail after earlier files were written.
Verification and reporting leave the pack unchanged. All output destinations
must be new.

| Status | Public meaning |
| --- | --- |
| `0` | The requested operation succeeded. Workflow verification can succeed even when the policy rejects the change. |
| `1` | A verified schedule comparison found a change or insufficient evidence, or an operation reported a write failure |
| `2` | Invalid invocation, missing trust input, request/evaluation failure, or high-level verification/report rejection |
| `4` | Native format error, captured structural or contract error, or a judge, evidence-set or workflow verification failure (including mismatched shared inputs for a set) |
| `6` | Native integrity failure or captured binding or source integrity failure |
| `7` | Completed native or captured policy rejection, verified but unaccepted judge or evidence-set result, or evaluation policy gate after publication |
| Other nonzero | A lower-level evidence-pack status surfaced by a transaction; reject and inspect machine output |

Do not build automation that accepts a particular nonzero value. The
lower-level `EvidencePackStatus` enum has finer internal categories, while the
public transaction may normalize a precondition failure to `2`. Automation
should require status `0` and the expected output. Require `ok: true`
when the format has that field. To gate a workflow review on policy,
require both `verified: true` and `policy_result: pass`. The owner records
the release decision separately. The profile leaves `owner_decision` null.
For schedule qualification require `verified: true` and `result: qualified`.

## Automation pattern

This example assumes the request writes `artifacts/evidence`. Stop if
evaluation fails so a previous run cannot supply the verification input.
Use new filenames for both JSON results. The shell redirects each command’s
output separately.

```bash
invarlock evaluate request.yaml \
  --signing-key evidence-signer.pem \
  --runtime-image registry.example/invarlock-runtime-cuda@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa \
  --runtime-image-digest sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa \
  --container-engine docker \
  --runtime-device cuda \
  --json > evaluation.json || exit "$?"
invarlock verify artifacts/evidence \
  --policy policy/acceptance.json \
  --expected-baseline-artifact sha256:... \
  --expected-subject-artifact sha256:... \
  --expected-schedule sha256:... \
  --expected-baseline-runtime sha256:... \
  --expected-subject-runtime sha256:... \
  --expected-signer sha256:... \
  --receipt receipts/verification.json \
  --verifier-signing-key verifier.pem \
  --verifier-identity release-verifier \
  --json > verification.json
```

The `aaaaaaaa...` value above is illustrative and must be replaced. Ellipses in
the verification command are placeholders, not valid digests. Fingerprints and
all verifier anchors use `sha256:` plus 64 lowercase hexadecimal characters.
Artifact anchors identify the canonical provider artifact-identity bytes, not
a path or mutable model name. The schedule anchor identifies the exact
canonical schedule bytes. Obtain both through a verifier-controlled handoff,
not from the submitted evidence pack. Provider settings and local JSONL source
hashes use bare lowercase 64-character values where their schemas require
them. Keep the receipt and optional HTML report outside the immutable evidence
directory.

See [Environment variables](environment.md) for the complete small CLI and
runtime inventory.

## Frozen-answer judge evidence

The versioned judge request uses the same `evaluate`, `verify` and `report`
commands. See [judge measurements](judge-measurements.md) for import preflight,
bounded reports and independent recipient policy verification. Judge
verification returns an unsigned local result. `--receipt` requires both
`--verifier-signing-key` and `--verifier-identity` and writes a separately signed
judge receipt outside the evidence. Its JSON `ok` field is true only when
`accepted` is true.


## Combined evidence sets<span id="deterministic-and-judge-evidence-sets"></span>

Use the existing `evaluate` requests for each component, then index the two
packs and run `verify` with an independent composition recipient policy.
`report` shows their metrics together. Both components must bind the same
original runs and case set; their statistical methods retain separate meanings.
See [combined evidence sets](evidence-sets.md) for commands, policies and exit codes.

## Related documentation

- [Environment variables](environment.md) lists supported secret, anchor, and
  runtime inputs.
- [Python API](api-guide.md) exposes the same transactions to embedding
  applications.
- [Evaluation lifecycle and failures](lifecycle.md) explains write boundaries and retry
  behavior.
- [Reports and receipts](reports.md) defines JSON results and formatted reports.

## Workflow plan commands

New example plans use v2. On `verify` or `report`, a pending critical
grade identifies a subject observation that still needs resolution.
The CLI preserves the policy of a verified older plan. Check the
[version differences](compatibility.md#workflow-review-compatibility)
before relying on a historical pass.

For [workflow reviews](../user-guide/workflow-review.md), select
`evaluate PLAN --workflow-trust TRUST`. Add `--preflight` to inspect
capacity or `--signing-key KEY` to collect. For local deployments the
default runs preflight, collects both deployments, runs the planned checks
and judge stage, then publishes. Plans with a [hosted deployment](#hosted-workflow-collection)
require separate stages. Run `assess` or `mask` separately for external inputs.
Use `--workflow-stage storage --json` with just the plan and
`--workflow-trust` to project package and journal sizes offline. It
checks the approved inputs without starting workers, opening a journal
or requesting a signing key. Check `storage_warning` in the result.
For expanded checkpoints a warning can flag escaped text or repeated tool
observations even when the original numeric projections fit. Check both
individual pages and total storage before starting collection.

For masked panels, both storage and preflight can return `masked_tasks`.
Check its `warning` and `largest_file_bytes` separately. Use
`--workflow-stage mask` after collection to create the private assignments.
Return complete signed ballots before running `--workflow-stage judge`.
See [assign reviewers](../user-guide/workflow-review.md#assign-reviewers).
Use `report --explain` to inspect individual marks and the whole-answer
decision in the context of the verified evidence.

Run `--preflight` with materialized artifacts before inference. Local
models use CPU workers to check artifacts and count rendered deployment
inputs. The deployment checks run serially by default. Add
`--parallel-preflight` to run them concurrently.
In `--preflight --json`, compare each deployment's requested `concurrency`
with the [response frame ceiling](contracts.md#workflow-plan-and-review)
in `effective_concurrency`. A continuous stage that ran the scheduler
reports its observed peak in `scheduler.peak_requests`.
Above 64 requested slots, also check the
[token and queue limits](api-guide.md#workflow-review-api)
in `max_opening_concurrency` before allocating a GPU.

For separately operated checks, use `--workflow-stage assess --output DIR`
after both deployments. It reads the authenticated journal and writes one
private request per assessment to a fresh directory without a signing
key. Supply signed observations in `assessments/` under `--resources`
before running the checks stage. See the [assessment API](api-guide.md#separate-checkers).
A multi-volume review uses the same commands on the root directory.

Collection stages are `baseline`, `subject`, `mask`, `checks`, `judge`
and `publish`. `--resources`, `--journal` and `--output` select worker
inputs, persistent storage and the final directory. `--max-batches`
limits new batches in a deployment, checks or judge stage. With
`continuous-v1` this limit counts new session or trial slots.
Resume with the same inputs. For a single continuous
deployment or judge stage, `--workflow-control FILE` reads a host-owned
[drain and cancellation file](../user-guide/workflow-review.md#control-continuous-collection).
Check `complete` before switching stages.

Only `--workflow-stage checks` accepts `--check-workers N` (1–16, default 1).
It bounds simultaneous software checks in one admitted batch. Individual
isolated test runs and the recorded order stay the same.

Use `verify DIRECTORY --trust-profile TRUST` or
`report DIRECTORY --trust-profile TRUST --html FILE --insights FILE`.
For workflow evidence, `verify` also accepts either or both output options
and renders from its single verification. Choose distinct new output files
outside the evidence directory.

Use `report DIRECTORY --trust-profile TRUST --explain` to see
[per-variant findings and paired usage](../user-guide/workflow-review.md#explain-a-result).
The option adds an advisory `explanation` to `--json` and `--insights` and
includes the details in HTML and terminal views. It does not change
verification, exit status, the signed profile or the policy decision.

To focus a workflow report, repeat `--case-id WORKFLOW/SCENARIO/VARIANT`
for up to 50 distinct IDs from the verified review. The terminal keeps
all workflow summaries and critical warnings. HTML opens the selected
rows. HTML and JSON retain **all** variants. Selection provides no
redaction. Unknown or duplicate IDs fail before report files are written.

For an independent signed receipt provide `--receipt`, `--verifier-identity`
and `--verifier-signing-key` together to `verify`. All three commands accept
`--json`. When verification and all requested writes succeed, `verify` and
`report` exit zero and return the profile even for `regression` or
`insufficient_evidence`. Verification failures, invalid case selections
and rejected destination checks exit 4 with `verified: false` and `error`.
An invalid workflow evaluation exits 2.
`evaluate --fail-on-policy` exits 7 after publication for a non-pass.

If a requested file fails during output after verification, the command
stops at that file and exits 1. The JSON summary has `ok: false`,
`verified: true`, the original `policy_result`, `owner_decision: null`,
`synthetic` and `error`. The `requested_outputs` and `written_outputs`
arrays list only the outputs you requested, in order (`receipt`, `html`,
`insights`). Only confirmed writes appear in `written_outputs`.
`failed_output` names the unconfirmed file. A failed final filesystem
check can leave a file at that destination. Inspect it before retrying.

In the profile, `completed` counts returned answers and `missing` counts
unavailable grades. A session that ends at a length, token, turn or call
limit without a final answer earns zero on an unrated workflow.
An infrastructure failure before an answer leaves the grade unavailable.

### Hosted workflow collection

For `hosted_chat`, start with
`invarlock evaluate PLAN --workflow-trust TRUST --preflight --json`.
This makes no service calls and needs no permit or service credentials.
Under `deployments`, each hosted side reports `max_calls` and estimates
input tokens from request bytes plus overhead, including any
[native function declarations](../user-guide/workflow-review.md#use-native-functions-on-openrouter).
Preflight cannot confirm
the service's token count or availability.

**Collection sends the visible conversation to the service and can incur
charges.** Only after approval, supply `--workflow-trust TRUST`, a host
signing key, exactly one `--workflow-stage baseline` or
`--workflow-stage subject` and one `--workflow-service FILE` to `evaluate`.
The [service permit](../user-guide/workflow-review.md#authorize-one-hosted-side)
is a JSON file of at most 4,096 bytes with exactly these fields.

| Field | Required value |
| --- | --- |
| `format` | `invarlock/workflow-service-permit-v1` |
| `plan` | Approved plan digest from the independent trust file |
| `side` | The selected hosted deployment, `baseline` or `subject` |
| `max_calls` | Integer covering at least the full preflight maximum for this side, even on resume or with `--max-batches` |

The plan allows one request per fixed variant and up to `limits.calls + 1`
per tool variant, including a final reply. A larger permit cannot increase
that limit. Enforce spending limits separately. Collection also requires
[network access and the service credential](environment.md#hosted-workflow-collection).
Omit the permit for all other stages. Offline `verify` and `report` check
the signed observations without contacting the service. A verifier
receipt records that check and cannot authorize another collection.

### Qualify workflow schedules

Use a [recipient requirements file](contracts.md#workflow-schedule-qualification)
as the positional argument and supply each named review exactly once.

```bash
invarlock verify approved/requirements.json \
  --workflow-run serial=serial/evidence \
  --workflow-run batch=batch/evidence --json
```

Supply 2 to 32 runs, each with `--workflow-run NAME=DIRECTORY`. Names
start with a letter and allow up to 64 ASCII letters, digits, underscores
or hyphens in total. Each directory must contain the published review.
The requirements supply separate trust inputs for each name. This
read-only mode accepts `--json` and excludes policy, trust profile,
rendering and receipt options.

| Exit | `verified` | Meaning |
| --- | --- | --- |
| 0 | `true` | `qualified` for the supplied requirements |
| 1 | `true` | `changed` or `insufficient_evidence`. Inspect `result` to distinguish them. |
| 4 | `false` | Invalid schedule options, requirements, run mapping or evidence. Reject the comparison. |

Qualification leaves `owner_decision` unset. Inspect the individual
workflow outcomes even when every schedule matches.

# Python API

> **Reference**
>
> **Surface:** The Python API exported by `invarlock.engine`.
>
> **Stability:** Documented exports are public. Undocumented `invarlock.*`
> imports remain internal.
>
> **Use this page when:** Loading a request, running a comparison, checking a
> receipt or integrating a provider in Python.

Use `invarlock.engine` to embed the paired evaluation engine. Modules that
encode or decode individual bundle files remain internal unless explicitly
documented.

## Stable exports

The facade deliberately groups these stable surfaces:

| Surface | Exports |
| --- | --- |
| Client handoffs | `build_client_review`, `export_client_review`, `ClientReviewError`, `CLIENT_REVIEW_CONTEXT_FORMAT_V2` |
| Transactions | `evaluate_request_file`, `verify_evidence`, `render_evidence`, native/captured receipt verification, judge verification and signed judge receipts, acceptance attestations |
| Request | `load_evaluation_request`, `EvaluationRequest`, `EvaluationRequestError` |
| Captured authoring | `CapturedEvaluationRequest`, `make_run`, `load_run`, `write_run`, `run_digest`, `physical_file_digest`, `freeze_case_set`, `case_set_digest`, `validate_run_case_set`, `compare_runs`, `comparison_policy_digest`, `normalize_captured_request`, `captured_request_digest`, `EvaluationRecordsError`, `DEFAULT_MAX_BOOTSTRAP_DRAWS` |
| Evaluator scorer inputs | `CapturedSourceRequest`, `CapturedJudgeRequest`, `capture_evaluator_run`, `evaluator_input_capabilities`, `prepare_evaluator_judge`, `import_judge_sources` |
| Trust profiles | `load_trust_inputs`, `TrustInputs`, `CapturedTrustInputs`, `TrustInputsError` |
| Results and errors | Evaluation, verification, reporting, receipt, and evidence-pack result types |
| OCI host execution | Per-side launch values, host executor, and environment-backed launch resolution |
| Provider ABI | ABI constant, provider/session protocols, capabilities, runtime specs/resources/context, resolver protocols, batches, identities, receipts, and observations |
| Runtime-import authoring | Strict JSONL record loading, typed observation and receipt builders, complete side publication/reload, and verifier-derived paired-record publication |
| Scorer extension | ABI constant, descriptor and binding types, replay protocol and request/result types, explicit registry, and binding/result builders |
| Evaluator qualification | `qualify_evaluator_export`, `EvaluatorQualificationResult`, `EvaluatorQualificationError`, and four format constants |
| HF identity | `checkpoint_tree_sha256`, `hf_tokenizer_contract_sha256` |
| Captured subject identity | `digest`, `validate_service_identity`, `evaluated_subject_digest` |

Imports from other `invarlock.*` modules are not stable merely because they are
importable. Use the facade for transactions; separate documented imports cover
[advisory helpers](#advisory-python-helpers) and the provider protocol in
[Runtime providers](runtime-providers.md).

The captured evaluation helpers are part of the documented SDK for
captured-result comparisons. They expose normalized run construction and loading,
multi-metric comparison, evidence publication, independent verification, and
scoped receipt handling through the same evaluation transaction surface. Their
evidence and recorded-score semantics are described in [evaluation records](evaluation-records.md).

## Advisory Python helpers

These documented imports sit outside the transaction facade and do not authorize
acceptance. They are not automatically added to comparison reports.

| Import | Call and scope |
| --- | --- |
| `invarlock.diagnostics.spectral_observation` | `spectral_observation(values, *, rank_limit=None)` summarizes a matrix. The optional rank limit estimates [minimum absolute Frobenius error for a linear bottleneck](../user-guide/diagnostics.md#estimate-the-error-of-a-linear-bottleneck). |
| `invarlock.diagnostics.rmt_observation` | `rmt_observation(values, *, method="covariance", max_gram_bytes=134217728)`; requires the NumPy diagnostics extra and a finite two-dimensional array with at least two rows and one varying column |
| `invarlock.diagnostics.moe_drop_observation` | [Measure lost gate mass and dropped expert outputs](../user-guide/diagnostics.md#measure-capacity-drops) with `moe_drop_observation(gate_weights, delivered_weights, *, expert_output_l2=None)` |
| `invarlock.diagnostics.moe_routing_observation` | [Compare sparse expert assignments](../user-guide/diagnostics.md#compare-mixture-of-experts-routing) with `moe_routing_observation(reference_ids, reference_weights, subject_ids, subject_weights, *, num_experts, capacity=None)` |
| `invarlock.diagnostics.rounding_observation` | `rounding_observation(reference, rounded, *, axis=None, permutation=None)` measures signed and absolute errors in the same units. Supply both options to [check a declared channel permutation](../user-guide/diagnostics.md#check-a-declared-channel-permutation). |
| `invarlock.diagnostics.overflow_observation` | `overflow_observation(terms, *, bits)` counts signed wrapping additions and affected final sums along the last axis of an integer array |
| `invarlock.diagnostics.paired_settings` | `paired_settings(control, a_only, b_only, joint, *, limit)` compares [four matched sets of case losses](../user-guide/diagnostics.md#compare-two-changes-across-four-settings) and returns a crossing flag and interaction per ID. Requires only the core package. |
| `invarlock.exact_match_sensitivity.exact_match_sensitivity` | `exact_match_sensitivity(baseline, subject, *, policy, max_changes=8, max_states=2048)`; core-only hypothetical subject flips for current native v3 exact-match decisions |

The RMT helper returns a `RmtObservation` and raises `DiagnosticInputError` for
invalid inputs, methods, budgets or numerical failures. Its five-million-value
input limit and square-matrix byte budget are separate bounds. Both methods
apply the budget; `smaller_gram` is an explicit selection with its own method
identifier and extra result fields. See [diagnostics](../user-guide/diagnostics.md#bound-the-covariance-allocation)
for rounding, memory and interpretation limits.

The sensitivity helper takes equal-length, nonempty binary outcome sequences
and only the fields under native `metrics.exact_match` as `policy`. It returns
an advisory dictionary with `status`, `original_verdict`, `minimum_changes`,
`checked_through_changes`, `states_examined`, `witness` and input/policy bindings.
Input and policy errors raise `ValueError`; disagreement with native report
arithmetic or witness replay raises `RuntimeError` instead of returning an
advisory. See [hypothetical edits](../assurance/decision-semantics.md#explore-hypothetical-exact-match-edits)
for exact/lower-bound interpretation, all search limits and a runnable example.
The helper does not authenticate supplied outcomes or estimate rerun risk.

The checkout also includes the standalone
[score contribution recipe](evaluation-records.md#explain-an-additive-score-change).
It is an example rather than an exported `invarlock.engine` function; use the
matching source checkout and validate the inputs through their normal workflow.

## Transactions

This example follows a passing native comparison. If the policy rejects
the change, `verify_evidence` can write a signed rejection receipt and then
raise `EvidenceVerificationError` before the report is rendered.

```python
import os
from pathlib import Path

from invarlock.cli.runtime_profile import resolve_runtime_profile
from invarlock.engine import (
    OciRuntimeExecutor,
    evaluate_request_file,
    launch_from_resolved_config,
    render_evidence,
    verify_evidence,
    verify_signed_verification_receipt,
)

# Load both fingerprints from an independently managed trust registry.
evidence_signer_fingerprint = "sha256:" + "3" * 64
verifier_fingerprint = "sha256:" + "4" * 64
artifact_digests = {
    "baseline": "sha256:" + "5" * 64,
    "subject": "sha256:" + "6" * 64,
}
schedule_digest = "sha256:" + "7" * 64

evaluation = evaluate_request_file(
    Path("request.yaml"),
    signing_key_path=Path("keys/evidence-signer.pem"),
    runtime_executor=OciRuntimeExecutor(
        launch_from_resolved_config(
            resolve_runtime_profile(
                None,
                explicit={
                    "container_engine": "docker",
                    "baseline_runtime_image": "registry.example/baseline@sha256:" + "1" * 64,
                    "baseline_runtime_image_digest": "sha256:" + "1" * 64,
                    "subject_runtime_image": "registry.example/subject@sha256:" + "2" * 64,
                    "subject_runtime_image_digest": "sha256:" + "2" * 64,
                },
                environment=dict(os.environ),
            )
        )
    ),
    runtime_image_digests={
        "baseline": "sha256:" + "1" * 64,
        "subject": "sha256:" + "2" * 64,
    },
)

verification = verify_evidence(
    evaluation.evidence_path,
    policy_path=Path("policy/acceptance.json"),
    expected_baseline_artifact=artifact_digests["baseline"],
    expected_subject_artifact=artifact_digests["subject"],
    expected_schedule=schedule_digest,
    expected_baseline_runtime="sha256:" + "1" * 64,
    expected_subject_runtime="sha256:" + "2" * 64,
    expected_signer=evidence_signer_fingerprint,
    receipt_path=Path("verification.receipt.json"),
    verifier_signing_key_path=Path("keys/evidence-verifier.pem"),
    verifier_identity="release-verifier",
)

report = render_evidence(
    evaluation.evidence_path,
    html_path=Path("evidence.html"),
    explain=True,
)

receipt_check = verify_signed_verification_receipt(
    verification.receipt_path,
    evaluation.evidence_path,
    policy_path=Path("policy/acceptance.json"),
    expected_artifact_digests=artifact_digests,
    expected_schedule_digest=schedule_digest,
    expected_runtime_digests={
        "baseline": "sha256:" + "1" * 64,
        "subject": "sha256:" + "2" * 64,
    },
    expected_pack_signer_fingerprint=evidence_signer_fingerprint,
    expected_verifier_identity="release-verifier",
    expected_verifier_fingerprint=verifier_fingerprint,
)
if not receipt_check.ok or receipt_check.statement is None:
    raise RuntimeError(receipt_check.errors)
if not receipt_check.statement["verdict"]["ok"]:
    raise SystemExit("Verified receipt records a policy rejection")
```

Replace the illustrative anchors with independently approved values. Before a
run, inspect both selected images with Docker or Podman and supply those exact
identities in `runtime_image_digests`. For these repository references,
use the matching manifest digests from the engine’s `RepoDigests`. For a
local build, use its full image ID as both the reference and the digest
where supported. The native [vLLM provider](runtime-providers.md#offline-vllm-text)
requires a repository digest.

This example uses native receipt v1. For `llama_cpp` or `vllm_offline` on
either side, supply the same independent `expected_request_digest` to both
verification calls and use receipt v2.

The result types are:

| Type | Important fields |
| --- | --- |
| `EvaluationPreflightResult` | `execution_mode`, `output`, input digests, providers, checks, `as_json()` |
| `EvaluationTransactionResult` | `evidence_path`, `comparison_id`, `pack_manifest_digest`, optional `policy_verdict`, `as_json()` |
| `EvidenceVerification` | `evidence_path`, `payload`, `receipt_path`, `summary`, `as_json()` |
| `EvidenceReportV2` | `text`, `insights`, `kind`, `pack_manifest_digest`, `requested_outputs`, `written_outputs`, `failed_output`, `errors`, `as_json()` |
| `CapturedEvaluationPreflightResult` | `requested_authentication`, run/policy/request digests, record/scope counts, required/allowed draws, `output`, `checks`, `as_json()` |
| `CapturedEvaluationTransactionResult` | `evidence_path`, `comparison_id`, run/policy/request/manifest digests, `authentication`, `policy_verdict`, `as_json()` |
| `ReceiptVerification` | `ok`, `signed`, `statement`, `verifier_fingerprint`, `errors` |
| `JudgeVerificationResult` | `authenticated`, `replayed`, `verified`, `accepted`, decision, policy/evidence bindings, errors |
| `JudgeReceiptVerification` | `ok`, `signed`, authenticated `statement`, embedded local `result`, verifier fingerprint, errors |

`EvaluationTransactionResult.policy_verdict` is optional presentation metadata
from publication. It is not added to `as_json()` and does not establish
recipient acceptance. Use independent verification for that decision.
`EvidenceReportV2.text` is Markdown presentation content; console and HTML
layouts are not stable parsing interfaces. Use canonical evidence and verifier
payloads for automation.

`EvaluationPreflightError`, `EvaluationTransactionError`,
`EvidenceVerificationError`, and `EvidenceReportError` carry CLI-compatible
`exit_code` values. The first three also expose machine-readable JSON behavior.
Applications should treat every exception or verification payload with
`ok != true` as rejection.

`EvidenceReceiptError` is also exported for failures that prevent safe receipt
processing. Ordinary receipt authenticity or anchor mismatches are reported in
`ReceiptVerification.errors` with `ok` set to false.

Report destinations are validated and all selected formats are rendered before
publication. Each file is then written atomically without replacement, in
sequence. A later write failure can leave earlier files published; inspect
`written_outputs` and `failed_output` in the result or error. This differs from
publishing an evidence directory as one unit.

For native and captured directory packs, `render_evidence` checks the closed
bundle and authenticates its internal evidence signature when the manifest
declares signed authentication. Unsigned captured packs retain their explicit
local assurance label. Judge rendering validates envelope structure and replays
measurements; it does not authenticate the envelope signature. Rendering does not
take independent artifact, schedule, policy, runtime, run, request, or signer
anchors. For independent acceptance in Python, call `verify_evidence` for native
deterministic or captured v2 packs and `verify_judge_evidence_with_policy` for
judge evidence. The CLI dispatches both through `invarlock verify` with the
corresponding recipient trust inputs.

### Case inspection and export<span id="inspect-one-case-and-export-all-outcomes"></span>

Report objects expose `insights` without extra configuration. Each access
returns a fresh dictionary of descriptive results. To save the same JSON,
supply a new path outside the evidence directory.

```python
from pathlib import Path

from invarlock.engine import render_evidence

report = render_evidence(
    Path("demo/artifacts/evidence"),
    case_ids=("case-0",),
    insights_path=Path("findings.json"),
)
findings = report.insights
for pick in findings["retest"]:
    print(pick["id"], pick["reason"])
```

This example uses the [local starter](../user-guide/captured-results.md#try-the-local-example).
The `metrics` list includes outcomes under `cases` for every available pair,
including cases outside the HTML preview. The `resources` list describes
comparable measurements and coverage. These data are for exploration.
Use the verifier and its receipt for acceptance.

For changed judge case means, `rating_changes` on the metric maps each
direction and input category to its case IDs. When available,
`insights["case_comparisons"]` lists groups of IDs under `groups`, the
number of cases compared under `record_count` and any `excluded` count.
The `metrics` comparison uses distinct scored metrics on complete cases.
Use `render_evidence(current, compare_with=earlier)` for
[linked or repeated evidence](reports.md#follow-cases-across-two-comparisons).
The extra entry has kind `linked` or `repeated` and identifies the earlier
manifest under `previous_digest`. The compact `as_json()` rendering result
and JUnit checks still refer to the current pack.

## External evaluator qualification

The stable SDK accepts a normalized export from any open or proprietary
evaluator. The caller owns evaluator execution and native-output parsing;
InvarLock owns closed-contract validation, digest binding, schedule matching,
and replay of the supported deterministic metric declared by the profile.

```python
from pathlib import Path

from invarlock.engine import qualify_evaluator_export

result = qualify_evaluator_export(
    profile_path=Path("profile.json"),
    schedule_path=Path("schedule.json"),
    export_path=Path("export.json"),
    raw_output_path=Path("upstream-output.json"),
)

if result.authority == "verdict_authority":
    import_records = result.runtime_records()
else:
    assert result.runtime_records() == ()
```

`runtime_records()` never exposes records for aggregate-only, externally rated,
nondeterministic-judge, or unsupported-replay profiles. See [Evaluator
qualification](evaluator-qualification.md) for the contracts, private
evaluator path, and maintained matrix.

## Portable acceptance handoff

`write_acceptance_attestation` wraps a signed verification receipt and its
bound evidence into an in-toto Statement and DSSE envelope while retaining the
exact supplied receipt-file bytes.
`verify_acceptance_attestation` authenticates that envelope, the embedded
receipt, the exact subject artifact, separate envelope and receipt-verifier
trust, and one recipient-supplied current policy.
It does not replay the complete evidence pack; use `verify_evidence` or
`invarlock verify` for that authoritative technical replay.

Read `accepted` for the recipient’s current decision.
`historical_technical_verdict` comes from the authenticated receipt, even
if the envelope disagrees and acceptance fails. It is `None` when the
receipt cannot be authenticated. The result also reports envelope
authentication, receipt authentication, subject binding and errors.
See [Acceptance attestations](acceptance-attestations.md) for
the TypeURI, canonical serialization, signer relationship, and reference
policy.

## Function signatures

These forms show the native transaction arguments and the shared request loader.
Captured arguments and omission rules follow the block. The `None` defaults
shown here describe native calls; captured callers must omit those native
keywords entirely. The selected facade parameters are not an exhaustive listing
of internal implementation controls.

```python
def evaluate_request_file(
    request_path: Path | EvaluationRequest | CapturedEvaluationRequest,
    *,
    signing_key_path: Path | None,
    resource_resolver: RuntimeResourceResolver | None = None,
    runtime_executor: OciRuntimeExecutor | None = None,
    runtime_image_digests: Mapping[str, str] | None = None,
    scorer_registry: ScorerExtensionRegistry | None = None,
    unsigned: bool = False,
    max_bootstrap_draws: int | None = DEFAULT_MAX_BOOTSTRAP_DRAWS,
) -> EvaluationTransactionResult | CapturedEvaluationTransactionResult | JudgeWorkflowResult: ...

def preflight_evaluation_request(
    request_path: Path | EvaluationRequest | CapturedEvaluationRequest,
    *,
    signing_key_path: Path | None,
    scorer_registry: ScorerExtensionRegistry | None = None,
    runtime_image_digests: Mapping[str, str] | None = None,
    resource_resolver: RuntimeResourceResolver | None = None,
    unsigned: bool = False,
    max_bootstrap_draws: int | None = DEFAULT_MAX_BOOTSTRAP_DRAWS,
) -> EvaluationPreflightResult | CapturedEvaluationPreflightResult | JudgeWorkflowResult: ...

def load_evaluation_request(
    path: str | Path,
    *,
    provider_resolver: ProviderResolver | None = None,
    request_root: Path | None = None,
    baseline_run: str | Path | None = None,
    subject_run: str | Path | None = None,
    output: str | Path | None = None,
) -> EvaluationRequest | CapturedEvaluationRequest: ...

def verify_evidence(
    evidence_path: Path,
    *,
    policy_path: Path | None,
    expected_baseline_artifact: str | None,
    expected_subject_artifact: str | None,
    expected_schedule: str | None,
    expected_baseline_runtime: str | None,
    expected_subject_runtime: str | None,
    expected_signer: str | None,
    expected_request_digest: str | None = None,
    receipt_path: Path | None = None,
    verifier_signing_key_path: Path | None = None,
    verifier_identity: str | None = None,
    trust_profile_digest: str | None = None,
    scorer_registry: ScorerExtensionRegistry | None = None,
    policy_bytes: bytes | None = None,
    verifier_signing_key_bytes: bytes | None = None,
) -> EvidenceVerification: ...

def render_evidence(
    evidence_path: Path,
    *,
    html_path: Path | None = None,
    explain: bool = False,
    markdown_path: Path | None = None,
    junit_path: Path | None = None,
    insights_path: Path | None = None,
    case_ids: tuple[str, ...] = (),
    compare_with: Path | None = None,
) -> EvidenceReportV2: ...
```

Native deterministic requests return native results. Native judge evaluation
returns `JudgeWorkflowResult`, while its preflight returns
`EvaluationPreflightResult`. Captured judge preflight and evaluation both return
`JudgeWorkflowResult`; other captured requests return captured results. A path
is dispatched after loading and returns the corresponding union.

For captured calls, omit native runtime/executor/registry/scorer keywords entirely,
including explicit `None`. Frozen-answer v3 requests use the CLI judge workflow;
these request-loader annotations do not include v3. `render_evidence` additionally
accepts judge evidence and evidence sets. Across all four families, pass
up to 50 unique retained IDs in `case_ids`. Unknown or repeated IDs raise
`EvidenceReportError`. Selection changes the displayed cases. The full
`insights` export and recorded decision stay the same.

Captured `verify_evidence` uses `policy_path`, `expected_baseline_run`,
`expected_subject_run`, `expected_request_digest`, `expected_signer`,
`receipt_path`, `verifier_signing_key_path`, and `verifier_identity`, plus optional
`trust_profile_digest`, immutable `policy_bytes`/`verifier_signing_key_bytes`, and
the recipient's `max_bootstrap_draws`. It does not accept native artifact,
schedule, runtime, or scorer anchors. `load_trust_inputs` returns
`CapturedTrustInputs` for a v2 captured profile and `TrustInputs` for native v1;
the CLI's `--trust-profile` resolves those inputs through the same facade.

For captured receipt authentication, `verify_signed_verification_receipt` takes
`expected_run_digests={"baseline": ..., "subject": ...}` and
`expected_request_digest` instead of native artifact/schedule/runtime digests.
It still requires independent policy, evidence-signer fingerprint, verifier
identity/fingerprint, and the expected profile digest when used. Its `ok` means
the receipt authenticates, not that the embedded technical verdict passes.
Native-only acceptance and deployment APIs reject captured scope.

`compare_runs` takes baseline, subject, policy and a local work budget; it does
not publish or gate. `EvaluationRecordsError` is the canonical record validation,
adapter, capacity, and safe-I/O exception. `normalize_captured_request`,
`captured_request_digest`, `run_digest`, and `comparison_policy_digest` derive
portable pins without signing keys, scoring, or publication. A local SDK budget
of `None` explicitly removes the work allowance, not byte/record limits. The CLI
accepts only integer allowances and never infers an unlimited value from evidence.

The optional annotations on `verify_evidence` support a uniform Python
signature; the public evidence-pack v1 transaction requires every artifact,
schedule, policy, runtime, signer, receipt, verifier-key, and verifier-identity
input. Omitting a required native artifact, schedule, or runtime keyword raises
`TypeError`. Explicit null or invalid required values raise
`EvidenceVerificationError` during validation; neither case reduces assurance.

`evaluate_request_file` always completes the same request, input, schedule,
policy, runtime, key, and output preflight before it calls a run-mode executor.
Every programmatic run must supply both independently inspected
`runtime_image_digests`; neither an executor nor a resource resolver can
self-assert those trust inputs. `preflight_evaluation_request` exposes that gate separately when an
application wants to inspect the result without executing a runtime or mutating
the output tree. Embedders must independently confirm that run-mode images are
local before supplying their digests; the CLI performs that inspection through
Docker or Podman without starting a container. For a scorer-bound request,
preflight also loads the explicitly authorized scorer's deterministic
descriptor and schema and validates the exact binding and task/input/output
compatibility without calling scorer replay.

`EvaluationPreflightResult` serializes as
`invarlock/evaluation-preflight-v2`. When policy sample qualification is
enabled, `sample_qualification.record_count` contains the minimum, observed
count, and `status: pass`; `sample_qualification.interval_width` contains the
maximum, unit, and `status: pending_execution`. Applications must not convert
that pending state into a successful precision claim.

Applications evaluating a run request that selects a runtime input hook must
pass a side-aware `RuntimeResourceResolver` to the public transaction. The hook
authenticates schedule-bound external resources without loading the model.
Successful resolution of both sides against their inspected image digests is
recorded as `runtime_resources` in `EvaluationPreflightResult.checks`. The OCI executor implements both execution
and resource resolution so its frozen per-side image, device, root, and support
bindings cannot drift between baseline and subject validation.

When a request selects `comparison.scorer_extension`, the embedding must pass
an explicit `ScorerExtensionRegistry` to both `evaluate_request_file` and
`verify_evidence`. The registry may contain caller-injected authorized scorers
or may explicitly enable installed `invarlock.scorers` entry-point discovery.
Neither an installed package nor a binding inside the submitted evidence
authorizes scorer code by itself. Strict verification resolves the policy-
pinned scorer through this registry and replays it deterministically.

The registry includes five built-in deterministic scorers:
`invarlock.normalized_match`, `invarlock.numeric_tolerance`,
`invarlock.json_fields`, `invarlock.json_exact` and `invarlock.token_f1`. Pass
`ScorerExtensionRegistry(allow_installed=False)` to use these through the SDK
without enabling third-party discovery. The core CLI supplies this registry
automatically. Bindings still pin the scorer's version and configuration schema.

## Request loading

From `examples/` in a source checkout, load the bundled request without
running either model.

```python
from pathlib import Path

from invarlock.engine import load_evaluation_request

request = load_evaluation_request(Path("request.yaml"))
```

The loader returns an immutable native `EvaluationRequest` or
`CapturedEvaluationRequest` whose paths are resolved
beneath the request root. Its default provider resolver exposes only the
built-in Hugging Face provider. `evaluate_request_file` uses the core registry,
which also discovers the maintained built-in providers.

Loading validates structure and path confinement; the evaluation transaction
repeats no-follow reads at the point of use to detect later filesystem changes.

## Host-coordinated OCI evaluations

The stable facade exports `OciEvaluationLaunch`, `OciSideLaunch`,
`OciRuntimeExecutor`, and `launch_from_resolved_config`. The public CLI constructs
this executor for host-orchestrated run requests. The host prepares the schedule,
launches one independently pinned worker per side, validates both closed side
results, and keeps the evidence-signing key outside the workers.

The [inline local-judge route](judge-measurements.md#native-local-judge-collection)
instead requires an already running strict container and runs all three model
roles there; it does not provide host-separated signing.

An embedding can build the same launch explicitly:

```python
from invarlock.engine import (
    OciEvaluationLaunch,
    OciRuntimeExecutor,
    OciSideLaunch,
    OciWorkerLimits,
)

baseline_digest = "sha256:" + "1" * 64
subject_digest = "sha256:" + "2" * 64
executor = OciRuntimeExecutor(
    OciEvaluationLaunch(
        engine="docker",
        worker_limits=OciWorkerLimits(
            cpus="8",
            memory_mib=16384,
            user="12001:12001",
        ),
        baseline=OciSideLaunch(
            image_ref=f"registry.example/invarlock-runtime@{baseline_digest}",
            image_digest=baseline_digest,
            device="cpu",
            entrypoint="auto",
        ),
        subject=OciSideLaunch(
            image_ref=f"registry.example/invarlock-runtime@{subject_digest}",
            image_digest=subject_digest,
            device="cpu",
            entrypoint="auto",
        ),
    )
)
```

Each worker receives read-only job, schedule, artifact, and support mounts plus
one isolated writable output mount. `OciWorkerLimits` applies validated CPU,
memory, and numeric non-root user controls independently to each worker; its
defaults are `4`, 65536 MiB, and `65532:65532`. The launcher may run two CPU
workers or two different explicit CUDA indexes concurrently. Generic CUDA
selection, a shared index, and CPU/CUDA pairs run sequentially. CUDA selection
exposes a device but does not make a CPU-only image CUDA-capable; use the x86_64
image built from `runtime/Dockerfile.cuda` for canonical CUDA Hugging Face
execution.

`launch_from_resolved_config` accepts one `ResolvedRuntimeConfig` from
`invarlock.evaluation_runtime`, with complete baseline/subject settings and
resource limits, including the engine executable selected from the supplied
`PATH` snapshot. `resolve_runtime_profile` produces that immutable typed value
for profile and no-profile callers. The constructor accepts no raw setting
keywords and applies no fallback defaults. Environment and profile precedence belong to the CLI
resolver, so later environment changes cannot alter the launch or its recorded
provenance.

## Resources for direct execution<span id="direct-executed-evaluations-and-caller-resources"></span>

`evaluate_request_file` accepts an optional `resource_resolver` implementing
the runtime resource resolver protocol. This is a lower-level programmatic hook
for execution that is already inside an authenticated strict runtime context.
It supplies caller-owned artifact roots, support files, device selection, and
the selected side-image digest. It is not the host OCI launcher. Passing both a
`resource_resolver` and `runtime_executor` is rejected.

`RuntimeResourceResolver` is exported from `invarlock.engine` as a structural
protocol. Its exact method is:

```python
def resolve(
    self,
    *,
    request_root: Path,
    role: Literal["baseline", "subject"],
    side: ComparisonSideRequest,
    provider: RuntimeProvider,
) -> RuntimeArtifactResources: ...
```

`ComparisonSideRequest` is intentionally not a stable construction surface;
the loader supplies it to the resolver. A custom resolver reads only the
already validated side and returns caller-authorized resources. The following
HF-only resolver is complete for a transaction already running inside its
strict side context because HF needs no executable support files:

```python
from pathlib import Path
from typing import Any, Literal

from invarlock.engine import (
    RuntimeArtifactResources,
    RuntimeProvider,
)


class AuthorizedHFResources:
    def __init__(self, *, image_digest: str, device: str = "cpu") -> None:
        self.image_digest = image_digest
        self.device = device

    def resolve(
        self,
        *,
        request_root: Path,
        role: Literal["baseline", "subject"],
        side: Any,
        provider: RuntimeProvider,
    ) -> RuntimeArtifactResources:
        if provider.name != "hf_transformers":
            raise ValueError(f"unsupported authorized provider: {provider.name}")
        artifact = side.artifact.path
        if artifact is None:
            raise ValueError(f"{role} has no run-mode artifact")
        relative = artifact.relative_to(request_root).as_posix()
        return RuntimeArtifactResources(
            root=request_root,
            primary_artifact=relative,
            support_resources={},
            device_kind=self.device,
            container_image_digest=self.image_digest,
        )
```

`ProviderResolver` is the callable type
`Callable[[str], RuntimeProvider]`. It is for controlled request loading; it
must reject unknown provider names rather than fall back to a default.

## Provider ABI types

The facade exports runtime-provider ABI version `1` as
`INVARLOCK_RUNTIME_PROVIDER_ABI`, together with these value and protocol types:

- `RuntimeProvider`, `RuntimeProviderCapabilities`, and `RuntimeSession`;
- `ModelRuntimeSpec`, `ModelArtifactIdentity`, and
  `RuntimeArtifactResources`;
- `RuntimeExecutionContext`;
- `EvaluationBatch` and `EvaluationRecord`;
- `RuntimeProviderReceipt`, `RuntimeScoringRecord`, and
  `ScoringObservation`;
- `RuntimeBehavioralSchedule` and the three artifact-identity variants; and
- plugin, backend, execution-settings, and device provenance values.

The two resolver annotations used by the public function signatures are also
exported: `ProviderResolver` and `RuntimeResourceResolver`.

### Core value constructors

The most commonly embedded ABI values have these stable constructor fields:

| Type | Required constructor fields | Defaults and constraints |
| --- | --- | --- |
| `ModelRuntimeSpec` | `provider_name`, `model_id` | `settings={}`; values must be finite JSON scalars and keys canonical names |
| `RuntimeArtifactResources` | absolute `root`, relative `primary_artifact`, `support_resources`, `device_kind`, `container_image_digest` | Root and every resource are checked without following links; device is `cpu` or `cuda`; digest is required |
| `RuntimeExecutionContext` | `strict`, `allow_network`, `container_image_digest`, `device_kind` | `artifact_identity_sha256`, opaque `provider_state`, scorer, and close callback default to `None` |
| `EvaluationInputPart` | `kind`, canonical `role`, bare `sha256` | Text parts carry `text`; content parts carry `content_id`, `media_type`, and `byte_length` |
| `EvaluationRecord` | `record_id`, first-text projection `input_text`, canonical bare `input_sha256`, nonempty canonical `input_parts` | Only `expected_output` is optional, defaulting to `None`; text and digest must match the ordered input parts |
| `EvaluationBatch` | bare `schedule_sha256`, nonempty tuple of `records` | `metric="exact_match"`; `task="text_causal"`; record IDs must be unique |
| `RuntimeProviderCapabilities` | provider, artifacts, tasks, metrics, modes, required extra/image | Format and ABI fields are fixed by the type |
| `ScoringObservation` | provider, artifact digest, schedule digest, nonempty records, aggregate-source digest | Record IDs must be unique; format is fixed |

Mappings are copied into immutable views during construction. Passing a mutable
dictionary does not make the resulting ABI object mutable. Digest fields in the
ABI are generally bare 64-character lowercase SHA-256 values; OCI image fields
use `sha256:<64 hex>`. The constructor validation distinguishes them.

## Hugging Face identity helpers

The stable facade exposes the exact helpers used by the canonical built-in
provider:

```python
from invarlock.engine import (
    checkpoint_tree_sha256,
    hf_tokenizer_contract_sha256,
)
```

`checkpoint_tree_sha256(path)` returns a `sha256:` digest after a no-follow,
change-detecting tree scan. `hf_tokenizer_contract_sha256(tokenizer)` returns a
bare digest of the live tokenizer behavior contract and does not import or load
Transformers itself. The caller must load the local tokenizer with network and
remote code disabled. Importing `invarlock.engine` remains backend-lazy.

Provider implementations may also use the complete torch-free ABI module,
`invarlock.core.runtime_provider`, for canonical schedule construction and
observation-verification helpers that are outside the embedding facade. Backend
imports must remain lazy so provider discovery does not import a heavyweight or
hardware-specific runtime.

## Runtime import from external records<span id="author-complete-runtime-import-evidence"></span>

The stable facade includes a typed authoring path for evaluation records emitted
outside the native provider transaction. It is deliberately narrower than a
generic results importer:

- `load_external_scoring_records_jsonl` accepts one backend observation per
  line and rejects unknown or aggregate-summary fields;
- `build_runtime_import_observation` binds those records to the exact schedule
  and artifact identity;
- `build_runtime_import_receipt` binds provider, backend, execution, device,
  image, artifact, and canonical observation bytes;
- `write_runtime_import_side` atomically writes all six files needed for one
  import side, then reloads them through strict runtime-manifest verification;
- `load_runtime_import_side` independently reloads an existing side; and
- `write_runtime_import_paired_records` derives canonical pairs from two
  verified sides. It never accepts caller-supplied scores.

The high-level signatures are:

```python
def load_external_scoring_records_jsonl(
    path: str | Path,
    *,
    schedule: RuntimeBehavioralSchedule,
) -> tuple[RuntimeScoringRecord, ...]: ...

def write_runtime_import_side(
    directory: str | Path,
    *,
    role: Literal["baseline", "subject"],
    schedule: RuntimeBehavioralSchedule,
    policy_digest: str,
    artifact_identity: ModelArtifactIdentity,
    records: tuple[RuntimeScoringRecord, ...],
    plugin: RuntimeProviderPluginIdentity,
    backend: RuntimeBackendIdentity,
    capabilities: RuntimeProviderCapabilities,
    execution_settings: RuntimeExecutionSettings,
    device: RuntimeDeviceFacts,
    runtime_image_ref: str,
    runtime_image_digest: str,
    generated_at_utc: str,
) -> RuntimeImportSideEvidence: ...

def write_runtime_import_paired_records(
    path: str | Path,
    *,
    schedule: RuntimeBehavioralSchedule,
    metric: str,
    baseline: RuntimeImportSideEvidence,
    subject: RuntimeImportSideEvidence,
    scorer_binding: ScorerExtensionBinding | None = None,
    scorer_registry: ScorerExtensionRegistry | None = None,
) -> RuntimeImportPairedRecords: ...
```

The timestamp is explicit so identical inputs produce identical files. The
writer records strict container execution, offline operation, disabled remote
code, and disabled third-party discovery. Those fields describe facts the
caller is responsible for measuring; serialization does not independently
establish their accuracy or attest execution. Independent verification must still pin
the artifact, schedule, policy, runtime-image, and signer identities.

The writer validates record pairing, output digests, provider identities,
provenance, side files, and manifest replay before publication. It then reloads
the published directory and checks its binding and exact generated bytes.
`RuntimeImportAuthoringError` can arise at either stage; after an error, inspect
the destination rather than assuming publication never occurred. An import
request also needs the matching authorized provider
package so the transaction can reproduce the artifact identity from request
settings.

See [Runtime providers](runtime-providers.md) for lifecycle and conformance
obligations.

## Verify a signed receipt

`load_trust_inputs` loads a closed `invarlock/trust-inputs-v1` profile for
applications that want the same verifier-owned input grouping as the CLI. It
returns `TrustInputs`, including the policy and verifier-key bytes captured
through descriptor-relative reads, their display paths, normalized anchors,
scorer authorization, and the formatting-independent profile digest. Unsafe
paths, symlinks, duplicate JSON members, unknown fields, and missing files
raise `TrustInputsError` before verification.

For a native pack in `evidence/`, keep the verifier's own profile in
`trust/trust-inputs.json`. Pass the policy and key bytes read with that profile
to `verify_evidence`. Reopening the display paths could read different files.

```python
from pathlib import Path

from invarlock.engine import ScorerExtensionRegistry, load_trust_inputs, verify_evidence

trust = load_trust_inputs(Path("trust/trust-inputs.json"))
verification = verify_evidence(
    Path("evidence"),
    policy_path=trust.policy_path,
    policy_bytes=trust.policy_bytes,
    expected_baseline_artifact=trust.expected_artifact_digests["baseline"],
    expected_subject_artifact=trust.expected_artifact_digests["subject"],
    expected_schedule=trust.expected_schedule_digest,
    expected_baseline_runtime=trust.expected_runtime_digests["baseline"],
    expected_subject_runtime=trust.expected_runtime_digests["subject"],
    expected_signer=trust.expected_signer_fingerprint,
    expected_request_digest=trust.expected_request_digest,
    receipt_path=Path("verification.receipt.json"),
    verifier_signing_key_path=trust.verifier_signing_key_path,
    verifier_signing_key_bytes=trust.verifier_signing_key_bytes,
    verifier_identity=trust.verifier_identity,
    trust_profile_digest=trust.profile_digest,
    scorer_registry=ScorerExtensionRegistry(
        allow_installed=trust.allow_installed_scorers
    ),
)
```

`verify_signed_verification_receipt` is the stable downstream receipt reader.
For native packs, supply the receipt and pack paths plus the independent policy,
baseline and subject artifact-identity digests, canonical schedule digest,
baseline and subject runtime digests, expected evidence signer, expected
verifier identity and expected verifier fingerprint. Omit the request digest
for receipt v1. Supply the independently approved `expected_request_digest`
for every v2 receipt. Use v2 if either side uses `llama_cpp` or
`vllm_offline`. The reader verifies the receipt signature and embedded
public-key fingerprint, then compares every statement binding with the
caller-owned values and the supplied pack manifest.

The function returns `ReceiptVerification`. Check `ok` before reading the
statement, then check `statement["verdict"]["ok"]` separately. A valid
signature can authenticate a rejection. For native receipts the request
and comparison report v3 must still match the supplied pack manifest.
If the report changed, use an intact copy of that pack to check the receipt.

`signed` indicates whether the receipt has a signed envelope. Unsigned
inputs always fail with an explanation in `errors`. Remove the
`require_signed` keyword from existing calls. If you have only a local
verification summary, run verification with your own trust inputs and
signing key to issue a receipt.

```python
def verify_signed_verification_receipt(
    receipt_path: Path,
    pack_dir: Path,
    *,
    policy_path: Path,
    expected_artifact_digests: dict[str, str],
    expected_schedule_digest: str,
    expected_runtime_digests: dict[str, str],
    expected_pack_signer_fingerprint: str,
    expected_verifier_identity: str,
    expected_verifier_fingerprint: str,
    expected_trust_profile_digest: str | None = None,
    expected_request_digest: str | None = None,
) -> ReceiptVerification: ...
```

For a captured receipt, omit the three native arguments
`expected_artifact_digests`, `expected_schedule_digest` and
`expected_runtime_digests` entirely. Pass `expected_run_digests` with both
`baseline` and `subject` plus the required `expected_request_digest`.
See the [captured call requirements](#function-signatures).

There is no separate receipt-verification CLI command. Applications and
automation use this Python facade when consuming a receipt issued by another
verifier.

### Judge verification results and receipts

Native `evaluate_request_file` also accepts `metric: judge` in a run/import
request. It retains the normal native resource and signing-key requirements and
returns `JudgeWorkflowResult`, whose JSON has `kind: judge`, the evidence path,
analysis decision and collection stop state. Native preflight retains
`EvaluationPreflightResult` and adds judge model, unit, trial and budget metadata.
Hosted collectors read any required credentials from their process environment;
callers do not pass keys in the request or plan. The selected profile determines
SDK and runtime requirements; local collection needs no provider credentials. Recipient replay requires only
the core package. Native judge evidence includes a bound runtime capture, whereas
ordinary frozen-answer import makes no runtime-provenance claim.

Captured v2 requests also select `metric: judge`; both preflight and evaluation
return `JudgeWorkflowResult`. `CapturedJudgeRequest` supplies the private
workspace, signer identity and optional retained measurements path.
`prepare_evaluator_judge(recipe, baseline, subject)` freezes a plan and analysis
policy without calls. `import_judge_sources(sources, plan=plan,
baseline_run=baseline, subject_run=subject)` accepts a mapping of source IDs to
unchanged canonical retained-call JSON bytes, validates all trial bindings and
returns the measurements object. Import does not invoke a provider or Inspect.

`verify_judge_evidence` and `verify_judge_evidence_with_policy` replay bounded
judge evidence under an external judge recipient policy and return an unsigned
`JudgeVerificationResult`. `write_signed_judge_verification_receipt` signs that
complete validated result, its recipient-policy digest, the verifier identity
and verifier key fingerprint under the judge receipt domain. The destination and
signing key must remain outside the submitted evidence.

`verify_signed_judge_verification_receipt` authenticates a received receipt
against caller-owned verifier identity, fingerprint and recipient-policy digest.
It does not reopen evidence. `replay_signed_judge_verification_receipt` adds exact
fresh evidence replay under the external recipient policy. Use
`verify_stored_judge_result` for the same fresh comparison when the stored object
is an unsigned local result rather than a signed receipt.

```python
from pathlib import Path
from invarlock.engine import (
    replay_signed_judge_verification_receipt,
    verify_judge_evidence_with_policy,
    verify_signed_judge_verification_receipt,
    write_signed_judge_verification_receipt,
)

policy = Path("recipient/judge-policy.json")
evidence = Path("judge-evidence")
receipt = Path("recipient/judge.receipt.json")
local = verify_judge_evidence_with_policy(evidence, policy)
fingerprint = write_signed_judge_verification_receipt(
    evidence,
    local,
    receipt,
    recipient_policy_path=policy,
    verifier_identity="release-verifier",
    verifier_signing_key_path=Path("recipient/verifier.pem"),
)
authenticated = verify_signed_judge_verification_receipt(
    receipt,
    expected_verifier_identity="release-verifier",
    expected_verifier_fingerprint=fingerprint,
    expected_recipient_policy_sha256=local.recipient_policy_sha256,
)
if not authenticated.ok:
    raise RuntimeError(authenticated.errors)

replayed = replay_signed_judge_verification_receipt(
    receipt,
    evidence_path=evidence,
    recipient_policy_path=policy,
    expected_verifier_identity="release-verifier",
    expected_verifier_fingerprint=fingerprint,
)
if not replayed.verified:
    raise RuntimeError(replayed.errors)
if not replayed.accepted:
    raise SystemExit(f"Verified judge decision was {replayed.decision}")
```

This example requires acceptance. An authentic receipt can replay to
`insufficient_evidence`, so the example checks the decision separately.

These APIs preserve `bounded-judge-fixed-benchmark-v1`. Receipt authentication
does not establish that the benchmark represents deployment traffic or that the
judge is correct outside the retained rubric and cases.

## Evidence pack result types

`EvidencePackResult`, `EvidencePackStatus`, and `EvidenceObservation` are
exported for applications that inspect verifier results or attach typed
observation-only JSON during evidence publication. `EvidenceObservation`
contains an ID, `baseline`/`subject`/`comparison` scope, kind, and canonical JSON
payload bytes. Publication adds the comparison, schedule, policy, and artifact
bindings. The high-level `verify_evidence` transaction is preferred because
evidence-pack v1 requires a separately signed receipt.

The package contains additional lower-level publication and format readers for
its own transactions and tests. They are not re-exported by the stable engine
facade. Do not depend on their import paths when the evaluate, verify, report,
and signed-receipt functions cover the required workflow.

`EvidencePackStatus` exposes these lower-level values:

| Member | Value | Category |
| --- | --- | --- |
| `OK` | `0` | Complete success |
| `USAGE` | `2` | Missing or invalid caller input |
| `MISSING` | `3` | Required pack material absent |
| `FORMAT` | `4` | Contract, canonical-byte, or structural format rejection |
| `SIGNATURE` | `5` | Signature-specific rejection |
| `INTEGRITY` | `6` | Digest, inventory, or semantic binding rejection |
| `REPORTS` | `7` | Report replay or policy-result rejection |
| `INTEGRITY_ONLY` | `8` | Internal category for an integrity-only result |

The high-level transaction may normalize precondition failures and does not
promise that every enum member is emitted by every public command. Accept only
`OK`, never a selected nonzero category.

## Exception handling

| Exception | When raised | Machine-readable behavior |
| --- | --- | --- |
| `EvaluationRequestError` | Request parsing, schema, path, provider, or capability failure | Message only at request-loader boundary |
| `EvaluationPreflightError` | Execution-free request, input, runtime-availability, key, or output qualification fails | `as_json()` uses `invarlock/evaluation-preflight-v2` |
| `EvaluationTransactionError` | Execute/import/publication cannot produce evidence | `exit_code`; `as_json()` uses `invarlock/evaluation-result-v1` |
| `EvidenceVerificationError` | Trust input, pack replay, receipt write, or acceptance failure | `exit_code`, `payload`, and `as_json()` |
| `EvidenceReportError` | Invalid evidence, case selection, destination or write failure | `exit_code`, optional `payload`, `written_outputs` and `failed_output` |
| `EvidenceReceiptError` | Receipt parsing or processing cannot complete safely | Exception; ordinary authenticity mismatches remain in `ReceiptVerification.errors` |
| `TrustInputsError` | Trust profile parsing, schema, path, or referenced-file validation fails | Message only; no verification is attempted |

Do not catch `ValueError` broadly and continue with partial output. Catch the
documented transaction exception, log its closed message or payload, and reject
the transaction. A rejected verification can still have a signed receipt when
replay completed; inspect the exception payload for `signed_receipt`.

## Client handoff packages

```python
from pathlib import Path
from invarlock.engine import build_client_review

result = build_client_review(
    Path("evidence"),
    context_path=Path("review-context.json"),
    output=Path("client-handoff"),
)
```

Use `CLIENT_REVIEW_CONTEXT_FORMAT_V2` for the context's `format` field. The
owner must supply a decision state, intended use, exclusions and conditions.
The builder returns the same success dictionary as CLI package mode and raises
`ClientReviewError` on invalid input or publication failure. Optional
`retained_receipt=Path(...)` attaches a matching historical receipt without
recipient authentication. Optional `supporting_files={"source-reference.md": Path(...)}`
copies explicit public attachments with safe, distinct basenames (up to 32 files,
32 MiB each). Review them for disclosure before including them; never include
private keys. They cannot replace generated package files and are not trust anchors.
See the [handoff guide](../user-guide/client-handoff.md) for the context contract.

## Client review snapshots and PDF delivery

`invarlock.engine.build_client_review` accepts optional `receipt_expectations`
with `retained_receipt` to authenticate a historical snapshot.
`export_client_review` validates a
package inventory and atomically publishes a fresh PDF delivery with full and
summary archives. See [client review packages](../user-guide/client-handoff.md)
for complete signatures, independent trust preparation and family boundaries.

## Related documentation

- [Command-line interface](cli.md) maps the same transactions to shell commands
  and exit behavior.
- [Public contracts](contracts.md) defines the versioned JSON objects consumed
  and produced by the facade.
- [Runtime providers](runtime-providers.md) specifies the provider protocol and
  conformance obligations.
- [Reports and receipts](reports.md) explains the trust meaning of result and
  receipt objects.

## Workflow review API

Import `workflows` from `invarlock.engine`. Use `pathlib.Path` arguments.
The [workflow guide](../user-guide/workflow-review.md) describes the
independent approval step and the generated inputs.

Read the returned `format` before consuming a profile. For a v2 plan,
inspect each workflow's `pending_critical` and `critical_failures` alongside
`unresolved`. For a rated v2 observation, `fractions.Fraction` can read
any non-null `score_exact` or entry of `rating_values_exact`. The
[contract](contracts.md#workflow-plan-and-review) defines both versions.

```python
from pathlib import Path
from invarlock.engine import workflows

plan, trust = Path("run/plan.json"), Path("run/trust.json")
key, journal = Path("run/signing.pem"), Path("run/journal")
print(workflows.preflight(plan, trust))
for role in ("baseline", "subject", "checks", "judge"):
    workflows.collect(plan, trust, key, journal, role)
workflows.publish(plan, trust, key, journal, Path("run/evidence"))
review = workflows.verify(Path("run/evidence"), trust)
```

For each `hosted_chat` side, pass a separate [service permit](../user-guide/workflow-review.md#authorize-one-hosted-side)
to `collect`, for example
`workflows.collect(plan, trust, key, journal, "subject", service=Path("subject-permit.json"))`.
This sends model-visible data to the service and can incur charges.
The permit must cover the plan, side and full `max_calls` from preflight.
Omit `service` for local stages. Preflight and verification stay offline.
For OpenRouter, select [`openrouter-tools-v1`](../user-guide/workflow-review.md#use-native-functions-on-openrouter)
in the deployment settings to send typed function declarations and
call IDs. Use the same `collect` and simulator interfaces.
Set the optional [per-call metadata limit](contracts.md#hosted-workflow-deployments)
in `settings.max_call_metadata_bytes` before computing `artifact`.
`workflows.storage_requirements(plan, trust)` reserves that many bytes
per possible tool turn, defaulting to 768.

For native tool workloads, `workflows.preflight(plan, trust, probe_tool_turn=True)`
checks that each native tokenizer repeatedly distinguishes
[sampled synthetic tool calls and observations](../user-guide/workflow-review.md).
This opt-in check does not collect model outputs.

Use `workflows.preflight(plan, trust, parallel=True)` to overlap the two
deployment checks on CPU. The default is serial. Native workers authenticate
and tokenize their inputs. Hosted estimates use request bytes plus the
declared overhead. For the `"checks"` stage, `collect`
accepts `check_workers=1` through `16` to limit concurrent software
checks within a batch. The default is one. The host retains control of
admission, signing and ordered publication.

For each continuous deployment, the preflight result under
`["deployments"][side]` includes requested `concurrency` and the
[response frame ceiling](contracts.md#workflow-plan-and-review)
in `effective_concurrency`. Compare both with `["scheduler"]["peak_requests"]`
in the collection result when the scheduler ran.

At every continuous width, `max_opening_concurrency` also bounds the
first admissions by queue size and the active token limit. The
`shortest_opening_tokens_at_cap` field gives the tokens needed for
the shortest openings at the requested width, including the output
reserve per slot. It is null when there are too few openings. Later
turns and actual GPU capacity can further limit throughput.

For a continuous deployment or judge stage, pass `control=Path("control.json")`
to `collect` for [operator controls](../user-guide/workflow-review.md#control-continuous-collection).
`max_batches` counts new durable slots. The return value includes `complete`,
the number of retained `records` and, when the scheduler ran, per-invocation
`scheduler` statistics. Peak reservations include output allowances.

`expectations(plan_object, signer_fingerprint)` returns the approval fields.
`providers()` lists session providers. `ballot(tasks, key, decisions, output)`
signs a masked assignment. `render_report(evidence, trust, html=path)` verifies
again. `verify_receipt(evidence, trust, receipt, fingerprint, identity)`
requires the exact external receipt and approved verifier.

For `workflows.ballot`, provide one decision per token in `tasks["items"]`.
Use a number in [0, 1] or `None` for scalar items. For an item containing
`criteria`, supply the entire criterion ID map. For example, a reviewer
who found an unsupported return count could record the following decision.

```json
{"shipments": "pass", "returns": "fail"}
```

Store that object at `decisions[token]` for the corresponding item.

Use `"abstain"` for an obligation that cannot be assessed. Reviewers
must check each assignment before signing. The function checks the
reviewer key, task shape and complete decision set. The verifier checks
the signed decisions against assignments reconstructed from the plan
and both frozen answers. See [require separate marks](../user-guide/workflow-review.md#require-separate-marks).

For an [automatic panel](../user-guide/workflow-review.md#use-an-automatic-panel),
use the separate signing API. Keep the private key outside the inference
worker. The call takes a decoded assignment, two paths and a mapping
from each assigned token to one trial.

```python
from invarlock import workflows


def sign_trials(tasks, key, trials, output, *, approved_assignment, approved_member):
    workflows.machine_ballot(
        tasks, key, trials, output,
        expected_tasks=approved_assignment,
        expected_machine=approved_member,
    )
```

Obtain both values independently. Use `invarlock.workflows.contracts.digest`
on the approved assignment reconstructed from frozen answers and on the
corresponding member of the approved plan. Reading both pins from the
incoming assignment would defeat this check.

| Trial `status` | `response` | `decision` supplied to the signer |
| --- | --- | --- |
| `graded` | SHA-256 of the exact reply | Number in [0, 1] or complete criterion map with a definite score |
| `abstained` | SHA-256 of the exact reply | `None` for a scalar or complete marks with at least one abstention and no failure |
| `malformed` | SHA-256 of the exact reply | `None` |
| `infrastructure` | `None` | `None` |

Digests use `sha256:` followed by 64 lowercase hexadecimal digits.
A failing criterion still gives zero if another criterion is unknown.
Include scheduled adjudications even when the marks will go unused.
The signer rejects missing or added tokens and a task for a different
member. Keep the original response bytes protected for independent audits.

Pass `explain=True` to `workflows.render_report(evidence, trust)` for
the [advisory explanation](../user-guide/workflow-review.md#explain-a-result).
The function verifies once and returns the same profile fields plus
`explanation`. Its `variants` and `paired_usage` maps use the verified slot
and workflow IDs. For masked reviewer workflows, inspect
`explanation["reviewer_coverage"][workflow_id][side]` for primary ballot
coverage and adjudicator use. Use the original profile for receipt comparisons.
For workflows with a recorded infrastructure failure, read
`explanation["infrastructure_coverage"][workflow_id][side]`. This map is
optional. Older explanations can omit it even when a failure occurred.

Pass `case_ids=("intake/t0-case0/v0",)` to `workflows.render_report` to
open specific variants in HTML. Supply up to 50 unique, exact IDs from
the profile. This adds an unsigned `case_selection` to the returned view
and any insights file. All workflows, variants and requested explanations
remain available. Use the original profile for receipt comparisons.

`verify_records(evidence, trust)` returns the verified profile, plan and
replayed records keyed by role and slot, including reconstructed compact
traces. Pass `include_checkpoint_times=True` to attach `checkpoint_times`
to each replayed record. Its `started_ns` is the earliest attempt start
on that signed page and `ended_ns` is the page completion. These collector
timestamps can span multiple attempts. Records on a page share them. They
do not measure individual session durations or authenticate the collector's
clock. The verified profile is unchanged.
Treat the returned answers and observations as untrusted content.
Keep them private unless authorized for disclosure.
`storage_requirements(plan, trust)` checks the approved files and returns
separate journal and package projections without starting workers.
Read `storage_warning` alongside those estimates. For expanded checkpoints,
the warning also considers escaped text and repeated observations.

Use `rescore(evidence, trust, revised_plan, key, output)` only for complete
records. Supply an independently chosen revised plan to
`verify_rescore(evidence, trust, revised_plan, output)`. Only policy or
same-kind structured, numeric, text and state rules may change. The original
remains intact. Both functions expect the collector's key identity by default.
For a recipient's own analysis, independently pin a different signing key
and pass its fingerprint to **both** functions.

```python
from pathlib import Path

from invarlock.engine import workflows

evidence = Path("run/evidence")
trust = Path("approved/trust.json")
revised_plan = Path("approved/revised.json")
reviewer_key = Path("private/reviewer.pem")
approved_reviewer = Path("approved/reviewer.sha256").read_text().strip()
output = Path("linked-review.json")

workflows.rescore(
    evidence, trust, revised_plan, reviewer_key, output,
    rescorer_fingerprint=approved_reviewer,
)
linked = workflows.verify_rescore(
    evidence, trust, revised_plan, output,
    rescorer_fingerprint=approved_reviewer,
)
```

The returned profile reflects the new rules. The associated collector,
original review, revised inventory and signer remain separately identifiable.
Changing the question, reference, runtime, judge or rubric needs new
observations. A rescore never spends inference tokens.

`precision(units, family, alpha)`, `paired_summary(pairs)` and `estimate`
are advisory. Supply `estimate` with low, central and high timing scenarios
in order of total duration. Equal totals are allowed. Use finite,
nonnegative numbers for seconds, the hourly rate and additional charges.
The [example](https://github.com/invarlock/invarlock/tree/main/examples/workflow_review)
keeps judge time, retries, storage and transfer separate.

### Qualify workflow schedules

`workflows.qualify_schedules(requirements, runs)` reads the recipient's
[requirements](contracts.md#workflow-schedule-qualification) and a
mapping from each required run name to its signed review directory.
The check runs on CPU without a worker, model or signing key.

```python
from pathlib import Path

from invarlock.engine import workflows

result = workflows.qualify_schedules(
    Path("approved/requirements.json"),
    {"serial": Path("serial/evidence"), "batch": Path("batch/evidence")},
)
print(result["verified"], result["result"], result["owner_decision"])
```

Check both `verified` and `result`. A verified comparison can report
`qualified`, `changed` or `insufficient_evidence`. Keep the original
workflow policy results separate. The owner decision stays unset.
See the [CLI results](cli.md#qualify-workflow-schedules) for the
corresponding exit codes.

### Operator-supplied simulators

For a trusted offline implementation, use the separately approved identity
and a local function. The function takes `slot, fixture, history, name,
arguments`. Each history item contains `name`, `arguments` and `response`.
Reconstruct state from the named fixture and preceding calls on every
invocation, including after an interruption. Return exactly `ok` (Boolean),
`observation` (JSON) and `state` (a SHA-256 commitment). A refused call must
leave the state unchanged. Only deterministic local simulation is supported.
The host authenticates the implementation and fixture before registration.

```python
from invarlock.engine import workflows


def collect_sides(plan, trust, key, journal, approved_identity, local_handler):
    with workflows.simulator(approved_identity, local_handler):
        for side in ("baseline", "subject"):
            result = workflows.collect(plan, trust, key, journal, side)
            if not result["complete"]:
                raise RuntimeError(f"Resume {side} before switching")
```

Registering the same handler during verification additionally checks each
observation. Without the handler, replay checks the collector's signed
observations and state commitments. A commitment alone cannot prove that a
private implementation applied the intended effect.

### Separate checkers

Use `workflows.assessment_requests(plan, trust, journal, include_inputs=True)`
or the [private request export](../user-guide/workflow-review.md#check-projects-and-protected-observations).
For each export take the plan digest, slot, side and case from the
independently approved schedule. Check their binding before evaluating.
The collector checks the result again against its authenticated sessions.

```python
from invarlock.engine import workflows


def checked_inputs(export, plan_id, slot, side, case):
    record = workflows.verify_assessment_input(export, plan_id, slot, side, case)
    return record["answer"], workflows.calls(record)
```

Apply the pinned method to the exact answer, calls and approved private
material. On a completed check, call
`workflows.attest(export["request"], checker_key, outcome, details, resources)`.
Use a separate private checker key. Only include approved, non-sensitive
observations in `details`. Each signed object is limited to 8 KiB. An ordinary
assessment accepts `passed`, `failed`, `manual`, `execute` or `infrastructure`.
Referrals stay open until the required evidence exists. Establish the
required review and execution rules before issuing final observations.

### Ordered project checks

For a protected `suite`, verify the assessment input first. Pass the exact
answer string to `workflows.project_requests(suite, answer)` to inspect the
jobs without executing code. Both launchers below follow the same order.

| Submission | Jobs in order |
|---|---|
| Clean start, invalid submission or no applicable change | `before` on the starting tree |
| Valid repair of a faulty start | `before`, then `after` on the edited tree |
| Valid fault finding on a faulty start | `before`, then `reference`, `alternate` and `probe` |

`before` and `after` use the full input array in test order. The last three
jobs for a finding each use `[submitted_probe]`, first on the two reference
trees in order, then on the starting tree. Run them separately even when
the probe appears in the full array.

Each job contains `role`, `tree`, `driver`, `environment`, `count` and
`inputs`. Use `digest` from `invarlock.engine` for JSON commitments. It
hashes compact UTF-8 JSON with sorted object keys and a final newline.
The result is `sha256:` followed by the lowercase hex digest. The tree
commitment is the digest of the map from each path to the digest of its
file value.
`inputs` and the suite's `expected` commit to their respective ordered
arrays. A text driver's digest covers the JSON string with its exact line
endings.

#### Use the built-in worker

Supply a separately approved local Docker image ID (`sha256:` and 64
lowercase hex digits) as both `image` and `suite["environment"]`. The private
[project asset](https://github.com/invarlock/invarlock/tree/main/examples/workflow_review/projects)
contains `files`, `tests` (ordered `input` and `expected` pairs) and
`references` (file maps). Choose one driver layout when preparing the suite.

- Include the non-editable `main.py`, `main.ts` or `main.go` in every tree.
  Set `suite["driver"]` to its entry in `suite["starting"]`.
- Alternatively, add `driver` to the asset as text with no NUL characters
  and at least one character other than whitespace. Set
  `suite["driver"] = digest(asset["driver"])`. Omit the main file from every
  tree and its commitments. The launcher adds that file only to each worker
  request. Reserve the name even under case-insensitive comparison.

Go also requires a non-editable `go.mod`. Each job uses a fresh
network-disabled container. It receives the effective files and inputs.
Keep expected outputs and signing keys on the host. The 4,096-file limit
includes the driver. The starting and reference payloads including all
inputs must each fit in 14 MiB. The worker accepts up to 16 MiB per request
and returns up to 4 MiB.

```python
from invarlock.engine import workflows


def check_project(
    export, plan_id, slot, side, case, asset_path, approved_image, checker_key, resources
):
    record = workflows.verify_assessment_input(export, plan_id, slot, side, case)
    if record["answer"] is None:
        raise ValueError("No submission available for project checks")
    runs = workflows.run_project_checks(
        case["grade"]["suite"], record["answer"], asset_path, image=approved_image
    )
    workflows.attest(
        export["request"], checker_key, "checked", {"runs": runs}, resources
    )
```

#### Use an operator-supplied harness

Use `workflows.run_external_project_checks` when your approved harness
controls the file layout and execution. Pass the driver text separately
and set `suite["driver"] = digest(driver)`. The asset has only `files`,
`tests` and `references`. Pin the exact environment object below with
`suite["environment"] = digest(environment)` before collection. Supply
independently approved SHA-256 identities for the image, dependency
inventory and runner. Bind the fixed invocation, file layout and resource
limits to the runner identity.

```python
from invarlock.engine import digest, workflows


def check_external(suite, answer, asset_path, driver, image, dependencies, runner, execute):
    environment = {
        "version": 1,
        "language": suite["language"],
        "image": image,
        "dependencies": dependencies,
        "runner": runner,
        "driver": digest(driver),
    }
    return workflows.run_external_project_checks(
        suite, answer, asset_path, environment=environment, driver=driver, execute=execute
    )
```

The trusted local callback `execute(job, payload)` receives the job and
canonical JSON bytes containing exactly `environment`, `driver`, `files`
and `inputs`. The API calls it in the operator process. Never load it from
an evidence package. The callback must verify the actual runtime and
dependencies, protect the driver and test material, isolate each run
from the network, host files and keys, bound time and resources, limit
output before reading it and clean up.

Return exactly `{"request": digest(job), "status": "observed", "outputs": values}`
with one JSON value per input in order. For `interrupted`, `invalid` or
`infrastructure`, return `None` for `outputs`. Each external payload and
encoded output array has a 32 MiB limit. Both launchers limit the asset
to 32 MiB. The 14 MiB starting and reference checks cover files and inputs.
For the external harness, the separate driver and environment enter only
the 32 MiB payload check.

#### Replay and inspect individual examples

Both launchers return the ordered jobs with `status` and `outputs` added.
For an observation, `outputs` now holds the digest of the entire ordered
array. Otherwise it is null. An observed starting result that contradicts
the suite's `faulty` flag raises an error. Attest the runs as `checked` or
retain an unresolved referral.

Offline replay checks the job bindings and compares commitments without
executing the project. A vector digest alone cannot prove isolation,
locate a failure among several tests or recover an individual output.
Mechanical success still requires the declared independent review.

Keep the raw arrays with the authorized operator. To choose examples
privately from already aligned results, use `workflows.select_probes`.

```python
from invarlock.engine import workflows

controls = workflows.select_probes(
    inputs=[0, 4, 5],
    expected=[0, 1, 2],
    observed=[0, 1, 1],
    references=[[0, 1, 2]],
)
print(controls["agreeing"], controls["distinguishing"])  # [0, 1] [2]
```

Supply nonempty, equal-length JSON lists with distinct inputs. Omit
`references` or supply a nonempty list of vectors, each reproducing every
expected result. Set `allow_null=True` only when a top-level null entry
is known data. Never fill a missing observation. Canonical comparisons
distinguish `true`, `1` and `1.0`. The result includes `count`, vector
digests under `inputs`, `expected` and `observed`, reference digests or null
under `references`, and zero-based indices in input order. An empty index
list means no example of
that kind was found. The caller establishes alignment and reference
independence. Selection cannot establish how a separate probe will run.

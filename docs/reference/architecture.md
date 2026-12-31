# Architecture

> **Reference**
>
> **Surface:** The engine, its packages, data flow and trust boundaries.
>
> **Stability:** Public interfaces define the contract. Internal
> implementation details can change.
>
> **Use this page when:** Choosing where to integrate or checking which
> component signs, verifies or displays a result.

Three [CLI commands](cli.md) have different responsibilities. Choose the
evidence type first. It determines what a recipient can check and which
inputs the recipient must obtain independently.

[![Evaluate produces evidence from native comparisons, captured records, frozen answers or workflow plans. Verify checks it against independent inputs. Workflow reports also require a trust profile.](../assets/evaluation-verification-flow.svg)](../assets/evaluation-verification-flow.svg)

| Evidence | What the reviewer checks |
| --- | --- |
| [Native pack v1](artifacts.md) | Exact match, normalized NLL or an authorized deterministic scorer. Check both model and runtime identities, schedule, policy and signer. A request digest selects receipt v2 and is mandatory for `llama_cpp` or `vllm_offline` on either side. Without a digest the receipt is v1. |
| [Captured pack v2](evaluation-records.md) | Check both complete runs, request, policy and signer. Replay eligible scores from retained facts or check the attribution of recorded scores. Receipt v3 identifies the `captured_comparison` scope. |
| [Judge envelope](judge-measurements.md) | Check the frozen answers, admitted ratings and analysis against the recipient policy. A native judge also retains the runtime capture. |
| [Combined evidence set](evidence-sets.md) | Check the shared inputs and both component results. The captured comparison and required judge retain separate decision rules. |
| [Workflow review](../user-guide/workflow-review.md) | Check signed sessions against the approved plan, case inventory and signers. Replay each workflow's grading and policy using the retained observations. |

## Transaction boundaries

| Command | Reads | Produces |
| --- | --- | --- |
| `invarlock evaluate` | A request and its inputs | Measurements and the policy result in the selected evidence format |
| `invarlock verify` | Evidence and independent trust inputs | A verification result and a receipt where required or requested |
| `invarlock report` | Retained evidence | A view of the findings and optional files outside the evidence directory |

For a native or captured pack, rendering checks the inventory and any
embedded signature, then reads the stored comparison. It does not discover
a nearby receipt. [Client packages](../user-guide/client-handoff.md) can
include an explicitly supplied receipt snapshot. Judge reporting replays
the retained measurements.

Multiple recipients can verify the same signed pack without changing it.
Each recipient supplies their own expectations. A signed receipt can
record rejection. The deployment owner still decides whether the result
covers the intended use.

An unsigned captured pack can support local review. A verification attempt
can issue a signed rejection, but it cannot authenticate an absent evidence
signature. Captured comparisons describe the submitted runs. They cannot
establish which model executed behind a service. The recipient can limit
the work spent on replay. See [captured results](../user-guide/captured-results.md)
for the inputs and limits.

## Core layers

For a native pack, each layer owns a different check.

| Layer | Responsibility |
| --- | --- |
| Request | Select the two artifacts, dataset or schedule, metric or scorer, policy, execution mode and destination. |
| Runtime provider ABI | Identify each artifact. Emit an ordered scoring observation and a provider receipt. |
| Comparison | Pair both sides with the schedule. Derive the scores, interval and policy checks. |
| Evidence writer | Bind the request, identities, provider outputs, pairs and report in one signed inventory. |
| Independent verifier | Reconstruct the comparison and check its identities and policy against recipient expectations. |
| Report renderer | Present the retained findings and write the requested external outputs. |

## Trust boundaries

The evidence signature binds the submitted bytes to a key. The verifier
must decide independently which key is authorized and what those bytes
should describe. For a native pack, obtain the exact policy file, the two
artifact and runtime digests, the schedule digest and the expected
evidence-signer fingerprint. Pin the normalized request if either side uses
`llama_cpp` or `vllm_offline`. These values cannot replace captured run pins or a
[judge recipient policy](judge-measurements.md#replay-authentication-and-acceptance).

Use a verifier-controlled key to sign the receipt outside the pack. Keep
the two roles separate in the recipient's key-management process.

| Claim | Evidence source | Independent verification action |
| --- | --- | --- |
| Which artifacts were compared | Typed artifact identities and request bindings | Re-derive identity and compare material digests |
| Which inputs were scored | Canonical schedule and ordered observation records | Recompute schedule digest, IDs, order, and input digests |
| Which runtime each side declares | Runtime manifests and provider receipts | Compare both image digests to caller-owned expected values; this does not attest execution |
| What each backend returned | Scoring observations | Validate per-record facts and observation digests |
| Which checks passed | Paired records, policy, scorer binding and report | Replay the metric and every configured limit. Independently authorize any scorer extension. |
| Who signed the pack | Manifest signature | Compare the public-key fingerprint to the caller anchor |
| Which verdict the verifier issued | External receipt | Verify the signature, identity, fingerprint, anchors and manifest digest. Read the recorded verdict. |

Host-orchestrated runtime execution has a second boundary. Each side runs in its
own worker with an independently pinned image, selected device, and entrypoint
profile. The worker has a read-only job, schedule, artifact, and closed support
resources plus one isolated writable output directory. It never receives the
other artifact or either signing key. An observed container boundary,
digest-bearing image identity, offline execution, disabled remote code, and
disabled third-party plugins are required for each side. These bindings describe
the observed execution envelope; an image digest alone is not proof of every
property of the host or accelerator.

The [inline local-judge route](judge-measurements.md#native-local-judge-collection)
is a separate path: baseline, subject and judge run sequentially in one
operator-started strict container. A signing key mounted there is available to
the trusted runtime process; that route does not provide host-separated signing.

## Package boundaries

The core distribution includes the transactions, public contracts, the
runtime provider ABI and the maintained providers. The providers
register in the `invarlock.runtime_providers` entry-point group.
Installing the core package alone does not install all backend runtimes.

The `diagnostics` extra supplies NumPy for observation-only diagnostics.
The `vision-text` extra supplies Pillow. The `judge` extra supplies SDKs
for collecting new ratings. Offline imports, verification and reporting
do not need the Inspect or OpenAI SDKs. Preflight and replay make no
hosted service calls.

```text
invarlock
├── request + evidence contracts
├── evaluate / verify / report transactions
├── all maintained runtime providers + provider ABI
├── bounded judge collection
├── observation-only diagnostics
└── canonical verifier + renderer

public dependency extras
├── diagnostics
├── vision-text
└── judge
```

See [Runtime providers](runtime-providers.md) for the extension contract.

## Native data flow

1. The request loader resolves all file references beneath the request root,
   without following symbolic links, and authenticates the exact source bytes.
2. In run mode, pinned local JSONL is transformed deterministically into the
   canonical schedule. In the host-orchestrated path, the CLI launches one independently digest-bound
   Docker or Podman worker per side. Both workers score the same schedule, and
   the host validates their complete side results. Import mode authenticates a
   supplied canonical schedule and complete runtime sidecars.
3. The engine selects exact match, normalized NLL, native judge, or an explicitly
   authorized deterministic text scorer. Exact match replays paired outcome
   counts, the exact McNemar probability and Newcombe 95% interval. Normalized
   NLL and scorer-extension deltas use the fixed 2,048-replicate schedule interval.
   Native judge freezes the exact native capture, derives answer-dependent plan
   bindings, collects bounded ratings through the selected collector,
   and applies its fixed-benchmark analysis. Each scorer preserves its own
   statistical assumptions and conservative policy bound.
4. Publication signs the manifest or judge envelope and publishes a
   complete directory without replacing an existing destination.
5. Verification replays the chosen contract under independent inputs.
   Native pack verification writes a separate signed receipt. Judge
   verification signs a receipt when requested.
6. Reporting explains the retained outcome. A successful render can
   describe a failed policy.

For native deterministic evidence, run and import differ before bundle assembly.
Host-orchestrated run mode asks each
isolated worker to emit the sidecars. Import mode authenticates supplied
sidecars and re-derives their identities and pairs. Both reach the same
canonical pack and independent verifier. CPU workers and workers assigned to
distinct explicit CUDA indexes may run in parallel. Generic CUDA, a shared CUDA
index, and CPU/CUDA pairs run sequentially. In every case, the authenticated
schedule and record IDs establish the pairing invariant.

The exact inventory is documented in [Evidence artifacts](artifacts.md); the
decision and receipt shapes are documented in [Reports and receipts](reports.md).

The [judge measurement reference](judge-measurements.md) defines the separate
frozen-answer collection and replay flow, missing-measurement handling, fixed
benchmark statistical scope, and recipient-owned plan, result, and signer pins.

## Public interfaces and internal modules<span id="stable-and-internal-surfaces"></span>

Embedding applications should use `invarlock.engine`. Provider implementations
use the runtime-provider ABI in `invarlock.core.runtime_provider`. An embedding
that selects a scorer extension supplies an explicitly authorized
`ScorerExtensionRegistry` to evaluation and verification. Other modules
that encode, decode, or verify individual internal files are implementation
details unless a page explicitly calls them public.

The schemas under `contracts/` are public inspection and interchange contracts.
The Python implementation remains authoritative for semantic cross-file replay,
safe filesystem traversal, and transaction behavior that cannot be expressed by
JSON Schema alone.

## Related documentation

- [Evaluation lifecycle and failures](lifecycle.md) follows the transaction boundaries from
  request loading through publication, verification, and rendering.
- [Evidence artifacts](artifacts.md) inventories the canonical bundle and its
  dependency chain.
- [Public contracts](contracts.md) defines the stable interchange formats.
- [Runtime providers](runtime-providers.md) describes the ABI boundary around
  backend-specific execution.

## Workflow sessions

The [session plan](../user-guide/workflow-review.md) uses a host journal.
The host controls tool state, grading, signing and publication. For
`vllm_offline`, preflight runs a local tokenizer and a resident inference
worker handles one deployment at a time.

For [`hosted_chat`](../user-guide/workflow-review.md#plan-a-hosted-deployment-offline),
preflight estimates input size from request bytes plus a declared allowance.
Collection requires a separate permit for each hosted side and sends the
model-visible history to the service. The CPU verifier reconstructs each
request and checks its digest offline. It relies on the collector for
answers and reported usage. The settings digest cannot identify hidden
weights.

The verifier restores plan order and replays grading and policy before
rendering. It relies on signed observations for generation, device facts,
isolated test output and any tool transitions it cannot recompute.

For an explained report the verifier supplies the profile, approved plan
and records from one read. The presentation layer derives diagnostic labels
and conditional usage from those records. The acceptance engine never
consumes those labels. Numeric grading and its explanation share a single
comparison rule, including the optional exact decimal method.

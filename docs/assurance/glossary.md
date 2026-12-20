# Assurance glossary

> **Assurance note**
>
> **In plain language:** Use these terms to tell what was measured,
> what the verifier checked and who can approve a change.
>
> **Question:** What does this term mean in a comparison or receipt?
>
> **Decision use:** Match a claim to the evidence and authority behind it.
>
> **Evidence:** The [public contracts](../reference/contracts.md),
> [decision rules](decision-semantics.md) and [verification results](assurance-case.md#result-states).

## Decisions and responsibilities

**Assurance claim** describes what the evidence supports, for which inputs
and under which assumptions. A verified pass is one part of that claim.

**Acceptance policy** defines the thresholds and other checks applied to
the measurements. Native pack v1 binds the original policy bytes. Captured
comparisons bind canonical policy JSON. Judges have an analysis policy and
a separate recipient policy.

**Policy provenance** records who approved a policy, its scope, rationale,
version and effective dates. A digest identifies the policy. Keep its
approval history separately.

**Finite-sample decision** applies to the fixed cases and declared rules.
It gives no guarantee about a broader population or future traffic.

**Recipient acceptance** means the evidence or transported statement meets
the recipient's independently controlled requirements. Those requirements
can change after evaluation. A deployment decision may require more evidence.

**Evidence signer** signs the evidence for an executed or imported comparison.
The signature authenticates the bytes under a key. The recipient separately
checks key authorization and measurement credibility.

**Verifier** checks submitted evidence against approved inputs and records
the result. The evidence signer and verifier have different signing roles.

**Decision owner** assesses whether the scoped result and remaining assumptions
are sufficient for the intended use. Record that decision outside the pack.

## Evidence and replay

**Evidence pack** is the fixed collection of files for one evaluation.
Native exact match, normalized NLL and deterministic extensions use
`invarlock/evidence-pack-v1`. Captured comparisons use
`invarlock/evidence-pack-v2`. Judge measurements have a separate contract.

**Comparison ID** labels a comparison. To verify the exact files, use the
manifest digest and the required trust inputs. The label alone is insufficient.

**Comparison report** records the scores, interval, policy checks and decision.
Native `invarlock/comparison-report-v3` supports sample qualification and an
optional exact-match accuracy floor. Replay retains v1 and v2 semantics.
Captured evidence uses `invarlock/multi-metric-comparison-v1`.

**Captured comparison** pairs retained evaluator records. The
`scoring_assurance` field distinguishes scores recomputed from retained
facts from recorded scores whose aggregation the verifier replays.

**Bounded judge measurement** rates frozen answers under a specified rubric,
scale and trial plan. Replay checks the retained calls, parsing, declared
units and analysis. Judge quality and unit independence need separate support.

**Required decision role** includes a judge metric in the checks that must
pass. An advisory pass can be verified but cannot authorize acceptance.

**Evidence set** links an eligible recomputed captured comparison to a
required judge. [Set verification](../reference/evidence-sets.md) checks
the same complete inputs and both component results. The combined result
is local. It adds no joint signature or confidence guarantee.

**Independent verification** uses expectations controlled outside the submitted
bundle. The same organization can evaluate and verify if the submission
cannot redefine those expectations.

**Verifier-owned replay** reconstructs pairing, supported scores, intervals
and decisions from retained facts. It makes no new model or judge calls.

**Signed verification receipt** records the verifier's statement about a
pack, the expected bindings and the result. A valid receipt can record a
rejection. [Authenticate the receipt and read its verdict](../reference/reports.md#signed-verification-receipt)
as two separate checks.

| Receipt | Scope |
| --- | --- |
| `invarlock/evidence-verification-receipt-v1` | Native pack v1 without a normalized-request anchor |
| `invarlock/evidence-verification-receipt-v2` | Native pack v1 with that anchor |
| `invarlock/evidence-verification-receipt-v3` | Captured comparison |
| `invarlock/judge-measurement-verification-receipt-v1` | Signed result for a bounded judge |

**Acceptance attestation** transports a native v1 or v2 receipt in an
in-toto/DSSE envelope. The [recipient](../reference/acceptance-attestations.md)
checks the envelope, embedded receipt, subject and current policy. Full
pack replay and proof of execution are separate operations.

**Execution attestation** binds a measured runtime to a workload and
result through an independently trusted mechanism.

## Identity and pairing

**Anchor** is a value the recipient obtains independently, such as an
approved policy or expected signer fingerprint. The required inputs depend
on the [evidence family](acceptance-checklist.md).

**Fingerprint** is the `sha256:` digest of the raw 32-byte Ed25519 public key.
It identifies a key. The recipient decides who may use it and for what role.

**Canonical JSON** uses UTF-8, sorted object keys, compact separators and
finite numbers. Each contract specifies whether to include a final line feed.
Use that encoding to reproduce a digest.

**Artifact identity** is a provider-specific document describing the model
material, such as a checkpoint revision and tokenizer bindings.

**Material digest** identifies the underlying material. The identity document
describing that material has its own digest.

**Provider ABI** is the versioned interface for authenticating artifacts and
producing identities, provider receipts and per-record observations.

**Runtime digest** identifies a declared runtime image. Verifying it checks
the image identity recorded for that side.

**Runtime manifest** binds the report, configuration, provider evidence,
declared container settings and image digest for one side.

**Hosted service identity** describes the service configuration and
observation window. Hosted runs use `artifact_digest: null`. Hidden model
weights and later service behavior remain unknown.

**Schedule** fixes the task, dataset coordinates, ordered native records,
input parts, digests and expected outputs. A judge trial schedule additionally
identifies the planned sides and repetitions.

**Planned case set** fixes captured IDs, inputs, expected values and metadata
independently of export order and observed outputs. Approving
`expected_case_set_digest` before collection can reveal [shared omissions](pairing-and-replay.md#matching-records-and-checking-coverage).

**Paired record** matches a baseline observation to a subject observation.
Native matching requires the same scheduled position, ID and input digest.
Captured matching uses unique IDs and equal case facts.

**Independent unit** is the group assumed to contribute one independent
observation. A judge averages repetitions within cases and cases within
each unit. A captured source warning alone does not group observations.

## Scores and uncertainty

**Exact-match delta** measures the change in literal matches. Native reports
sum the paired differences, divide by the pair count and multiply by 100
for percentage points. Captured reports subtract the rounded side means
in score units. See [arithmetic and replay](decision-semantics.md#arithmetic-and-replay).

**Normalized NLL per UTF-8 byte** is the negative log likelihood of the
expected continuation divided by its UTF-8 byte count. The comparison
divides the subject mean by the baseline mean, with equal weight per record.

**Derived perplexity interpretation** uses comparable tokenizer and token
counts. For each side compute `-math.fsum(logprob_sums) / total_tokens`.
Exponentiate the difference between subject and baseline results. This
optional value has no policy threshold.

**Scorer extension** is an authorized deterministic text scorer. It returns
one score in `[0, 1]` per record. The core computes the means, paired
percentage-point change, interval and verdict.

**Metric-specific paired interval** keeps both sides together. Native exact
match uses the lower end of a paired Newcombe interval. Native NLL uses
the upper end of a paired bootstrap ratio interval. Deterministic extensions
use the lower end of a paired bootstrap delta interval.

**Sample qualification** combines a minimum pair count and a maximum interval
width in native v2 and v3 comparison reports. A v3 exact-match policy may
also set a separate minimum accuracy for both sides.

**Slice** is a group specified in the captured policy using metadata.
A joint slice requires all listed conditions. A group suggested during
review has no effect on the recorded decision.

## Review and correction

**Renderer** presents retained results and their signature status.
[Reports and job summaries](../reference/reports.md#keep-rendering-separate-from-recipient-acceptance)
cannot grant recipient acceptance.

**Diagnostic observation** describes supplied arrays or traces. Signing
the payload binds its bytes. Collection quality, alignment and relevance
remain questions for the reviewer.

**Exact-match edit sensitivity** asks how many subject outcomes must flip
to change a native v3 verdict under fixed inputs. The
[advisory](decision-semantics.md#explore-hypothetical-exact-match-edits)
can establish a witness or bound within its search limits. It cannot
estimate how often a new run will fail.

**Score contribution explanation** reconciles an additive score with supplied
case means and weights. A [residual](../reference/evaluation-records.md#explain-an-additive-score-change)
alone cannot identify the cause of a discrepancy.

**Correction of an assessment** documents an error and links independently
verified replacement evidence while preserving the original. A
[correction](../user-guide/hosted-service-requalification.md#rehearse-a-correction-of-an-actual-error)
does not establish a new observation or automatically revoke downstream
approvals.

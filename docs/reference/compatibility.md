# Supported evidence formats

> **Reference**
>
> **Surface:** Native comparison reports, signed receipts, acceptance attestations
> and workflow reviews.
>
> **Stability:** Each format identifier fixes the meaning of its fields.
>
> **Use this page when:** Choosing a verifier for retained evidence or
> rebuilding a comparison from recorded observations.

## What the verifier accepts

A native `invarlock/evidence-pack-v1` must contain
`invarlock/comparison-report-v3` at `reports/evaluation.report.json`.
The pack, report and receipt have independent version numbers. For exact
match, evaluation and verification both use `newcombe_hybrid_score_paired_v2`.

| Native receipt | When to use it |
| --- | --- |
| `invarlock/evidence-verification-receipt-v1` | The recipient checks the required anchors without a separate request digest. |
| `invarlock/evidence-verification-receipt-v2` | The recipient supplies an independently approved normalized request digest with `--expected-request-digest`. This is required for `llama_cpp` or `vllm_offline` on either side. |

An [acceptance attestation](acceptance-attestations.md) uses contract
label `0.15.0` for either receipt. This label is independent of the
installed package version. The recipient still checks the signers, trust
inputs and technical decision against their own policy.

[Captured comparisons](evaluation-records.md) and
[judge measurements](judge-measurements.md) have separate formats.

## Regenerate a comparison

Native verification, reporting and acceptance require report v3. Keep
packs with report v1 or v2 and their original receipts intact for audit.
A new import has its own request, manifest and signature. A recipient
must approve the new inputs independently before relying on the result.

If the report format is unsupported, native verification returns exit
code `4` without a verdict or a new receipt. Editing the format field would
invalidate the signed evidence. A receipt or summary alone cannot reconstruct
the comparison.

1. Obtain the original paired records, schedule and complete provider files
   for both sides. Check their source before using them. If the inputs are
   incomplete, collect a new evaluation.
2. Create a separate [import request](../user-guide/evaluation-request.md#import-mode)
   with the approved policy and a fresh output directory. Run
   `invarlock evaluate` on the request. An import checks the recorded
   observations and rebuilds the comparison without running either model.
3. Give the recipient the new pack and arrange independent access to its
   trust inputs. The recipient [verifies the comparison](../user-guide/evidence-and-verification.md)
   and signs a new receipt. Check integrity and the policy verdict separately.

See the [public examples](../user-guide/public-evidence.md#published-evidence)
for comparisons that identify both the imported observations and their source.

## Workflow review compatibility

Rebuild the isolated function runner and approve its new image identity
before new collection. Its source limit is 65,536 UTF-8 bytes. An earlier
reader could consume a 65,537th byte. Historical replay accepts that
boundary for retained observations. A longer submission could have been
truncated and cannot establish a result for the complete submission.
See the [worker limits](../user-guide/workflow-review.md) for the separate
scripted and project paths.

New diagnostic bounds and reason labels are derived on review. Existing
signed policy inputs and outcomes stay in force. Regenerate explanations
from the original package and independent trust file when comparing reports.

New examples select `workflow-plan-v2`. Use a reader that supports both
the plan and its corresponding profile. The signed index and external trust
file still bind the exact plan. A v1-only reader rejects a v2 plan.
Keep the original v1 plan and reader to reproduce historical approvals.
Changing versions requires fresh approval and collection. A linked rescore
can change supported rules within a version only.

Both the collector and verifier must recognize
[hosted chat](../user-guide/workflow-review.md#plan-a-hosted-deployment-offline)
to use `hosted_chat` on either side of a compact v2 plan. Earlier readers
reject that provider. Existing synthetic and offline plans keep their
original settings. Changing a deployment requires new trust inputs and
collection. A service permit covers one plan and side during collection.
Keep it separate from recipient inputs. Offline replay checks the request
against the recorded history and relies on the collector for the response
and reported usage. A hosted side with no reported usage has null token
totals. The artifact digest identifies service settings.
It cannot authenticate hidden weights or turn service observations into
native execution evidence.

For `openrouter-tools-v1`, pin a collector and verifier that both
understand the [native function messages](contracts.md#hosted-workflow-deployments).
Earlier readers reject this profile. A change of message format changes
the rendered inputs and requires fresh collection.

Plans that omit `settings.max_call_metadata_bytes` keep their original
digest and 768-byte limit. Before adding the field, pin a collector and
verifier that recognize it. Even an explicit `768` changes the settings
and plan digests. Recompute `artifact`, obtain new independent trust
inputs and a matching permit, and collect into a fresh journal. Keep
the original plan and pinned verifier for prior evidence.

Masked assignments with `rating.method` set to `all-required-v1` need a
reader and signer that understand [criterion ballots](contracts.md#workflow-plan-and-review).
Earlier readers that support only scalar marks reject the new fields.
An original scalar vote cannot establish which requirements the reviewer
checked. Keep it with the original plan. Obtain separate approval and
fresh observations for a changed criterion schedule. Workflows that
omit the method keep their original scoring and replay behavior.

An [automatic panel](../user-guide/workflow-review.md#use-an-automatic-panel)
requires a signer and verifier that recognize `machine_panel`. Earlier
readers reject the extra field. A standard masked ballot cannot substitute
for a machine ballot. Keep the original assignments, signatures, plans
and readers for earlier reviews. Changing panel type requires separate
approval and new observations.

V1 preserves its decoded-number ratings and descriptive policy. In
particular, a missing critical subject grade on a descriptive workflow
could coexist with an overall pass. Current reports flag this gap on
historical evidence while preserving the recorded decision.

Use a verifier with [workflow plan support](contracts.md#workflow-plan-and-review)
for disjoint reviews and the offline vLLM runtime profile. Keep the exact
original verifier, wheel, approvals and signed directory for older runs.
Plans without the optional compact encoding and text checks retain their
earlier interpretation. A compact plan requires a reader with
`workflow-replies-v1` support. Use a fresh journal when changing encodings.
Current storage preflight can warn about escaped text and repeated reads
while preserving the earlier numeric estimates. Workflow case selection
changes the report view only. Keep the full evidence and trust profile.
Typed functions, multi-file projects and signed assessments require a
reader supporting the corresponding compact plan fields. An explicit
`packaging` declaration selects a signed `workflow-volumes-v1` index.
Earlier single-directory reviews still use `workflow-review-v1`. Do not
rename or flatten volumes. Changing the layout requires fresh approvals.
Keep the original plan and directory when issuing a recipient rescore.
The collector-signed verifier does not accept a recipient signature by default.
An explicit `continuation_priority` field requires a collector and reader
that support [reserved tool turns](../user-guide/workflow-review.md#reserve-capacity-for-tool-replies).
Earlier closed plan schemas reject it. Omission preserves the original
order. Changing it requires fresh approvals, a new journal and separate
schedule qualification. Keep the original plan and build for recovery.

Older local judge collectors may reject more than 1,000 planned calls.
Grouping retained trials does not alter the independent unit. A workflow
review cannot replace native, captured, imported or judge evidence in a
historical receipt or same-answer evidence set.

An explicit `arithmetic: decimal-v1` requires a reader supporting the
[decimal rule](../user-guide/workflow-review.md#check-decimal-boundaries).
Omitting it retains the original numeric interpretation. An explained
report is an optional presentation of an existing review. A verifier
receipt covers the original profile only.

Keep the matching development wheel for prerelease reviews. Earlier
development builds could label an interrupted software session as an
invalid call when a denied action preceded the stop. Current replay keeps
the terminal cause and checks the starting observations even if a later
run was interrupted. A conflicting signed profile fails verification.
Preserve the original records and verifier for investigating such a mismatch.

Current project replay also rejects two agreeing defect references that
contradict a matching indexed expectation, and conflicting results for an
identical starting invocation. Protected vector replay can make these
checks only when the complete vector is the same single input. Preserve
conflicting records for investigation. A new checker or corrected
expectation needs a separately approved evaluation.

Older plans allow unlisted project defect probes. An operator can now
approve `probe_domain: indexed-inputs-v1` for an exhaustive finite set.
This changes the inventory and can change which observations are required.
Use a new plan and a verifier that supports this field. Existing signed
results retain their original probe rules.

For [ordered project checks](api-guide.md#ordered-project-checks), both
the detached driver and the operator-supplied harness use the existing
protected run records. Changing the committed trees, driver or environment
requires a newly approved suite and fresh runs. Replay never loads the
driver or callback. The local `select_probes` helper needs the original
aligned arrays. Its selections cannot replace signed observations or
recover individual results from a vector digest.

A plan requesting [batch invariance](../user-guide/workflow-review.md#test-batch-invariance)
requires a worker and verifier that understand `settings.batch_invariant`
and the matching provider receipt field. Earlier plans omit both fields
and retain their original meaning. Replay those runs with their pinned
verifiers. Enabling the mode changes the plan digest and requires new
trust inputs, a fresh journal and new collection.

The optional [token evidence](contracts.md#token-evidence) setting also
requires worker and verifier support. It is independent of batch
invariance. Earlier signed replies still replay under their original
plans. Decoded text cannot supply a missing token digest, stop ID or
admission record. Collect new evidence to qualify those schedules.

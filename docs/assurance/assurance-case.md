# Assurance case

> **Assurance note**
>
> **In plain language:** A signed result can show that a model change failed
> its policy. Check both the evidence and the decision.
>
> **Question:** What can I conclude from a verified comparison?
>
> **Decision use:** Decide whether the recorded result supports a specific
> change and which assumptions still need review.
>
> **Evidence:** The original pack, independent trust inputs, replay result
> and applicable verifier receipt.

## What a verified pass means<span id="top-level-claim"></span>

A verified pass means the subject met the specified policy against the
baseline on the fixed schedule. The claim depends on which facts the verifier
could reconstruct. Deployment, safety and performance on other inputs need
their own evidence.

Consider the [retained Gemma 4 comparison](https://github.com/invarlock/invarlock/tree/main/examples/evaluator-qualification/signed-transactions/gemma4-lm-evaluation-harness).
Across 400 cases the subject gained 8 exact matches and lost 14. The observed
change was −1.5 percentage points. The policy allowed a drop of 2 points,
but applied that limit to the **lower end** of the paired interval, about
−3.84 points. The evidence verified and the policy rejected the change.
The interval also included zero. The rejection tells you that the evidence
fell short of the required assurance.

## Result states

For native exact match, normalized NLL and deterministic extensions, read
the exit status and JSON from `invarlock verify` together.

| Result | What to do |
| --- | --- |
| Exit `0` and a verified pass | Review the assumptions below before relying on the result. |
| Exit `7` with intact evidence and a failed policy | Preserve the rejection. Identify the failed check. |
| Verification incomplete or integrity check failed | Resolve the verification problem. Draw no conclusion about the model from that failure. |

For either completed policy result, confirm `integrity_ok: true`,
`assurance_status: verified` and `authenticity: pinned`.

- A **pass** has `ok: true` and `policy_verdict: pass`.
- A **policy rejection** has `ok: false` and `policy_verdict: fail`.

A verifier can issue a signed rejection when it can safely form a statement.
Some errors leave no receipt. When reading a
[signed verification receipt](../reference/reports.md#signed-verification-receipt),
`verify_signed_verification_receipt(...).ok` tells you whether the receipt
authenticates. Read `statement["verdict"]["ok"]` separately to learn whether
the verifier accepted the comparison.

## What each evidence type supports<span id="evidence-family-scope"></span>

Choose the [decision contract](decision-semantics.md#choose-the-decision-contract)
before interpreting a result.

| Evidence | What the verifier can establish |
| --- | --- |
| Native pack v1 | Artifact and runtime identities match the approved inputs. Ordered observations reproduce the scores, interval and policy result. |
| [Captured comparison](../user-guide/captured-results.md) | Complete runs and request match the approved bindings. Every metric and slice replays. Imported facts still depend on the source. |
| [Bounded judge](../reference/judge-measurements.md) | Frozen answers, retained trials, grouping and analysis match the plan. Native judge evidence also binds provider capture. Judge quality and unit independence require separate support. |
| [Evidence set](../reference/evidence-sets.md) | An eligible recomputed captured comparison and a required judge share the same complete inputs and both pass. Each interval keeps its original scope. |

A captured or judge result can be `regression` or `insufficient_evidence`
after successful replay. The two contracts use different rules for those
labels. An advisory judge pass cannot authorize acceptance. See the
[recipient checks](acceptance-checklist.md#check-captured-and-judge-evidence).

## How the verifier checks a native comparison<span id="assurance-argument"></span>

For a native `invarlock/evidence-pack-v1` comparison, start with expectations
approved outside the submitted evidence. The same team can evaluate and
verify if it controls those expectations independently.

1. **Identify the comparison.** Match the baseline and subject artifact
   identities, canonical schedule digest, both runtime digests, expected
   evidence signer and exact policy bytes. Match the normalized-request
   digest whenever supplied. It is required if either side uses `llama_cpp`
   or `vllm_offline`.
2. **Authenticate the pack.** Check the signed manifest, file inventory,
   checksums and input bindings. An embedded public key alone cannot
   establish who was authorized to sign.
3. **Rebuild the pairs.** Both provider observations must name the same
   ordered records and input digests. Recompute the scores from retained
   facts or replay the independently authorized scorer twice. See
   [Pairing and replay](pairing-and-replay.md).
4. **Rebuild the report.** Recompute the comparison, interval, policy
   threshold and any count, width or side-accuracy checks. Require the stored
   canonical report to match. See [Decision rules and calculations](decision-semantics.md).
5. **Record the result.** A signed receipt binds the manifest digest,
   expected identities, policy digest and verdict to the verifier's
   identity and key. Keep the approved policy bytes separately.

See [Public contracts](../reference/contracts.md) and the
[evaluation transaction](https://github.com/invarlock/invarlock/blob/main/src/invarlock/evaluation_transaction.py),
[evidence contract](https://github.com/invarlock/invarlock/blob/main/src/invarlock/evidence_pack_contract.py)
and [independent verifier](https://github.com/invarlock/invarlock/blob/main/src/invarlock/evidence_pack_verification.py).

## Check absolute performance<span id="what-a-passing-result-establishes"></span>

A pass can coexist with individual losses, a lower subject mean or weak
absolute performance on both sides. Check which
[thresholds](decision-semantics.md#exact-match-change-in-percentage-points) were
actually required. A policy that limits the change alone sets no absolute
accuracy floor.

## When to withhold approval<span id="assumptions-and-defeaters"></span>

Check these conditions even if `ok` is true. Record any unresolved issue
beside the evidence before making a downstream decision.

| Question | Reason to withhold reliance |
| --- | --- |
| Who authorized each key and the independent inputs? | A fingerprint came only from the bundle, a key was revoked or the submitter could replace the expected values. |
| Is the baseline suitable? | The reference is obsolete, compromised or inappropriate for this task. |
| Was the comparison fixed in advance? | Someone selected cases, thresholds, retries or a favorable run after inspecting results. |
| Are the measurements credible? | No one reviewed the provider or scorer, the environment was compromised or a required external attestation is absent. |
| Is the schedule representative of the intended use? | Important groups are missing, repeated sources inflate the apparent sample size or the conclusion extends beyond the measured tasks. |

## Policy provenance

Keep the policy digest, version, author, approver, threshold rationale,
effective dates, scope and exception procedure. A digest identifies the
policy bytes. Approval records establish who chose them and why.

Changing the evaluated policy requires new evidence. A recipient may decline
a historical pass under its own current requirements while preserving the
original technical verdict.

## What a portable receipt establishes<span id="portable-receipt-and-current-recipient-acceptance"></span>

The [acceptance-attestation wrapper](../reference/acceptance-attestations.md)
carries native receipt v1 or v2 in an in-toto/DSSE envelope.
`verify_acceptance_attestation` authenticates the envelope and receipt,
checks the independently expected subject and applies the recipient's
signer, version and freshness rules. A new envelope cannot refresh undated
evidence. Source descriptions and metric context remain statements by the
envelope signer unless checked against the pack.

Use `invarlock verify` to replay the underlying evidence. Captured and judge
receipts have separate handoff procedures.

## What needs more evidence<span id="decision-scope-and-complementary-evidence"></span>

| Further question | Evidence to request |
| --- | --- |
| What actually ran? | Independent execution attestation bound to the workload, runtime and evidence digest. |
| Does the result repeat? | A controlled rerun with recorded input, runtime and device differences. |
| Does the result extend beyond this schedule? | A sampling design, coverage review and a separate population inference plan. |
| Is deployment appropriate? | Review of safety, security, privacy, robustness and operational requirements for the intended use. |

See [Reproducibility and provenance](reproducibility.md) and the
[Threat model](../security/threat-model.md).

## Supplementary review and corrections

[Reports](../reference/reports.md#investigate-the-observed-change) can
highlight losses, shared sources and suspected formatting differences.
A suggested case is a starting point for investigation. A retest of selected
failures cannot establish performance on the full schedule.

- [Hypothetical exact-match edits](decision-semantics.md#explore-hypothetical-exact-match-edits)
  measure sensitivity to changing supplied outcomes.
- A [score breakdown](../reference/evaluation-records.md#explain-an-additive-score-change)
  reconciles contributions to a supplied total. Check weights and units
  before attributing a residual to rounding.
- [Run optional diagnostics](../user-guide/diagnostics.md) shows how to
  summarize supplied arrays and traces. The reviewer still needs to check
  how the data was collected and aligned and what the change means.

None changes the policy verdict. To
[correct an actual error](../user-guide/hosted-service-requalification.md#correct-a-recorded-error),
preserve the original pack and receipt, identify the affected claim and
link independently verified replacement evidence. Establish correction
authority and notify affected consumers separately.

## Who creates, verifies and reports evidence<span id="evidence-ownership"></span>

`evaluate` creates evidence. `verify` replays it under the recipient's
expectations. `report` presents the recorded decision. Evaluation and
reporting can both exit successfully for a policy rejection.

For an existing signed native pack, prepare a recipient-owned
[trust profile](../reference/cli.md#verify) outside the pack. It names
the approved inputs, verifier identity and verifier signing key. Choose a
new receipt path outside the evidence directory.

```bash
invarlock verify evidence/ --trust-profile recipient/native.json \
  --receipt verification.receipt.json --json
```

Check the [result states](#result-states) and complete the
[acceptance checklist](acceptance-checklist.md).

## What a client report can establish<span id="client-report-boundary"></span>

A [client handoff](../user-guide/client-handoff.md) separates computed
policy facts from the owner's decision. An authenticated receipt snapshot
identifies a historical check against specific expectations. Recheck key
authorization and fitness for use today. A combined snapshot preserves
each component's scope without issuing a joint attestation.

## Standards<span id="standards-context"></span>

InvarLock uses [SHA-256](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.180-4.pdf)
for digests, [Ed25519](https://www.rfc-editor.org/info/rfc8032/) for evidence
and receipt signatures, and [JSON](https://www.rfc-editor.org/info/rfc8259/)
with versioned canonical encodings. These standards define primitives and
encodings. The assurance claim depends on the checks and assumptions above.

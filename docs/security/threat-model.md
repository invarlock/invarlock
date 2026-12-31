# Threat model

> **Security guidance**
>
> **In plain language:** Verification can detect changes to signed evidence.
> It cannot prove how a model ran or whether the test covered the right risks.
>
> **Objective:** Separate threats the verifier can detect from those that need
> operational controls.
>
> **Assets or boundary:** Provider inputs, signing identities, independent
> anchors, policies and signed outputs. Host and accelerator security remain
> external.
>
> **Use this page when:** Reviewing a design, assigning controls or
> investigating a failed check.

The threats below cover `evaluate`, `verify`, `report`, the portable
acceptance attestation and the public provider contracts. For each threat,
identify what the verifier checks and who owns the remaining risk.

## Security objectives

| Objective | Required property |
| --- | --- |
| Integrity | The signed manifest binds the checksums and the expected payload inventory. |
| Signer authorization | The signing key matches an independently approved fingerprint. |
| Input binding | Request, artifacts, schedule, observations and runtime identities agree across the native records. |
| Replay | The verifier reconstructs pairing, scores, statistics, applicable qualification checks and policy verdict. |
| Independent decision | The verifier obtains its policy and expected identities outside the submitted evidence. |
| Receipt accountability | A signed receipt binds the verdict and anchors to a verifier identity and key. |
| Portable acceptance | The recipient authorizes both signers, checks the subject and applies current policy. |
| Failure handling | A required check that fails or cannot complete prevents acceptance. |

Size and path limits help control resource use. The deployment still owns
availability and confidentiality. A signature leaves the contents readable.

## Assets

- Model artifacts, provider resources, schedules, expected outputs,
  prompts, responses and source metadata.
- Provider observations, receipts, runtime manifests and scorer code,
  configuration and authorization.
- Evidence, verification receipts, acceptance envelopes and the exact
  receipt bytes they carry.
- Approved policies, trust profiles, artifact and runtime identities,
  signing keys, signer registries and authorization history.

## Adversaries and failure sources

The same checks can catch a stale configuration, a damaged transfer or
a deliberate substitution. One team can maintain independent expectations
as long as the submitter cannot change the values used to review the
submission. Consider mistakes and selection bias as well as compromised
systems or stolen keys.

### Adversary capabilities<span id="adversary-capability-classes"></span>

| Who controls the input | What can go wrong | What limits the risk |
| --- | --- | --- |
| Transport provider | Changes, removes or adds material | Check the inventory, checksums, canonical form and signature. |
| Unauthorized submitter | Signs plausible evidence with a different key | Pin the authorized signer independently. |
| Authorized signer or provider | Supplies consistent but fabricated facts | Obtain an independent rerun or external execution attestation. |
| Configuration owner | Changes the approved inputs or scorer | Protect configuration and review changes outside the submitted pack. |
| Experiment owner | Selects a favorable schedule, baseline, seed or retry | Fix selection rules before results and retain all attempts. |
| Verifier operator | Issues a misleading receipt | Protect verifier keys and anchor sources. Audit consequential decisions independently. |
| Receipt consumer | Relies on an embedded key, HTML or screenshot | Authenticate the receipt and inspect the signed verdict. |
| Envelope signer | Wraps an unauthorized or stale receipt | Check both signer registries, exact subject and independent age limits. |
| Recipient policy owner | Adds contradictory or unauthorized trust records | Reject duplicates and protect policy distribution. A unique record can still be unauthorized. |

## Threats, controls and residual risk

The artifact, ordered-schedule and runtime controls in this table describe native
pack-v1. Captured and judge evidence use the distinct bindings described below.

| Threat | InvarLock control | Residual risk |
| --- | --- | --- |
| File changed, added, removed or renamed | Closed inventory, checksums, path checks and manifest signature | An authorized signer can issue a new pack with invented records. |
| Different signer | Independent signer fingerprint | The operator must distribute and revoke approved fingerprints. |
| Different policy | Digest of the independently supplied policy must match the comparison | An approved policy may still be unsuitable. |
| Different artifact | Both artifact identities must match the approved digests and the records for each side | A digest identifies the declared artifact. Execution needs separate evidence. |
| Changed cases or mismatched sides | Canonical schedule digest, unique IDs, input digests and exact ordered pairing | A schedule can still be unrepresentative or selected after seeing results. |
| Changed runtime | Independent image digests checked against both sides' records | Digest equality cannot prove that an image ran. |
| False aggregate | The verifier derives scores and report statistics from retained facts | The underlying records may be false. |
| Substituted scorer | Policy pins the extension identity, descriptor and configuration. Replay requires explicit authorization and repeatable results. | Authorized code runs inside the verifier trust boundary. |
| Observation copied from a different run | Cross-checks among artifacts, provider records, schedule, runtime, observations and report | A compromised signer can fabricate all bindings together. |
| Omitted failure or invalid score | Checks the scheduled records, success states, finite scores and canonical record-array digest | A different successful run may have been selected. |
| Unsafe request path or YAML | Bounded parsing, restricted syntax, root-confined paths, no-follow checks and output revalidation | The host and dependencies still require protection. |
| Changed worker launch | Per-side digest checks, explicit arguments, local images only, restricted environment and validated mounts | The host, engine, kernel and devices remain trusted. |
| Untrusted model or provider | Strict HF loading checks checkpoint and tokenizer material, regular files and canonical safetensors shards. It disables remote code and network access. | Native code and optional backends still need isolation. |
| Misleading report | Native rendering checks the bound report against the pack | A copied or altered view cannot authorize acceptance. |
| Stolen signing key | Stable fingerprints identify affected records | Detection, custody, revocation and replacement are external. |
| Untrusted receipt in a valid envelope | Recipient verification authenticates the receipt and requires one active verifier match | The recipient controls the registry and its updates. |
| Old receipt in a new envelope | Envelope and evidence age are checked separately | Native v1 and v2 receipts cannot satisfy a bounded evidence-age requirement. |
| Duplicate trust records | Both registries reject duplicate identity and fingerprint pairs | Operators still decide who to authorize. |
| Reformatted historical receipt | The predicate preserves exact receipt bytes, checks their digest and requires parsed-content agreement | Preservation cannot make a historical receipt current. |

## Captured and hosted evidence

The verifier checks both complete runs, normalized request, policy and
signer against independent inputs. It pairs unique IDs and checks the
retained case facts. Deterministic metrics are recomputed. For `recorded`
metrics, the verifier checks provenance and aggregates the supplied scores.
A missing required fact can leave insufficient evidence. Do not discard
cases to obtain a favorable subset.

A hosted run's service identity covers a declared configuration and
observation window. It cannot identify hidden model weights, attest
execution or predict later behavior. The caller controls collection,
scheduling, credentials and data handling. Verification operates offline.

## Bounded judge collection

The built-in `judge` scorer uses frozen answers. Native requests generate
or import provider answers before collecting ratings. Captured requests
keep the supplied answer provenance. Captured and frozen-answer requests
can import retained calls. Verification replays the measurements offline.

The plan binds task text, answers, rubric, judge settings, reference mode,
unit grouping and repetitions. Replay cannot establish statistical
independence, judge accuracy or rubric suitability. Call, token, cost,
timeout and storage limits constrain collection. Reservations alone cannot
establish actual usage or charges.

Treat task text and answers as untrusted prompt content. A matching digest
does not prevent prompt injection or judge bias. Per-case references go to
the judge only under the selected mode. They are kept out of the evaluated
model's input. Review sensitive content before collection and keep provider
credentials out of plans, evidence and reports.

A scalar score cannot reconstruct the retained requests, responses and
trial identities required by the [judge contract](../reference/judge-measurements.md).
For a [combined evidence set](../reference/evidence-sets.md), check both
members against the same complete runs and original cases. The composite
result is unsigned. Reverify both members before relying on it.

## Data flow across trust boundaries<span id="trust-boundary-data-flow"></span>

[![The evaluator signs the native manifest. The verifier supplies independent inputs, including the request digest for llama.cpp or offline vLLM, and signs a separate receipt that can record a rejection.](../assets/evidence-signer-verifier-trust.svg)](../assets/evidence-signer-verifier-trust.svg)

1. **Evaluate.** For a host-orchestrated native run, the host prepares the
   schedule. Each side runs in a separately pinned offline worker with
   reduced privileges, read-only inputs and an isolated output directory.
   The host validates both outputs and keeps the signing key outside the
   workers. A separate [inline local judge](../reference/judge-measurements.md#native-local-judge-collection)
   runs all three roles in one container that can read its mounted key.
2. **Verify.** The verifier treats the pack as untrusted and checks it
   against independent inputs. Its signature records the result, including
   a possible rejection.
3. **Review a portable attestation.** The recipient checks both signers,
   the exact subject and current policy, including freshness.
4. **Report.** A rendered view can help explain a decision. It cannot
   authorize one.

## Key attack scenarios

### Fabricated execution records<span id="mutually-consistent-fabricated-execution"></span>

A compromised evidence signer writes plausible artifact identities, runtime facts,
provider observations, reports, and a runtime digest without running the model,
then signs the pack. Internal replay can pass because every submitted binding
agrees.

Pinning the signer excludes arbitrary keys. Independent artifact, schedule
and runtime digests limit which inputs the pack can claim. Neither control
proves execution. Test that claim with an independent rerun or external
execution attestation.

### Biased schedule or run selection

An evidence signer selects favorable records, expected outputs, baseline, subject
build, seed, or run after observing results. Exact pairing and deterministic
replay still pass.

Approve the schedule digest, policy, artifacts, run-selection rules and
stopping rule before seeing results. Retain failed and superseded attempts.
Use an independently selected or held-out schedule when appropriate.

### Circular trust anchors

A decision owner copies the signer fingerprint, policy, artifact identities,
schedule, runtime or request digest from the pack and passes it to
`verify`. A match establishes only that the pack is internally consistent.

Obtain anchors from authorized configuration or another independent
channel. Compare the signed receipt with that source. When either side uses
`llama_cpp` or `vllm_offline`, review and approve the preflight request
digest before evaluation. This lets the verifier detect changes to the
bound backend, artifact or execution settings even if the submitted
bundle is internally consistent.

### Compromised verifier

A compromised verifier can sign a misleading receipt or use unauthorized
anchors. A consumer who trusts only the embedded key may accept it.

Pin the verifier identity and fingerprint outside the receipt. Separate
the two private keys and retain the independent policy, artifact, schedule,
request and runtime approvals. If the expected verifier is compromised,
require independent review before relying on its prior decisions.

### Key compromise and replayed history

A stolen key can produce a valid signature. Revocation withdraws authority
without changing whether the signature verifies. InvarLock supplies neither
trusted time nor a revocation lookup.

Record activation, expiry, revocation and rotation history. Log approval
events independently. Identify every potentially affected pack or receipt,
suspend reliance and recheck the source evidence. Reissue receipts only
after independent validation. Replace fabricated records with fresh
evidence from a trusted evaluation environment.

### An authorized envelope carries an untrusted receipt<span id="trusted-transport-signer-substitutes-technical-authority"></span>

An authorized envelope signer wraps a receipt issued by an attacker-controlled
technical verifier and supplies that verifier's embedded public key. The outer
DSSE signature is valid, but it does not authorize the inner technical
decision.

Maintain separate recipient-controlled envelope-signer and
receipt-verifier registries. Acceptance verification authenticates the inner
receipt and requires exactly one active receipt-verifier record matching both
identity and fingerprint. Embedded key material alone is not a trust anchor.

### An old receipt in a new envelope<span id="rewrapping-renews-old-evidence"></span>

An envelope signer places an old or undated receipt in a newly issued envelope
and attempts to satisfy a current freshness policy using only the envelope
time.

Constrain envelope age and receipt-authenticated evidence age
independently. A missing receipt issuance time rejects whenever evidence age is
bounded. Wrapper-supplied evaluation context cannot substitute for an
authenticated receipt timestamp.

### Denial of service through hostile evidence

A submitter provides oversized, deeply nested, symlinked, sparse, or malformed
material to consume verifier resources or escape the pack boundary.

The verifier applies contract size and count limits, strict parsing,
regular-file and path checks, symlink rejection, exact inventory checks
and bounded reads. Isolate the verification process and apply host resource
limits for untrusted input.

## Security boundaries

### Enforced by the engine

- Versioned, bounded inputs and restricted request paths.
- For signed native packs, authenticated inventory, canonical encodings,
  pinned signer, provider and input bindings, score replay and policy
  arithmetic.
- For signed native verification receipts, bindings between the verifier,
  independent anchors, manifest and decision.
- For portable acceptance, preservation of the original receipt bytes,
  authentication of both signer roles, exact subject checks and separate
  freshness requirements.

### Required from the deployment

- Protect each signing key and distribute independent trust inputs.
  Maintain the two recipient registries for portable acceptance.
- Acquire immutable artifacts and images. Protect the host, engine,
  dependencies, drivers, providers and authorized extension code.
- Review schedule and run selection, obtain execution attestation or
  independent reruns where needed, and maintain retention, revocation and
  response procedures.

The [policy-engine example](../reference/policy-engine-interop.md)
authenticates the envelope and receipt before passing selected fields to
OPA/Rego or CUE. A custom integration must also authenticate its inputs
and account for any recipient checks it omits.

## Risks in client reports<span id="client-report-boundary"></span>

Check a client receipt snapshot against independently supplied expectations.
A byline, an opaque attachment or a key in the package cannot authorize
acceptance. A summary PDF omits the replay records. Send its companion
package when the recipient needs to verify the evidence.

Check the original evidence and exports for sensitive prompts, answers,
IDs and labels before sharing. Hiding answers in a brief does not remove
the full evidence from the client package. Case filters leave the complete
`--insights` export unchanged. Renderer and delivery hashes identify
bytes and carry no signing authority.

## Respond to verification failures<span id="verification-failure-handling"></span>

1. Preserve the original evidence, command output and any receipt.
2. Separate a completed policy rejection from an input, integrity,
   authorization, binding or replay error.
3. Check whether transport, configuration or the source transaction
   caused the problem. Keep independent pins and policy intact.
4. Restore an unmodified copy if transport failed. Create new evidence
   if the signed material or evaluation inputs must change.

A verified rejection records a decision against the candidate. An invalid
pack leaves the metric outcome unverified. See the
[verification failure lab](../user-guide/verification-failure-lab.md)
for examples of both outcomes.

## What the verifier cannot establish<span id="explicit-non-goals"></span>

A successful verification leaves these questions open.

- Did the declared model and runtime actually execute, and were the
  supplied measurements truthful?
- Was the baseline appropriate? Does the schedule support the intended
  population inference and statistical power?
- Are the checkpoint, dependencies, native libraries, host, engine and
  accelerator trustworthy?
- Have safety, alignment, fairness, privacy, robustness and content risks
  been addressed for this deployment?
- Who authorizes deployment, manages identities and keys, and validates
  external policy-engine integrations?

See [Security practices](best-practices.md) for operating guidance and the
[acceptance checklist](../assurance/acceptance-checklist.md) for one evidence
decision. Portable recipient verification is specified in
[Acceptance attestations](../reference/acceptance-attestations.md).

## References

- National Institute of Standards and Technology,
  [SP 800-190: Application Container Security Guide](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-190.pdf),
  2017.
- National Institute of Standards and Technology,
  [SP 800-218: Secure Software Development Framework 1.1](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-218.pdf),
  2022.
- National Institute of Standards and Technology,
  [SP 800-57 Part 1 Revision 5: Recommendation for Key Management](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-57pt1r5.pdf),
  2020.
- in-toto project,
  [Attestation Framework Specification 1.2](https://github.com/in-toto/attestation/blob/v1.2.0/spec/README.md),
  2026.

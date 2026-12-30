# Reproducibility and provenance

> **Assurance note**
>
> **In plain language:** Replay checks the arithmetic on saved evidence.
> A rerun collects new observations. Keep the two results separate.
>
> **Question:** What stayed the same, what changed and what can the
> comparison establish?
>
> **Decision use:** Plan a controlled rerun or investigate disagreement
> with a previous result.
>
> **Evidence:** The approved inputs, original and subsequent packs,
> per-case observations, receipts and relevant execution records.

## Replay, reruns and execution evidence<span id="reproducibility-vocabulary"></span>

| Question | What to check |
| --- | --- |
| Did I receive the intended evidence? | Verify the pack against independently approved identities and policy. |
| Can I reproduce the decision? | Recompute scores, intervals and checks under the original contract. |
| Did the outputs repeat? | Collect a new run and compare paired outputs or scores under controlled settings. |
| What actually executed? | Obtain independent execution attestation tied to the workload and result. |

A report can change its wording, chart labels or suggested cases while
the signed comparison stays identical. Compare the underlying results
before treating a difference in presentation as model drift.

## What to compare first<span id="bound-identity-vector"></span>

For each side of a native comparison, distinguish three groups of facts.

1. **Inputs** include the artifact identity and support files.
2. **Configuration** includes the provider, backend, runtime image,
   execution settings and declared device facts.
3. **Results** include the per-record scoring observations.

To check a rerun, match the inputs and configuration first. Then compare
the results, including cases where the overall score did not move.

## What the evidence binds<span id="bound-material"></span>

For native `invarlock/evidence-pack-v1`, inspect these bindings.

| Material | Where to check |
| --- | --- |
| Baseline and subject | Provider-specific identity and authenticated material digest for each side. |
| Dataset | Canonical schedule with dataset coordinates, ordered input parts, their digests and expected outputs. |
| Provider | Name, ABI, distribution, version, capabilities, backend identities and provider receipt. |
| Runtime | Per-side image digest, device claims, run settings and runtime manifest. |
| Decision | Paired scores, metric or scorer binding, policy digest, report format, interval, additional checks and verdict. |
| Actors | Evidence-signer fingerprint in the pack and verifier identity and fingerprint in the external receipt. |

For example, the built-in Hugging Face provider checks the local checkpoint
tree and tokenizer metadata, disables remote code and revalidates the loaded
model binding. Other providers implement the same ABI using their own
artifact and backend identities.

## Identity, declaration and attestation

A digest identifies the bytes being compared. A runtime manifest can name
the approved image even when an untrusted host ran something else. The
verifier can check that declaration against a pinned image digest. A claim
about actual execution needs independent measurements of the relevant
host, device, software and workload.

## Independent verification anchors

Keep these native inputs outside the submission, under the recipient's
control.

- Approved policy bytes and the expected evidence-signer fingerprint.
- Baseline and subject artifact-identity digests.
- The canonical schedule digest and both runtime image digests.
- The normalized-request digest when either side uses `llama_cpp` or
  `vllm_offline`, or whenever the recipient additionally pins the request.

The verifier matches those expectations against the signed bindings and
uses its own identity and key for a separate receipt. Preserve the exact
policy bytes. The native receipt records their digest. A locator or the
name of an image tag cannot replace a digest. See the
[acceptance checklist](acceptance-checklist.md#verify-native-evidence).

## Rerun controls<span id="rerun-control-matrix"></span>

| Control | Keep fixed or record |
| --- | --- |
| Artifact, schedule and policy | Preserve the approved identities and schedule order for a repeat of the same comparison. |
| Provider, backend and support files | Pin versions, model loading, decoding, scoring and seed settings. |
| Runtime and device | Record image digests and device model. Retain driver, firmware, compiler and kernel details separately where needed. |
| Concurrency and batching | Record request order, batch size and parallelism when they can affect output. |
| Signing roles | Record identity changes and authorized key rotations. They affect authentication independently of scoring. |
| Attempts | Retain the selection rule and all relevant attempts, including failures. |

Identify intentional changes before running. If the image or device differs,
state which comparison remains possible. Repeating a run with a new backend
can test portability while leaving same-backend repeatability unresolved.

## Numerical and output drift

1. **Verify the original result.** Use the original policy, report version,
   interval algorithm and authorized scorer. Record package, Python and
   platform versions. A disagreement in canonical replay requires investigation.
2. **Compare the new observation.** Check paired inputs, outputs and
   per-record scores. A one-character change can flip an exact match.
   Small likelihood changes can move an interval across a policy boundary.
3. **Explain the decision.** Compare the relevant endpoint, count, width
   and any accuracy checks. Keep both packs and receipts even when one
   result looks preferable. See [arithmetic and replay](decision-semantics.md#arithmetic-and-replay).

### Reproduce optional diagnostics

A signed [observation](../user-guide/diagnostics.md#attach-an-authenticated-observation)
binds the submitted payload to the comparison. To reproduce it, keep
the source inputs, preprocessing, method and environment separately.

| Observation | What can change the interpretation |
| --- | --- |
| [Variance and spectra](../user-guide/diagnostics.md#measure-scalar-variance) | Preserve array shape, original values, data type, masks, scaling and numerical library versions. Converting flags to integers or removing a mask can destroy information before validation. |
| [Covariance](../user-guide/diagnostics.md#bound-the-covariance-allocation) | Record constant-column handling and the selected method. Rounding near a reference edge can change a count. The distance to the edge is not an error bound. |
| [Rounding and overflow](../user-guide/diagnostics.md#measure-rounding-error-and-signed-overflow) | Retain the specified tie rule, integer width, operation order and intermediate values. A final sum alone can hide an earlier wrap. |
| [Expert routing](../user-guide/diagnostics.md#measure-capacity-drops) | Align requests, token positions, layers and expert identities. Count affected positions once across layers when measuring token coverage. A dropped assignment, an affected token and a wrong answer are different events. |

A changed diagnostic can reflect a corrected calculation on unchanged
inputs. Recompute on the original arrays before attributing the change to
a model. Preserve the earlier observation. These diagnostics have no
acceptance thresholds.

## Reruns for captured, hosted and judge evidence<span id="captured-hosted-and-judge-reruns"></span>

**Captured comparisons.** Preserve complete source exports, field mappings,
text projections, canonical run digests, policy and normalized request.
An unchanged score can hide a changed output or export order. See the
[identity table](../reference/evaluation-records.md#scoring-equivalence-and-input-identity).
Replaying a `recorded` score checks its accepted provenance and aggregation.
Replaying likelihood checks the supplied scoring facts and arithmetic.
Neither calls the upstream evaluator again.

**Hosted services.** A run with `artifact_digest: null` uses a
`service_identity` descriptor for declared configuration and observation
window. It cannot identify hidden weights. Collecting new responses from
the same endpoint creates a new observation. See
[hosted requalification](../user-guide/hosted-service-requalification.md).

**Corrections.** Fixing a source mapping can change the assessment without
new model calls. Retain the source export, original evidence, exact error
and separately verified replacement. The [correction example](../user-guide/hosted-service-requalification.md#correct-a-recorded-error)
explains how to link them. Recipients still need an authorized notice.

**Judges.** Retain frozen answers, plan, attempts, responses, parsing,
unit mapping, repetitions, budgets and source provenance. Replay uses those
records offline. A new collection can produce different ratings. Additional
repetitions within a unit do not increase the number of independent units.

### Why judge collection stopped<span id="collection-capacity-explanations"></span>

Inspect collection can identify the call, token, cost or retained-data
limit that stopped admission. A reservation describes allowed work.
It cannot establish observed usage, provider billing or measurement quality.
See the [judge measurement reference](../reference/judge-measurements.md).

## Examples of differences between runs<span id="worked-classification"></span>

| Observation | Defensible conclusion |
| --- | --- |
| Same inputs and declared image, different GPU models, same answer on every case | Outputs agreed across the two recorded devices on this schedule. |
| Same Dockerfile, different image digest | The declared runtime changed. Retain the original anchor for historical verification. |
| Same number of exact matches, different cases lost | The aggregate repeated. Individual answers changed. Inspect the paired outcomes. |
| A new report highlights a different example from the same saved comparison | The presentation changed. No new inference occurred. |

## External provenance and attestation

Retain build provenance, independent workload measurements or a
transparency-log entry beside the evidence. Bind each to the relevant
artifact or manifest digest. Review what the issuer measured and how its
identity and collection path were protected.

An [acceptance attestation](../reference/acceptance-attestations.md)
transports a native receipt in an in-toto/DSSE envelope. Its issue time
dates the envelope. It cannot establish when an undated measurement was
taken or which runtime executed it.

## Sampling and run selection

Fix the sample, baseline, policy, retry limits and stopping rule before
seeing results. A selected retest of failures can confirm a specific repair.
Use the full approved comparison for a new acceptance claim. Preserve
failed and superseded attempts under the applicable retention policy.

See [selection assumptions](pairing-and-replay.md#selection-assumptions)
and the [threat model](../security/threat-model.md).

## References

- [Improving Reproducibility in Machine Learning Research](https://www.jmlr.org/papers/v22/20-303.html),
  *Journal of Machine Learning Research* 22(164), 2021.
- in-toto project,
  [Attestation Framework Specification 1.2](https://github.com/in-toto/attestation/blob/v1.2.0/spec/README.md),
  2026.
- Supply-chain Levels for Software Artifacts,
  [SLSA Provenance 1.2](https://slsa.dev/spec/v1.2/provenance), 2026.
- National Institute of Standards and Technology,
  [Secure Hash Standard](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.180-4.pdf),
  2015.

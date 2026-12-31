# Trust model

> **Security guidance**
>
> **In plain language:** A signature identifies a key. You still need an
> independent reason to trust that key and the comparison it signed.
>
> **Objective:** Determine what each signer attests to and which inputs the
> recipient must supply independently.
>
> **Assets or boundary:** Evidence, receipts, acceptance envelopes, signer
> identities, policy and the sources of approved identities and inputs.
>
> **Use this page when:** Assigning roles, distributing trust anchors or
> deciding whether to rely on a signed result.

An evaluator produces evidence. A verifier checks it against independent
expectations and signs a technical decision. A recipient can apply current
policy to a portable attestation. Reports present results for review.

One organization can operate several roles. Keep the approval sources
independent of the submission and use separate evidence and verifier keys.
The equations below describe native pack v1. Other families have
[separate trust inputs](#captured-hosted-and-judge-trust-inputs).

## Trust statement

Call the submitted evidence $E$ and its canonical manifest $M$. Let
$K_E$ and $K_V$ be the evidence and verifier public keys. Approve the
fingerprints of these keys independently before relying on their signatures.

| Symbol | Expected native input |
| --- | --- |
| $\pi_V$ | Approved policy bytes |
| $A_B$, $A_S$ | Baseline and subject artifact-identity digests |
| $d_{\mathcal S}$ | Canonical schedule digest |
| $R_B$, $R_S$ | Baseline and subject runtime digests |
| $\operatorname{fp}(K_E)$ | Evidence signer fingerprint |
| $d_{\mathcal Q}$ | Normalized-request digest, required when either side uses `llama_cpp` or `vllm_offline` and optional otherwise |

The following tuple contains the required inputs before any request anchor.

$$
A_V^0=(\pi_V,A_B,A_S,d_{\mathcal S},R_B,R_S,\operatorname{fp}(K_E)).
$$

Use $A_V=A_V^0$ without a request anchor. With a request anchor, use
$A_V=(A_V^0,d_{\mathcal Q})$. If a scorer extension is selected, authorize
the exact implementation separately.

For a signed native handoff, let $Q$ be the receipt statement, $C(Q)$ its canonical
bytes and $\sigma_E$ and $\sigma_V$ the two signatures. Both checks must
succeed.

$$
\operatorname{Verify}_{K_E}(M,\sigma_E)=\texttt{true}
$$

$$
\operatorname{Verify}_{K_V}(C(Q),\sigma_V)=\texttt{true}
$$

The verifier also checks that the evidence matches the approved anchors.
For a technical pass, replay under those anchors must give

$$
V(E,A_V)=\texttt{pass}.
$$

A signed receipt can also record rejection. Check what the verifier signed.
For [portable acceptance](#what-an-acceptance-attestation-covers), the
recipient separately authorizes both the envelope signer and receipt
verifier and applies current policy to the exact subject.

## Roles and trust roots

| Role | Controls | Output |
| --- | --- | --- |
| Evidence signer | Request, model artifacts, execution or imported records, evidence key | Signed pack describing the comparison |
| Technical verifier | Independent inputs, scorer authorization, verifier identity and key | Signed receipt recording the scoped decision |
| Envelope signer | Receipt, subject and supporting metadata, transport key | in-toto statement in a DSSE envelope |
| Recipient | Current policy, both signer registries, subject bytes or digest, current time | Acceptance or rejection of the portable handoff |
| Renderer | Evidence and presentation destination | Report for human or automated review |

The verifier cannot establish independence by copying expected values from
the evidence. For example, a runtime digest read from the pack checks only
what the submitter claimed about the image.

## Trust-anchor matrix

| Input | Source | What a match establishes |
| --- | --- | --- |
| Evidence-signer fingerprint | Authorized signer registry | The expected key signed the manifest. |
| Policy | Approved policy repository or signed approval | The pack binds the approved policy bytes. |
| Both artifact-identity digests | Pinned artifact records | Each side names the expected structured artifact identity. |
| Subject content digest for an attestation | Recipient's artifact bytes or approved digest | The statement names the recipient's exact derived artifact. |
| Canonical schedule digest | Approved schedule record | The ordered cases and expected outputs agree with the approved schedule. |
| Both runtime digests | Pinned build or image records | Each side declares the expected image. |
| Normalized-request digest | Approved deployment request or release configuration | The canonical request agrees, including any bound GGUF or offline vLLM settings. |
| Verifier identity and fingerprint | Independent verifier registry | The expected verifier key signed the receipt. |
| Envelope signer identity and fingerprint | Recipient's envelope signer registry | The expected transport key signed the envelope. |
| Native trust-profile digest | Canonical digest of the approved `invarlock/trust-inputs-v1` profile | The receipt names the approved profile. Check its referenced inputs separately. |

These checks establish identity and consistency. They cannot establish
that an image ran, a key remained secure, or a schedule, threshold or
artifact was appropriate for the intended use.

An anchor source must be protected from the evidence submitter for the threat
it addresses. Merely storing the same value in two files does not create
independence.

## Captured, hosted and judge trust inputs

For a captured comparison, use `invarlock/trust-inputs-v2` or the
corresponding explicit inputs. Supply both complete-run digests, the
normalized-request digest, policy, approved signer fingerprint and
verifier identity and key. A v3 receipt has scope `captured_comparison`
and identifies recorded or recomputed scoring per metric.

- **Hosted capture.** The complete-run digest binds the declared
  `service_identity`, configuration and observation window. The
  `artifact_digest` is `null`. The digest cannot authenticate hidden weights,
  provider execution or subsequent behavior.
- **Recorded scores.** Policy must approve the provenance. Replay checks
  retained scores and aggregation. It cannot reproduce the original
  judgment or establish the bounded judge trial contract.
- **Bounded judge.** The recipient policy pins signer, subject, frozen runs,
  cases, plan, measurements, analysis policy and result. Native evidence
  also binds `native_capture_sha256`. Check `accepted` separately from
  `verified`. An advisory judge may pass and still leave `accepted: false`.
  Verification can return an unsigned local result or issue a separate
  [signed judge receipt](../reference/judge-measurements.md).
- **[Combined evidence set](../reference/evidence-sets.md).** The recipient
  pins the index, member profiles and shared comparison. Both a supported
  deterministic captured comparison and a required judge must verify and
  pass for the same complete runs, original case set and subject. The
  combined result is unsigned even when it retains both signed member
  receipts. Recheck it against the original evidence.

Judge suitability remains a separate question. Accuracy studies can help a
decision owner choose a judge and rubric.

## What a signature proves<span id="signed-bytes-are-not-truthful-measurements"></span>

For a signed native or captured pack, the Ed25519 signature covers the
canonical manifest. The manifest binds the checksummed inventory. Judge
evidence instead signs a domain-separated statement containing its own
bindings. Unsigned local examples cannot establish signer identity.

A compromised signer could fabricate mutually consistent provider records.
The verifier signs the result derived under the supplied anchors, including
a possible rejection. Neither signature guarantees truthful measurements.
Authorize each fingerprint for its intended role independently.

Let $H$ return the lowercase hexadecimal SHA-256 digest. InvarLock
applies it to the 32 raw Ed25519 public-key bytes and adds the prefix.

$$
\operatorname{fp}(K)=\texttt{sha256:}\,\|\,H(\operatorname{RawEd25519}(K)).
$$

The fingerprint identifies a key. It cannot establish ownership, proof
of possession or permission to sign.

## What a digest proves<span id="digest-identity-is-not-execution-attestation"></span>

Matching a SHA-256 digest identifies the supplied bytes or canonical
material. The verifier cross-checks independently expected
artifact identities and schedule with the policy, observations, reports,
runtime manifests, and runtime image digests bound into the evidence.

The runtime manifest records what the evidence signer claims. A digest
mismatch exposes a different declared image. A match cannot detect a
false claim that the expected image ran. For stronger evidence, arrange an
independent rerun or obtain an external execution attestation.

## Trust domains

### Submitted evidence

Treat submitted files as untrusted input. For native packs the verifier
checks safe paths, file sizes, exact inventory, checksums, signatures,
canonical JSON and versioned schemas. It checks that identities, provider
records and scheduled cases agree, then replays the scores, statistics,
paired interval and policy result. If the policy specifies count, interval
width or minimum exact-match side accuracy, the verifier checks those too.

A submitted scorer binding identifies the requested code and configuration.
Only the verifier can authorize it for replay.

### Independent anchors

Keep the [native inputs](#trust-anchor-matrix) and verifier private key
outside the submitted pack. The operator controls their approval, rotation
and revocation. InvarLock does not distribute policy or operate a public-key
infrastructure.

For portable acceptance, each identity and fingerprint pair must appear
only once in its registry. Duplicate pairs invalidate the policy even if
one entry is revoked. Each authenticated signer must match one active
record in the relevant registry.

For an extension scorer, the policy pins the ID, version, descriptor digest
and configuration digest. Supply an authorized `ScorerExtensionRegistry`
or explicitly allow the matching installed scorer. Replay requires the
same canonical result twice. The code executes inside the verifier's trust
boundary. Review it as carefully as the verifier itself. Deterministic
extensions must not use network calls, external models, externally assigned
ratings or LLM judges. InvarLock does not sandbox the extension.

The built-in `judge` scorer follows its own collection and recipient
policy. New collection requires the selected collector and its access
credentials where applicable. Verification replays retained measurements
offline.

### Authorization lifecycle

For each signer, record the fingerprint, role, owner, approving authority
and permitted scope. Track issuance, activation, expiry, revocation and
successor keys. Define who responds to compromise and who rechecks affected
decisions.

Retain historical approvals and independent timing records. Native
receipts lack an authenticated issuance time. A recipient must establish
when authorization applied using independent records if timing matters.

### Runtime and provider

For native model execution, runtime receipts bind an integration implementation,
artifact identity, scoring observation, execution settings, device facts
and outer image digest. In the host-orchestrated path, the host
prepares the canonical schedule, then launches a separately digest-pinned
Docker or Podman worker for each side. Each worker runs with network disabled,
a read-only container root, reduced privileges, read-only job, artifact, and
support mounts, and one isolated writable output directory. The host validates
both closed worker outputs and signs the finalized bundle. The host keeps
the evidence key outside both workers.

Common image, device, and entrypoint options serve as defaults that per-side
options may override. CPU workers may run together. Workers using the same or
generic CUDA selection run sequentially, while two distinct explicit CUDA
indexes may run in parallel. Strict execution also requires offline local
material, remote code disabled, and authenticated checkpoint/tokenizer inputs.
The operator still has to trust the container engine, host, kernel,
accelerator and host-side signing process.

The [inline local-judge path](../reference/judge-measurements.md#native-local-judge-collection)
runs all three roles in one already running strict container. Its mounted signing key
is available to that trusted runtime process. Use frozen-answer collection and
separate import/signing when the deployment requires host-separated signing.

### Schedule and policy selection

Exact pairing checks that both sets of retained observations match the same
submitted schedule. The schedule may still be unrepresentative. A reviewer
cannot infer that the baseline, subject, seed, policy or run was selected
before seeing the results. Approve those choices independently in advance.

## What the receipt covers<span id="receipt-boundary"></span>

Keep the signed receipt outside the pack so multiple verifiers can check
the same evidence independently. The native receipt binds the manifest,
policy, artifact identities, schedule, runtime digests and expected
evidence-signer fingerprint. It names the verifier and key, records the
trust-profile digest when used, and preserves the status, integrity result,
policy verdict and overall decision.

| Native receipt | Request binding |
| --- | --- |
| v1 | Issued without a normalized-request anchor. |
| v2 | Includes the normalized-request digest. The reader must supply it independently. Required when either side uses `llama_cpp` or `vllm_offline`. |

Archive the pack and receipt together without changing the signed inventory.

### Verify a received receipt<span id="receipt-verifier-rule"></span>

Use the [receipt reader](../user-guide/evidence-and-verification.md#validate-a-receipt)
with the original pack, independent policy and anchors, expected verifier
identity and fingerprint, and any recorded trust-profile digest. Check
that the receipt authenticates and that its signed verdict passes.
Authenticating a stored receipt does not rerun full pack verification.

## What an acceptance attestation covers<span id="portable-acceptance-boundary"></span>

[Acceptance predicate v2](../reference/acceptance-attestations.md)
transports a native v1 or v2 receipt in an in-toto statement inside a
DSSE envelope. Captured and judge receipts have their own handoff rules.

1. Authenticate the envelope signer and embedded receipt verifier against
   separate registries. Apply the countersigning rule even if the same
   organization operates both roles.
2. Check that the preserved receipt bytes in `receipt.raw_base64` match
   their digest and parsed content. Require agreement on verdict, artifact
   bindings, schedule, policy, contract and signer.
3. Bind the subject to independently approved content or its digest.
   Check any required receipt trust-profile digest.
4. Apply current contract, verdict and freshness requirements.
   `attestation_issued_at` dates the envelope. Neither native receipt
   format authenticates its issuance time, so `receipt_issued_at` is
   `null`. A policy requiring bounded evidence age rejects both formats.

A new envelope cannot renew an old result. Use `invarlock verify` with
the original evidence for full replay. The
[OPA/Rego and CUE example](../reference/policy-engine-interop.md)
authenticates both signatures before applying a subset of the recipient
checks.

## Non-goals

External controls remain necessary for the following goals.

- Execution attestation, host hardening, container and GPU isolation.
- Identity proofing, key issuance, transparency logs, revocation and
  secret custody.
- Representative sampling, population inference and baseline suitability.
- Model safety, prompt-attack defenses and deployment authorization.
- Independent assessment of custom policy-engine integrations.

See the [assurance case](../assurance/assurance-case.md),
[reproducibility limits](../assurance/reproducibility.md), and
[Threat model](threat-model.md). The portable recipient contract is specified
in [Acceptance attestations](../reference/acceptance-attestations.md).

## References

- [RFC 8032: Edwards-Curve Digital Signature Algorithm](https://www.rfc-editor.org/info/rfc8032/),
  2017.
- National Institute of Standards and Technology,
  [Digital Signature Standard](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.186-5.pdf),
  2023.
- National Institute of Standards and Technology,
  [SP 800-57 Part 1 Revision 5: Recommendation for Key Management](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-57pt1r5.pdf),
  2020.
- in-toto project,
  [Attestation Framework Specification 1.2](https://github.com/in-toto/attestation/blob/v1.2.0/spec/README.md),
  2026. Its statement/predicate/envelope separation is useful context for
  distinguishing authenticated metadata from the truth of its predicate.

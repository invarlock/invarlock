# Acceptance attestations

> **Reference**
>
> **Surface:** The in-toto statement and DSSE envelope for one acceptance
> attestation.
>
> **Stability:** The v2 predicate and recipient policy have closed schemas.
>
> **Use this page when:** Producing, sharing or independently checking an
> attestation.

An acceptance attestation carries one InvarLock technical decision about
one exact derived artifact. It uses an in-toto Statement v1 inside a DSSE
envelope. The predicate type is
`https://invarlock.dev/attestations/acceptance/v2`.

The recipient decides whether to approve an exception, require a quorum
or deploy the artifact. The attestation alone grants none of those approvals.

The predicate format is `invarlock/acceptance-predicate-v2`. The envelope
payload type is `application/vnd.in-toto+json`.

## Handoff model

> authenticated evaluation → portable signed evidence → independent technical
> verification → recipient-controlled acceptance

| Role | Responsibility |
| --- | --- |
| Evaluator | Compare the baseline and subject on the same schedule. Export signed evidence. |
| Technical verifier | Replay the evidence with independent inputs. Sign the resulting receipt. |
| Envelope signer | Embed the receipt in the in-toto statement and sign the DSSE envelope. |
| Recipient | Authenticate both signers, check the exact subject and apply current recipient policy. |

For selected checks in OPA/Rego and CUE, see
[Policy engine interoperability](policy-engine-interop.md). The example uses
a standalone verifier to authenticate the input before policy evaluation.

## Statement and predicate

The in-toto `subject` contains a single artifact name and its SHA-256
content digest as 64 lowercase hexadecimal characters. The predicate
repeats that name and digest and adds the following fields.

- Subject and baseline identities, identity digests, content digests and
  digest kinds. An artifact identity digest describes a structured identity.
  Use the **content digest** for the in-toto subject.
- Release contract, evidence pack, comparison report and receipt versions.
- Schedule format, digest, evaluation source and either a built-in metric
  identity or a full scorer-extension identity.
- Evaluated policy identity and digest, technical verdict and timestamps.
- Receipt and envelope signer identities, fingerprints and relationship.
- The signed receipt as parsed JSON and its original bytes encoded in base64.

The closed schema in `contracts/acceptance_predicate.schema.json` ships
unchanged in the core wheel.

## Embedded receipt and contract versions<span id="authoritative-receipt-and-contract-set-labeling"></span>

Version 2 uses `receipt.representation: embedded`. The signed receipt
records the original technical decision. Full replay requires the pack.
`receipt.raw_base64` preserves the exact supplied receipt-file bytes, and
`receipt.digest` is SHA-256 over those decoded bytes. `receipt.content` is the
parsed policy projection and must decode to the same JSON value. The
surrounding predicate duplicates receipt-carried anchors, verdict and signer
fields, which must agree with the authenticated receipt. Other selected fields
are authenticated by the envelope signer and retain that distinct authority.

An acceptance attestation requires native evidence pack v1, comparison
report v3 and a signed native receipt v1 or v2. The release label `0.15.0`
identifies that contract independently of the installed package version.
A recipient allowlist can restrict acceptance further. Wrapping preserves
the supplied receipt bytes and format.

Neither supported receipt authenticates its issuance time.
`timestamps.receipt_issued_at` must be `null`. The envelope signer supplies
`evaluation_completed_at` as context and `attestation_issued_at` as the
issuance time of the new envelope.

The verifier authenticates the inner receipt independently and checks its
technical verdict, artifact anchors, schedule digest, policy digest, contract
version, and signer against the outer predicate. Any contradiction rejects the
attestation, even if the modified envelope has a valid outer signature.

The evaluation-source identity must match its canonical digest. That
check establishes consistency within the envelope. The receipt binds a
schedule digest and omits the schedule bytes. A different source description
could be internally consistent with its own digest. To check source labels
or metric descriptions independently, replay the full evidence and compare
those fields against the retained inputs.

## Signer relationship

The receipt signer is the technical verifier. The envelope signer is the party
transporting that verified result.

- `same_signer` means both the identity and Ed25519 public-key fingerprint are
  identical.
- `countersigned` means either differs.

The relationship is descriptive and checked against the two signer objects.
Recipient policy independently decides whether countersigned receipts are
allowed. Trust in the DSSE signer does not replace authentication of the
embedded receipt signer. Recipient policy therefore has a separate
`trusted_receipt_verifiers` registry. An optional
`expected_receipt_trust_profile_digest` pins the verifier-owned trust profile
recorded by the receipt. Unknown or revoked receipt verifiers fail closed even
when the outer envelope signer is trusted.

## Canonical bytes and signatures

The DSSE payload and each receipt statement's signed bytes use UTF-8,
lexicographically sorted object keys, no insignificant whitespace, no
non-finite numbers, unescaped Unicode, and one trailing line feed. The supplied
receipt file may have different valid JSON formatting. The envelope retains
its exact bytes. InvarLock digests use lowercase hexadecimal with a `sha256:`
prefix. The in-toto `subject[].digest.sha256` field omits the prefix.

The DSSE payload is the canonical in-toto Statement bytes. Ed25519 signs the
following DSSE pre-authentication encoding.

```text
DSSEv1 <type-byte-length> <payloadType> <payload-byte-length> <payload>
```

Lengths count bytes. The envelope contains one signature whose
`keyid` is the SHA-256 fingerprint of the raw Ed25519 public key. Verification
rejects a non-canonical payload even when it decodes to the same JSON value.

## Recipient policy and exact subject binding

The closed recipient-policy schema is
`contracts/recipient_acceptance_policy.schema.json`. It independently controls
trusted envelope signers, trusted receipt verifiers, optional receipt
trust-profile pinning, signer status, allowed InvarLock contract versions,
required technical verdict, and whether countersigning is allowed.
Each trust registry requires unique identity/fingerprint pairs. Duplicate pairs
invalidate the policy regardless of record order or status, and verification
requires exactly one matching trust record for each authenticated signer.

The verifier compares `attestation_issued_at` with the recipient's clock,
allowing `clock_skew_seconds` for future dates and the
`max_envelope_age_seconds` limit. Setting `max_evidence_age_seconds` to
any non-null value rejects both supported receipt formats because neither
authenticates a receipt time. A fresh envelope cannot establish evidence age.

Provide exactly one subject input. Supply `subject_artifact_path` to hash the
artifact using the declared digest kind, or pass an independently obtained
`sha256:` content digest as `expected_subject_digest`. In the example, replace the fingerprint and file
paths with recipient-controlled values.

```python
from datetime import UTC, datetime
from pathlib import Path

from invarlock.engine import verify_acceptance_attestation

decision = verify_acceptance_attestation(
    Path("acceptance.dsse.json"),
    trusted_public_keys={
        "sha256:<envelope-signer-fingerprint>": Path("envelope-signer.public.pem")
    },
    recipient_policy=Path("recipient-policy.json"),
    subject_artifact_path=Path("artifact"),
    now=datetime.now(tz=UTC),
)
if not decision.accepted:
    raise SystemExit("; ".join(decision.errors))
```

The reference policy is
`examples/acceptance-handoff/recipient-policy.example.json`. Replace its
placeholder fingerprint and policy values with recipient-controlled inputs.
The complete offline journey and committed package are documented in
`examples/acceptance-handoff/README.md`.

Use `decision.accepted` for recipient acceptance. The fields
`envelope_authenticated`, `receipt_authenticated`, `subject_bound` and
`errors` help diagnose a refusal. When the receipt authenticates,
`historical_technical_verdict` reports the policy verdict in that receipt.
If the envelope claims a different verdict, the recipient rejects the
envelope and retains the receipt’s verdict for diagnosis. An unauthenticated
receipt gives no historical verdict.

To replay the original native pack, supply the evidence directory and an
independently approved trust profile. Choose a fresh receipt path outside it.

```bash
invarlock verify evidence/ --trust-profile recipient/native.json \
  --receipt verification.receipt.json --json
```

The equivalent Python entry point is `invarlock.engine.verify_evidence`.

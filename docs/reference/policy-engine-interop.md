# Policy engine interoperability

> **Reference**
>
> **Surface:** Standalone DSSE verification followed by policy checks in
> OPA/Rego or CUE.
>
> **Stability:** The maintained example uses the v2 predicate and
> `invarlock/acceptance-policy-input-v1`.
>
> **Use this page when:** Connecting an external policy engine to an
> authenticated acceptance envelope.

The example pairs standalone signature verification with selected policy
checks in Open Policy Agent (OPA) and CUE. It runs without an InvarLock
service or policy-engine plugin. For a complete recipient decision, use
the [acceptance-attestation verifier](acceptance-attestations.md).

## Data flow

| Step | Inputs | Result |
| --- | --- | --- |
| Verify signatures | DSSE envelope and an independently trusted envelope key | The standalone verifier checks the envelope and embedded receipt. |
| Prepare policy input | Verified statement, recipient policy, approved subject name and digest, recipient clock | The converter writes `invarlock/acceptance-policy-input-v1`. |
| Apply policy | The same protected input for each engine | OPA returns a decision and reasons. CUE checks constraints. |

The standalone verifier checks the DSSE structure and payload type, key ID,
public-key fingerprint and Ed25519 signature. It also checks the embedded
receipt digest, signature and verifier identity. The verdict and signer
fields must agree with their signed sources.

The example requires canonical JSON for both the Statement and the supplied
receipt file. The full verifier can also accept other valid formatting of
the original receipt file when its exact bytes and parsed content agree.

OPA and CUE then enforce the expected predicate type and subject, allowed
InvarLock release contract, an active matching envelope signer and receipt
verifier, envelope freshness, and required technical verdict. Only native
receipts v1 and v2 are supported.

## Convert and evaluate an envelope

Run from the repository root with Python's `cryptography` package and the pinned
OPA/CUE executables installed. Obtain recipient policy, expected subject identity
and evaluation time independently of the submitted envelope. The subject digest
below is lowercase SHA-256 hexadecimal without the `sha256:` prefix.

```bash
set -e
python examples/policy-engine-interop/verify_envelope.py \
  --envelope acceptance.dsse.json \
  --envelope-key envelope-signer.public.pem \
  --recipient-policy recipient-policy.json \
  --expected-subject-name "${EXPECTED_SUBJECT_NAME:?Set the approved subject name}" \
  --expected-subject-sha256 "${EXPECTED_SUBJECT_SHA256:?Set the approved subject digest}" \
  --now "${EVALUATION_TIME:?Set the recipient evaluation time with a timezone}" \
  > policy-input.json

opa eval --format raw \
  --data examples/policy-engine-interop/policy/acceptance.rego \
  --input policy-input.json data.invarlock.acceptance.decision

cue vet examples/policy-engine-interop/policy/acceptance.cue policy-input.json
```

Continue to policy evaluation only if conversion succeeds, and protect the
generated input from modification before consumption. OPA returns an `allow`
boolean and reason codes. Check that `allow` is `true` even when
`opa eval` exits successfully. CUE exits successfully when the input
satisfies the example's constraints. Neither result establishes checks
outside this example's scope.

## Conformance fixtures

The committed corpus covers positive, policy-rejected, tampered-subject,
untrusted-signer, stale-envelope, and unsupported-contract inputs. The fixture
named `stale-evidence` changes only the envelope age. OPA returns an
explicit decision with reason codes. CUE accepts the same positive input
and rejects all five negative inputs.

```bash
make acceptance-policy-interop
```

The exact tested tool versions live in
`examples/policy-engine-interop/tool-versions.json`. See the [example
README](https://github.com/invarlock/invarlock/tree/main/examples/policy-engine-interop)
for pinned installation commands.

## What the example verifies<span id="assurance-boundary"></span>

Rego and CUE evaluate an authenticated projection. They do not themselves
perform raw Ed25519 verification. Keep the converter and its output under
the recipient's control.

The example does not enforce every field of the full recipient policy. It omits
receipt-authenticated evidence age, clock-skew allowance, the receipt trust-profile
pin, countersigning restrictions, and duplicate-free, exactly-one signer lookup.
The converter checks that the declared receipt matches the signed receipt
format, verdict and signer. Both engines require native pack v1, comparison
report v3 and contract label `0.15.0`. Adding a retired version to the
recipient allowlist cannot enable it. The full verifier also checks artifact,
schedule and policy bindings.
Passing the example therefore does not establish full recipient acceptance.

Use the [acceptance-attestation verifier](acceptance-attestations.md) for the
complete portable recipient contract. That verifier is itself distinct from
replaying the complete evidence pack with `invarlock verify`.

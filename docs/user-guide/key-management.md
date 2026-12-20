# Manage signing keys<span id="key-management"></span>

> **User guide**
>
> **Outcome:** Set up separate signing keys for evidence and receipts,
> distribute their fingerprints and plan for rotation or revocation.
>
> **Audience:** Key custodians, evaluators and verifiers.
>
> **Prerequisites:** Assigned signing roles, protected key storage, an
> independent authenticated channel for fingerprints and a rotation and
> incident response policy.

InvarLock uses Ed25519 signatures for two distinct statements:

- the evidence signer signs the canonical manifest for pack-v1/v2 evidence or
  the domain-separated envelope statement for judge evidence;
- the independent verifier signs a receipt containing its decision and anchors.

Use different keys for these roles. A verifier that accepts an evidence-signing key and
then signs the result should not possess the evidence-signing private key.

## Key roles and compromise impact

| Key | Signs | If compromised |
| --- | --- | --- |
| Evidence signer | Canonical `manifest.json` bytes for pack-v1/v2, or the domain-separated judge envelope statement | An attacker can create new signature-authenticated evidence; independent verifier anchors and replay still apply. |
| Verifier | Receipt statement containing evidence bindings, anchors, and verdict | An attacker can issue receipts under that verifier identity; receipt verifiers must revoke the fingerprint. |

The verification commands and receipt example below use native pack-v1 evidence.
For the other families, use the [captured handoff](captured-results.md#signed-handoff)
or [judge evidence and recipient contract](../reference/judge-measurements.md).
Judge signing bytes include the evidence format identifier, a NUL separator,
and the canonical envelope statement without its signature field.

Neither key encrypts evidence. Public keys are embedded so signatures can be
checked, while authorization comes from fingerprints distributed separately.
The Ed25519 algorithm is specified in
[RFC 8032](https://www.rfc-editor.org/info/rfc8032/).

## Generate example keys

From the repository's `examples/` directory:

```bash
python generate_keys.py --output-dir .keys
```

The script:

- creates a new directory and refuses to overwrite one;
- generates two Ed25519 private keys;
- serializes each as unencrypted PKCS8 PEM;
- creates the private files with mode `0600`; and
- writes independently distributable evidence-signer and verifier fingerprint files.

For the tutorial, inspect permissions and fingerprints:

```bash
ls -l .keys/evidence-signer.pem .keys/verifier.pem
cat .keys/evidence-signer.fingerprint
cat .keys/verifier.fingerprint
```

Unencrypted local keys are suitable only for the disposable offline example.
The current CLI accepts an unencrypted PKCS8 Ed25519 PEM path. For durable use,
protect that file with operating-system access controls, short-lived isolated
workers, encrypted storage at rest, and strict role separation. A managed
signing service requires an integration that preserves InvarLock's exact
canonical signing bytes; the public CLI does not directly call a KMS or HSM.

For a non-tutorial local key, OpenSSL can create the required algorithm and
container:

```bash
umask 077
openssl genpkey -algorithm ED25519 -out evidence-signer.pem
openssl genpkey -algorithm ED25519 -out verifier.pem
chmod 600 evidence-signer.pem verifier.pem
```

Do not reuse these illustrative filenames across environments without an
inventory that records ownership, authorization, activation, and revocation.
The `cryptography` project documents the PKCS8 and Ed25519 serialization forms
in its [key serialization reference](https://cryptography.io/en/stable/hazmat/primitives/asymmetric/serialization/).

## Check the key fingerprint<span id="fingerprint-definition"></span>

An InvarLock signing fingerprint is:

```text
sha256:<lowercase SHA-256 of the 32 raw Ed25519 public-key bytes>
```

It is not the SHA-256 of the PEM text or SubjectPublicKeyInfo DER. The example
script computes the InvarLock form directly. Evidence-signer fingerprints must reach
verifiers through an authenticated channel separate from the submitted evidence.
Verifier fingerprints must likewise reach receipt verifiers independently.

Compute a fingerprint from a private PEM without printing private
material:

```python
import hashlib
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

private_key = serialization.load_pem_private_key(
    Path("evidence-signer.pem").read_bytes(),
    password=None,
)
if not isinstance(private_key, ed25519.Ed25519PrivateKey):
    raise TypeError("Expected an Ed25519 signing key")
raw_public_key = private_key.public_key().public_bytes(
    encoding=serialization.Encoding.Raw,
    format=serialization.PublicFormat.Raw,
)
print("sha256:" + hashlib.sha256(raw_public_key).hexdigest())
```

Run this calculation in the key's protected environment. Publish only the
fingerprint or public key, never the private PEM.

## Sign the evidence<span id="evidence-signer-use"></span>

Pass the evidence-signing key explicitly:

```bash
invarlock evaluate request.yaml --signing-key .keys/evidence-signer.pem
```

or set it for the process:

```bash
export INVARLOCK_SIGNING_KEY=.keys/evidence-signer.pem
invarlock evaluate request.yaml
```

The resulting bundle embeds the evidence-signing public key and fingerprint so its
signature can be checked. Those embedded values are evidence, not authorization;
the verifier still pins the expected fingerprint independently.

## Sign a verification receipt<span id="verifier-use"></span>

```bash
invarlock verify artifacts/evidence/ \
  --policy policy/acceptance.json \
  --expected-baseline-artifact "$BASELINE_ARTIFACT" \
  --expected-subject-artifact "$SUBJECT_ARTIFACT" \
  --expected-schedule "$SCHEDULE" \
  --expected-baseline-runtime "$BASELINE_RUNTIME" \
  --expected-subject-runtime "$SUBJECT_RUNTIME" \
  --expected-signer "$EVIDENCE_SIGNER_FINGERPRINT" \
  --receipt verification.receipt.json \
  --verifier-signing-key .keys/verifier.pem \
  --verifier-identity release-verifier
```

When either side uses `llama_cpp`, also pass the independently approved
`--expected-request-digest`; it is optional for other native providers.

Choose a stable verifier identity meaningful to receipt verifiers. The signed
receipt includes that identity, the verifier public key and fingerprint, all
external anchors, and the decision. A receipt verifier still pins the expected verifier
fingerprint through its own trust configuration.

## Distribute fingerprints independently<span id="distribute-trust-without-circularity"></span>

Use separate channels for artifacts and authorization:

```text
evidence-signing channel                       verifier trust channel
----------------                       ----------------------
evidence/                              expected evidence-signer fingerprint
                                      baseline and subject artifact digests
                                      canonical schedule digest
                                      policy bytes
                                      runtime digests

verifier output channel                receipt verifier trust channel
-----------------------                ------------------------------
verification.receipt.json             expected verifier identity
                                      expected verifier fingerprint
```

Copying the evidence-signer fingerprint from `manifest.signature.json` into the verify
command proves only that the bundle is self-consistent. Copying the verifier
fingerprint from the receipt into the receipt reader has the same circularity.

This example checks a native v1 receipt issued without a trust profile.
For v2 or a trust profile, include the additional digests described below.

```python
from pathlib import Path

from invarlock.engine import verify_signed_verification_receipt

result = verify_signed_verification_receipt(
    Path("verification.receipt.json"),
    Path("evidence"),
    policy_path=Path("trusted/acceptance.json"),
    expected_artifact_digests={
        "baseline": "sha256:" + "5" * 64,
        "subject": "sha256:" + "6" * 64,
    },
    expected_schedule_digest="sha256:" + "7" * 64,
    expected_runtime_digests={
        "baseline": "sha256:" + "1" * 64,
        "subject": "sha256:" + "2" * 64,
    },
    expected_pack_signer_fingerprint="sha256:" + "3" * 64,
    expected_verifier_identity="release-verifier",
    expected_verifier_fingerprint="sha256:" + "4" * 64,
)
if not result.ok or result.statement is None:
    raise RuntimeError(result.errors)
if not result.statement["verdict"]["ok"]:
    raise RuntimeError("authenticated receipt records a rejection")
```

Every expected value in that example must come from caller-owned trust
configuration. Do not fill it from `result.statement`. Receipt authentication
and a passing signed verdict are separate checks. For a v2 native receipt,
also supply the independent `expected_request_digest`; GGUF requires that
anchor. See [receipt validation](evidence-and-verification.md#validate-a-receipt)
for trust-profile binding and the complete handoff rules. A receipt issued
using a trust profile requires its independently obtained
`expected_trust_profile_digest`; omission expects a receipt with no recorded
profile digest.

## Validate the key setup

Before relying on a production transaction, confirm that:

- evidence signer and verifier fingerprints are different and map to the intended
  roles in the authoritative registry;
- the fingerprint recomputed in each protected environment matches the value
  distributed to its authorized users;
- neither private key appears in a request, evidence directory, receipt,
  runtime image, log, or source tree;
- verification rejects a deliberately incorrect evidence-signer fingerprint; and
- receipt validation rejects a deliberately incorrect verifier fingerprint or
  identity.

Perform negative checks with disposable test artifacts and keys. If a role or
fingerprint is wrong, stop signing, correct the authorization source, and
create a new transaction; never edit an existing bundle or receipt.

## Rotate keys and retain historical records<span id="rotation-and-retention"></span>

- Add a new public fingerprint to the trusted registry before using its key.
- Record an activation boundary such as time or release identifier.
- Do not remove an old public key while retained evidence or receipts still
  require it for historical validation.
- Stop authorizing a compromised key immediately; do not rewrite old bundles.
- Re-evaluate and re-sign only when a new evidence statement is genuinely
  required.
- Never copy a private verifier key into evaluation environments or
  evidence directories.

A practical rotation sequence is:

1. generate the new key in its final protected environment;
2. calculate and review its InvarLock fingerprint;
3. add the fingerprint to the authorization registry with a future activation
   boundary;
4. update evaluation or verification environments at that boundary;
5. retain old public keys and authorization history for existing artifacts;
6. remove access to the old private key; and
7. test a new evidence and receipt transaction before relying on the rotation.

## Respond to a compromised key<span id="incident-response"></span>

If a private key may be compromised:

- stop new signing with that key;
- mark its fingerprint unauthorized from a recorded boundary;
- preserve the public key and old authorization history for forensic review;
- identify bundles or receipts signed after the suspected compromise time;
- independently re-evaluate high-impact decisions instead of merely resigning
  old bytes; and
- generate a separate replacement key for the affected role only.

A signature remains mathematically valid after revocation. Authorization policy
must decide whether the signer was trusted at the relevant time.

See [Security practices](../security/best-practices.md) for runtime and storage
controls and [Verify evidence and receipts](evidence-and-verification.md) for
receipt retention.

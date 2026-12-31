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

Keep the evidence signer's Ed25519 private key with the evaluator and
the receipt signer's private key with the independent verifier. Each
party needs the other role's public information only when checking its
signatures.

## Key roles and compromise impact

| Role | Signs | If the key is compromised |
| --- | --- | --- |
| Evidence signer | Canonical manifest for native v1 or captured v2 packs, or the domain-separated judge statement | New evidence could appear authentic. Independent anchors and replay still apply. |
| Verifier | Receipt binding the evidence, verification inputs and decision | New receipts could appear authentic. Withdraw authorization for the affected fingerprint. |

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

Use a fresh disposable copy of the repository's `examples/` directory.
Start there with Bash and an installed InvarLock package. The example
imports existing observations and simulates both roles locally.

```bash
python generate_keys.py --output-dir .keys
```

The script creates a new `.keys` directory with mode `0700` and refuses
to overwrite one. It writes the two private keys as unencrypted PKCS8
PEM files with mode `0600`, plus a public fingerprint file for each.
To generate only one role, pass `--role evidence-signer` or `--role verifier`
and choose a new output directory for each invocation.

Inspect the example permissions and public fingerprints.

```bash
ls -l .keys/evidence-signer.pem .keys/verifier.pem
cat .keys/evidence-signer.fingerprint
cat .keys/verifier.fingerprint
```

The CLI accepts unencrypted PKCS8 Ed25519 PEM files. For durable use,
isolate the two roles on separate workers. Limit read access and protect
stored keys with encryption. The CLI has no direct KMS or HSM interface.
A managed signer integration would have to preserve the exact signing bytes.

As an alternative, use OpenSSL with Ed25519 support. On macOS, check
`openssl version` first. If the system LibreSSL reports `Algorithm ED25519
not found`, use OpenSSL 3 or the example script above.
Run each key command in its own protected environment with a fresh filename.
The tutorial below continues to use the files in `.keys/`.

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

InvarLock hashes the 32 raw public-key bytes and formats the result as follows.

```text
sha256:<lowercase SHA-256 of the 32 raw Ed25519 public-key bytes>
```

Hashing the PEM text or SubjectPublicKeyInfo DER produces a different
value. The example script uses the raw bytes directly. To check an OpenSSL
key, run this Python example alongside `evidence-signer.pem`.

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

Back in the disposable example, run **one** of the following two commands.
The first specifies the key file explicitly.

```bash
invarlock evaluate request.yaml --signing-key .keys/evidence-signer.pem
```

The second sets the key path in the shell environment.

```bash
export INVARLOCK_SIGNING_KEY=.keys/evidence-signer.pem
invarlock evaluate request.yaml
```

Both variants create `artifacts/evidence`. Its embedded public key and
fingerprint allow a signature check. The verifier still needs an
independently approved fingerprint.

## Sign a verification receipt<span id="verifier-use"></span>

Supply the anchors independently of the submitted pack. For this example
only, use the included fixture digests and the public fingerprint generated
above. The two repeated-digit runtime digests identify the test fixtures.

```bash
EVIDENCE_SIGNER_FINGERPRINT="$(tr -d '\n' < .keys/evidence-signer.fingerprint)"
BASELINE_ARTIFACT="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["baseline_artifact"])')"
SUBJECT_ARTIFACT="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["subject_artifact"])')"
SCHEDULE="$(python -c 'import json; print(json.load(open("trusted-inputs/input-digests.json"))["canonical_schedule"])')"
BASELINE_RUNTIME="sha256:$(printf '1%.0s' {1..64})"
SUBJECT_RUNTIME="sha256:$(printf '2%.0s' {1..64})"
```

In the same shell, write a new receipt outside the evidence directory.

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

When either side uses `llama_cpp` or `vllm_offline`, also pass the
independently approved digest with `--expected-request-digest`. This pin is
optional for other native providers.
Supplying that digest selects a native v2 receipt. You can also provide
the policy and anchors together in a native `--trust-profile` instead of
the individual flags.

Choose a stable verifier identity meaningful to receipt verifiers. The signed
receipt includes that identity, the verifier public key and fingerprint, all
external anchors, and the decision. A receipt verifier still pins the expected verifier
fingerprint through its own trust configuration.

## Distribute fingerprints independently<span id="distribute-trust-without-circularity"></span>

| Consumer | Submitted material | Obtain independently |
| --- | --- | --- |
| Evidence verifier | Evidence pack | Approved signer fingerprint, artifact identities, schedule, runtimes, policy and request digest when required |
| Receipt reader | Pack and signed receipt | The same anchors plus the approved verifier identity, verifier fingerprint and any trust-profile digest |

A fingerprint copied from the pack or receipt proves only that the supplied
key matches the claimed fingerprint. Use a separate authenticated channel
for approval.

Use this template for a native v1 receipt issued without a trust profile.
Replace the paths and repeated-digit digests with independently approved
values. To adapt it to the disposable example, use the following mapping.

| Template value | Disposable example |
| --- | --- |
| `evidence` and `trusted/acceptance.json` | `artifacts/evidence` and `policy/acceptance.json` |
| Digests with repeated `1` and `2` | The fixture's baseline and subject runtimes, already shown |
| Repeated `3` and `4` | Public fingerprints from `.keys/evidence-signer.fingerprint` and `.keys/verifier.fingerprint` |
| Repeated `5`, `6` and `7` | `baseline_artifact`, `subject_artifact` and `canonical_schedule` in `trusted-inputs/input-digests.json` |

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

A valid receipt can record a failed verification. Check both `result.ok`
and the signed verdict. For v2, supply the independent
`expected_request_digest`. For a receipt issued with a trust profile, also
supply its independently obtained `expected_trust_profile_digest`. Omitting
that argument expects no recorded profile digest. See
[receipt validation](evidence-and-verification.md#validate-a-receipt).

## Validate the key setup

1. Check that the fingerprints differ and each matches the role in your
   registry. Recompute the fingerprints in the protected environments and
   compare them with the distributed values.
2. Check that private keys are absent from requests, evidence, receipts,
   runtime images, logs and source control.
3. Use disposable test material to confirm that an incorrect evidence-signer
   fingerprint fails verification and an incorrect verifier fingerprint or
   identity fails receipt validation.

If a role or fingerprint is wrong, stop signing. Correct the authorization
source and create a new transaction. Preserve existing bundles and receipts.

## Rotate keys and retain historical records<span id="rotation-and-retention"></span>

1. Generate the replacement key in the protected environment for its role.
2. Review its fingerprint and register it before use. Record when it
   becomes active, for example by date or release identifier.
3. Switch the affected role at that boundary and remove access to the old
   private key. Retain its public key and authorization history.
4. Test a new evidence and receipt transaction before relying on the change.

Rotation alone does not require regenerating historical evidence. Native
receipts v1 and v2 do not authenticate their issuance time. Keep independent
records of when a receipt was issued or received if that matters to your
authorization policy.

## Respond to a compromised key<span id="incident-response"></span>

Stop signing with the affected key and revoke its authorization immediately.
Record the suspected compromise window, preserve the public key and
authorization history, and identify potentially affected bundles and
receipts. If timing is uncertain, record that uncertainty.

Generate a replacement for the affected role. Re-evaluate high-impact
decisions independently. Signing the old bytes again does not establish
that their contents were trustworthy. The original signature can still
verify after revocation, so check authorization separately.

See [Security practices](../security/best-practices.md) for runtime and storage
controls and [Verify evidence and receipts](evidence-and-verification.md) for
receipt retention.

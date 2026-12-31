# Security practices

> **Security guidance**
>
> **In plain language:** Keep signing keys separate and check the evidence
> against expectations you obtained independently.
>
> **Objective:** Preserve the original inputs and stop when a required check
> fails.
>
> **Assets or boundary:** Signing keys, artifact and runtime identities,
> schedules, policies, evidence and receipts.
>
> **Use this page when:** Setting up a workflow, reviewing key custody or
> responding to suspected tampering.

Use the [trust model](trust-model.md) to assign roles. Keep host, container,
key management and model safety controls in place alongside these practices.

## Operating assumptions and residual risk

These practices assume that the deployment can keep private keys out of
untrusted provider code, maintain an authoritative fingerprint and anchor
source, restrict access to materialized inputs, and preserve immutable outputs.
If those capabilities are absent, signature and replay checks can still expose
inconsistency but cannot create the missing trust separation.

The controls below reduce accidental substitution, key misuse, mutable-input
drift, and unsafe artifact handling. They do not attest execution, prove that a
provider reported truthful measurements, establish that a schedule or
threshold is sufficient, or harden the host and accelerator. Use the
[Threat model](threat-model.md) to decide which residual risks require external
controls.

The stock OCI run path uses a single orchestrating process on the host plus two
model workers. The host loads the evidence-signing key, prepares the canonical
schedule, launches the separately pinned workers, validates their closed
outputs, and signs the finalized bundle. Each worker sees only its own
read-only artifact and support material, the read-only side job, and an
isolated writable output directory. The signing key remains host-side and is
never mounted into model workers.

Protect the host coordinator. A compromised coordinator can read the
file-backed key or misrepresent worker execution.
InvarLock does not currently expose a KMS, HSM, or remote-signer interface.
Treat file-backed signing as the baseline implementation. A deployment needing
a stronger signing boundary can create complete records in isolated execution,
then use import mode in a controlled signing environment until an external
signer interface is available.

The inline native local-judge route runs all three roles in one strict
container. Its trusted runtime process can read a mounted signing key.
Use frozen-answer collection and separate `judge_import` publication when
the key must remain outside model execution. See the [local judge boundary](../reference/judge-measurements.md#native-local-judge-collection).

## Separate roles and keys

Use different Ed25519 keys for evidence production and independent
verification. The commands below need OpenSSL with Ed25519 support.
Generate each key in its own protected environment with a restrictive
umask and a new filename.

```bash
umask 077
openssl genpkey -algorithm ED25519 -out evidence-signer.pem
openssl genpkey -algorithm ED25519 -out evidence-verifier.pem
```

Keep private keys out of requests, evidence, logs, shell history, images
and source control. Pin the expected evidence signer for verification.
When consuming a receipt, pin the verifier identity and fingerprint.

A signed native or captured pack records the signing fingerprint in
`manifest.json`. A signed receipt records the verifier fingerprint.
Distribute approved values separately. See
[Manage signing keys](../user-guide/key-management.md) for a worked example.

### Protect signing keys<span id="key-custody-baseline"></span>

| Lifecycle stage | Minimum practice |
| --- | --- |
| Generation | Create each key in its own controlled environment using system randomness. |
| Storage | Limit read access to the signing role. Keep untrusted model and provider code away from the key. |
| Authorization | Register the raw public-key fingerprint, owner, role, scope, activation and expiry. |
| Use | Log signing requests without exposing private material or sensitive content. |
| Backup | Encrypt, restrict, inventory and recovery-test backups if your recovery policy uses them. |
| Rotation | Authorize the successor before use. Retire the old private key and retain its public history. |
| Revocation | Publish the affected fingerprint and effective time through a channel at least as strong as the approval channel. |
| Destruction | Remove active, cached, staged and backup copies under a documented process. |

Mode `0600` still permits access by the same user. Protect the host and
signing process against privileged access. The CLI uses an unencrypted
PKCS#8 Ed25519 key file. A managed signer requires separate integration.

### Check key fingerprints<span id="fingerprint-handling"></span>

InvarLock fingerprints the raw 32-byte Ed25519 public key with SHA-256 and
prefixes the lowercase hexadecimal digest with `sha256:`. Do not substitute a
SHA-256 digest of PEM text or SubjectPublicKeyInfo DER. These encodings
produce different values.

Bootstrap fingerprints through an authorized identity record or out-of-band
comparison. Reading the first observed fingerprint from an untrusted pack and
authorizing it automatically is trust on first use and does not resist an
initial substitution attack.

## Pin and materialize inputs

Before evaluating a candidate, freeze the inputs.

1. Materialize the checkpoint, tokenizer, dataset source, policy, provider
   executable and support files. Pin immutable upstream revisions and
   check local content digests.
2. For run-mode JSONL, review the input and expected-output field mapping,
   optional ID field, exact-prefix limit, source order and SHA-256 digest
   before seeing subject results.
3. Keep request-owned material under an access-controlled request root.
   Configure optional provider support under caller-owned resource roots.
   Prevent writes to fixed inputs during the transaction.
4. Pin the OCI image by digest. Retain portable locators alongside content
   digests or typed immutable identities where supported. A moving branch,
   tag or dataset revision cannot identify a fixed input.

## Keep runtime permissions with the host<span id="keep-runtime-configuration-outside-request-authority"></span>

The request expresses comparison intent. Runtime image digest, device, and
optional provider support resources come from caller-owned configuration. Keep
network and remote code disabled for native model workers. A risk approval does
not override strict runtime restrictions. Authorize optional provider and scorer
code explicitly. Hosted judge collection uses a separately authorized network path.

Use external egress controls. The in-process network guard cannot isolate
an adversarial workload. Patch the host, engine, kernel, drivers and firmware
and restrict device access. Containers share host resources and do not
attest execution.

## Authorize scorer extensions explicitly

When `comparison.scorer_extension` is selected, review the scorer
implementation and configuration before use. Pin its ID, version, descriptor
digest, and configuration digest in independently controlled policy bytes, and
resolve that same binding for evaluation and verification. In Python, supply
an explicit `ScorerExtensionRegistry`. For installed scorers, the CLI requires
`--allow-installed-scorers` or the corresponding environment opt-in.
Installation and the submitted request alone do not grant permission.

| Scoring path | What the verifier checks | What to review separately |
| --- | --- | --- |
| Deterministic extension | Approved identity, configuration and repeatable replay | The implementation runs in trusted processes. Review it and enforce isolation externally. |
| Captured `recorded` metric | Approved provenance, retained scores and aggregation | How the original scores were assigned |
| Built-in `judge` | Retained measurements against the plan, analysis and recipient policy | Judge suitability, collection environment and authorization |

Keep deterministic extensions local. Reject extensions that use network
calls, external models, externally assigned ratings, SQL or code execution,
model-based semantic similarity or an LLM judge.

## Use per-side OCI isolation

For run mode, pin the baseline and subject image digests independently. Common
image, device and entrypoint options supply defaults. Override them per
side when the workers need different configurations. Keep
schedule preparation, output validation, and evidence signing on the host.

Two CPU workers or two workers with different explicit CUDA indexes may run
together. Other combinations run sequentially. A bare `cuda` request can
expose every GPU to a worker. Use an explicit index such as `cuda:0` to
select one. The engine, driver and host enforce device isolation.

## Establish independent anchors

Choose trust inputs by evidence family and obtain them independently of
the submission.

| Evidence | Independent inputs |
| --- | --- |
| Native pack v1 | Policy bytes, both artifact-identity digests, canonical schedule digest, both runtime digests and signer fingerprint. Include the normalized-request digest whenever either side uses `llama_cpp` or `vllm_offline`. |
| Captured pack v2 | Both complete-run digests, normalized-request digest, policy and signer fingerprint. |
| Bounded judge evidence | Recipient policy pinning the expected signer, subject, runs, cases, plan, measurements, analysis and result. Include the native capture binding when present. |
| [Combined evidence set](../reference/evidence-sets.md) | Approved inputs for both members and their shared comparison. Reverify both members together. |

For signed receipts, protect the verifier's identity and key separately.
Use a verifier-owned `invarlock/trust-inputs-v1` profile for native packs or
`invarlock/trust-inputs-v2` for captured packs. The
[trust model](trust-model.md#captured-hosted-and-judge-trust-inputs)
explains the scope of each result.

Use `invarlock evaluate --preflight` before allocating compute. Native
preflight checks the request, signing key and applicable launch settings.
It loads an authorized extension scorer to validate its descriptor,
configuration and task compatibility. It does not pull images, start
containers, load model weights, run inference, sign or publish evidence.

For a native policy with sample requirements, v2 preflight checks the
minimum record count. The interval width remains `pending_execution`.
Only observed results can establish precision and the policy decision.

## Optional runtime release qualification

These optional maintainer checks qualify a particular source revision and
runtime image. Ordinary evaluation, verification and reporting do not
require a Git checkout or retained reference study. See the
[runtime qualification steps](../user-guide/runtime-providers.md) for the
full commands and inputs.

| Target | What it establishes |
| --- | --- |
| `make runtime-qualification-canary` | One representative transaction through the exact image. Retain the evidence, signed receipt and verifier-owned trust profile. |
| `make runtime-qualification-readiness` | Checks the retained canary and frozen target inputs without running the target model. |
| `make runtime-qualification-evidence` | Rechecks the canary, runs the target, compares preflight and verified request digests, validates its signed receipt and checks that the report identifies the same pack. |

Changing the image digest requires a fresh signed canary. A successful
canary does not establish that a different model fits the device, loads
with the backend or completes its comparison.

Supply a source archive, its digest and a commit available to local Git.
The driver recreates the archive and compares the source inventory and
bytes. A commit label alone is insufficient. The image must carry matching
source labels. The driver checks caller-pinned candidate wheels against
the source and starts an isolated interpreter without installed `.pth` or
`sitecustomize` processing. The private summary identifies the wheels and
interpreter by digest.

The driver uses a private snapshot and an empty working directory. It
keeps the original request root for relative inputs, so fixed material
can remain read-only. Choose fresh evidence, receipt, report and summary
destinations. Their parents must already exist as real directories outside
the evidence destination, with no symlink ancestors.

## Verify the selected evidence

For a native pack, run the verifier with your approved profile and a new
receipt path outside the pack.

```bash
invarlock verify evidence/ \
  --trust-profile trust/trust-inputs.json \
  --receipt verification.receipt.json \
  --json
```

Require exit `0` for acceptance. Native exit `7` means replay completed
and the policy failed. Preserve any signed rejection receipt. A malformed
input or setup failure may leave no receipt.

Before relying on a receipt, verify it against the expected verifier
identity, fingerprint, original pack and independent inputs. Check the
signed verdict separately.

## Live collection and hosted captures

Keep native model workers offline. For a hosted judge, authorize network
access only for the collector. Check the call, token, cost, timeout and
retention limits. Reservations govern call admission and may differ from
provider usage or charges. Review prompts, answers and references before
sending them. Keep credentials out of requests, logs and evidence.
Offline import, verification and reporting need no judge credentials.

Hosted-service captures record a declared service configuration and
observation window. They cannot establish the provider's hidden model
weights or later behavior. Control scheduling and retries externally.
Collect a fresh run for
[hosted requalification](../user-guide/hosted-service-requalification.md).

## Fix case and run selection in advance<span id="precommit-schedule-and-run-selection"></span>

Pairing checks that retained records cover the same cases. It cannot
rule out cherry-picking. Before seeing results, approve the baseline and
subject, schedule and expected outputs, metric and threshold, runtime and
provider settings, seeds and decoding choices. Specify how to select runs,
retry failures and retain superseded attempts.

Use independent or held-out schedules when repeated tuning would otherwise
leak evaluation information.

When evidence informs a high-impact decision, separate the person or service
that selects the subject and retries from the person or service that controls
the schedule and accepts the receipt.

## Preserve the original evidence<span id="preserve-canonical-artifacts"></span>

Treat the published evidence directory as immutable. Never edit, normalize,
compress in place, or insert a receipt after publication. Store related output
beside it as shown here.

```text
review/
├── evidence/                    # signed immutable evidence bundle
├── verification.receipt.json   # signed decision, including a possible rejection
├── evidence.html               # optional, regenerable presentation
└── external-attestation/       # optional independently trusted material
```

Verify again after transport and before relying on the evidence. The HTML view
and copied summaries are not substitutes for the bundle and signed receipt.

Do not include secrets, access tokens, private host names, local filesystem
paths, environment dumps, or private keys in public evidence or reports.
Inspect imported provider output before publication. A correctly signed
pack can still disclose sensitive content.

### Data handling and retention

Classify prompts, labels, responses and case IDs before evaluation.
Define retention and deletion periods. Restrict read access independently
of signing authority. Protect transfers and encrypt request roots, evidence,
receipts and backups at rest when required.

Review all attachments and exports before sharing them. A client package
can include original evidence even when the brief hides scored answers.
An `--insights` export can include all available cases even when the report
shows a selection. Public-evidence screening detects selected patterns.
It cannot clear every secret, identifier, copyrighted passage or personal
record for publication.

Keep the immutable evidence bundle for as long as the decision must remain
auditable. Retain receipts and the historical evidence-signer and verifier authorization
records for the same interval. Delete temporary materializations, caches, and
private keys according to the deployment policy without modifying the signed
bundle that remains under retention.

## Harden the execution environment

- Isolate model and provider material in a patched runtime. Restrict
  files, devices, processes and secrets to what the worker needs.
- Deny native worker network egress at the infrastructure boundary.
  Disable remote model code and unauthorized plugins.
- Prefer formats and loaders that avoid executable deserialization.
  Pin and scan dependencies and images.
- Keep signing keys off model workers. Use separate import and signing
  if an inline local judge cannot meet that requirement.
- Obtain external attestation when proof of execution is required.
  Rerun high-impact or borderline comparisons independently.

InvarLock's runtime manifest and provider receipt improve traceability. They do
not secure the host or attest that the declared image executed.

## Respond to key or runtime compromise

1. Stop signing with the affected key and preserve audit records.
2. Identify the exposure period and revoke the fingerprint in the
   authoritative registry.
3. Find affected packs and receipts. Suspend downstream reliance until
   their evidence and approvals have been checked independently.
4. Rotate the key, distribute its replacement fingerprint independently
   and regenerate evidence or receipts in a trusted environment as needed.

Changing an expected fingerprint locally without a recorded authorization
update hides the incident. Re-signing an old receipt under a new verifier key
can renew verifier accountability only after the underlying pack and anchors
are rechecked.

For a compromised runtime image, revoke the digest in the runtime-anchor
source, determine which packs bind it, and create new evidence under an authorized
replacement image. Do not treat an unchanged Dockerfile as evidence that the
new image is byte-identical or that the old result remains trustworthy.

## Review before acceptance

Use the [acceptance checklist](../assurance/acceptance-checklist.md).
Check that the schedule fits the intended decision and the threshold was
set before results were visible. Confirm baseline trust independently.
Decide whether a borderline result calls for replication and whether
digest matching is sufficient for the execution claim.

Read the [Threat model](threat-model.md) before using evidence for a
high-impact decision.

## References

- National Institute of Standards and Technology,
  [SP 800-57 Part 1 Revision 5: Recommendation for Key Management](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-57pt1r5.pdf),
  2020.
- National Institute of Standards and Technology,
  [Digital Signature Standard](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.186-5.pdf),
  2023.
- [RFC 8032: Edwards-Curve Digital Signature Algorithm](https://www.rfc-editor.org/info/rfc8032/),
  2017.
- National Institute of Standards and Technology,
  [SP 800-190: Application Container Security Guide](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-190.pdf),
  2017.

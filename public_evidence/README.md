# Public evidence

This directory is the public index for evidence created with the canonical
InvarLock transaction. Each published entry contains an
`invarlock/evidence-pack-v1` bundle and its independently signed verification
receipt.

A separate [captured reference index](../examples/captured-results/references/README.md) provides the complete
4,000-pair K2 Horizon 32B routing prompt comparison with current captured
verification and an authentic regression receipt. Its recorded-score assurance
differs from this native transaction index. The broader
[campaign inventory](../examples/qualification/k2-horizon/retained-results.md)
retains the other workflow outcomes and source references.

Every current entry uses a 400-record paired schedule selected from pinned
public datasets. Text comparisons use a domain-balanced MMLU-Pro suite.
Vision-text comparisons use a subject-balanced MMMU-Pro Vision suite. Both
suites are exactly balanced across answer choices A-J. The checked-in
[qualification-suite manifest](../docs/reference/qualification-suites.manifest.json) records the
source revisions, licenses, exclusions, deterministic selection algorithm,
distributions, selected IDs, and schedule digests. See the
[publication guide](../docs/user-guide/public-evidence.md#published-evidence)
for the complete inventory and interpretation boundary.

## Runs and imports

The three GGUF packs contain the original runs. The four entries below are
new signed imports of observations from the linked runs archived in v0.17.6.
Each import reuses the paired records, provider observations, runtime files
and schedule byte for byte. The new request uses the saved schedule in place
of the original dataset preparation step. No model was run again. Each import
has its own request, comparison ID, pack signature and verification receipt.
The results and policy decisions are unchanged. The new signatures cover the
import and its verification. The original signatures remain with the archived
runs.

| Archived run | Original manifest SHA-256 |
| --- | --- |
| [Mistral 7B](https://github.com/invarlock/invarlock/tree/v0.17.6/public_evidence/evidence/mistral-7b-weight-scale-hf) | `c6072084720867a75502fb29159b597e4ee35577e0b2e6c9406cba2482f12c14` |
| [Qwen2-VL](https://github.com/invarlock/invarlock/tree/v0.17.6/public_evidence/evidence/qwen2-vl-2b-7b-multimodal) | `f85d0b94ccf3f1cb58afb235463d5ea72a2172bc39f1ae278d12f6dc039501fe` |
| [Qwen2.5 14B](https://github.com/invarlock/invarlock/tree/v0.17.6/public_evidence/evidence/qwen2.5-14b-weight-scale-hf) | `759c9946d17655e3af2c202eb18de68f1295324929a76826d694f654a00a27f0` |
| [TinyLlama TensorRT-LLM](https://github.com/invarlock/invarlock/tree/v0.17.6/public_evidence/evidence/tinyllama-tensorrt-llm-checkpoints) | `3c32a46fd20d71eb5d7fa8ab719e761b302ec73ee41aeb579a4e6ffaa9705b57` |

## Verify a published comparison

When evidence is added, the source repository may carry the complete pack or a
hash-bound external release asset. Installed wheels contain only the compact
index. The signed bundle records the policy digest. The
[reference policies and anchors](../scripts/release/reference_evidence/)
are available separately.
The verifier's independently obtained copy of that policy, expected artifact-
identity and canonical-schedule digests, expected runtime digests,
evidence-signer and verifier fingerprints, and private signing key are trust
inputs. Those verifier-owned inputs remain outside the submitted bundle and
arrive through independent channels. The verifier checks them against the
signed evidence. All seven published receipts also bind the independently
approved normalized request digest.

See the [verification guide](../docs/user-guide/evidence-and-verification.md)
for obtaining these anchors. Verify the comparison with a fresh receipt path.

```bash
invarlock verify PATH/TO/EVIDENCE \
  --policy policy.json \
  --expected-baseline-artifact "$BASELINE_ARTIFACT_DIGEST" \
  --expected-subject-artifact "$SUBJECT_ARTIFACT_DIGEST" \
  --expected-schedule "$SCHEDULE_DIGEST" \
  --expected-baseline-runtime "$BASELINE_RUNTIME_DIGEST" \
  --expected-subject-runtime "$SUBJECT_RUNTIME_DIGEST" \
  --expected-signer "$EVIDENCE_SIGNER_FINGERPRINT" \
  --expected-request-digest "$REQUEST_DIGEST" \
  --receipt verification.receipt.json \
  --verifier-signing-key verifier.pem \
  --verifier-identity verifier.example
```

Render the signer-authenticated comparison report.

```bash
invarlock report PATH/TO/EVIDENCE
```

Publication review must validate the pack and its receipt independently.
Validate the receipt using the Python facade described in the
[API guide](../docs/reference/api-guide.md#verify-a-signed-receipt) with an
independently recorded verifier identity and fingerprint.

The complete local-entry, external release-asset, disclosure-review, and
empty-state procedures are in the
[public evidence guide](../docs/user-guide/public-evidence.md). After changing
the source index or adding a local entry, synchronize and audit the compact
package copy.

```bash
make public-evidence-sync
make public-evidence-audit
```

The synchronizer derives local entries from `evidence.meta.json`. An
external-only entry is instead written to this directory's source index with
an HTTPS locator and canonical archive digest, then copied to the package by
the same synchronization command.

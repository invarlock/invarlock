# Supported evidence formats

> **Reference**
>
> **Surface:** Native comparison reports, signed receipts and acceptance attestations.
>
> **Stability:** Each format identifier fixes the meaning of its fields.
>
> **Use this page when:** Checking a native pack or rebuilding a comparison
> from recorded observations.

## What the verifier accepts

A native `invarlock/evidence-pack-v1` must contain
`invarlock/comparison-report-v3` at `reports/evaluation.report.json`.
The pack, report and receipt have independent version numbers. For exact
match, evaluation and verification both use `newcombe_hybrid_score_paired_v2`.

| Native receipt | When to use it |
| --- | --- |
| `invarlock/evidence-verification-receipt-v1` | The recipient checks the required anchors without a separate request digest. |
| `invarlock/evidence-verification-receipt-v2` | The recipient supplies an independently approved normalized request digest with `--expected-request-digest`. This is required for GGUF. |

An [acceptance attestation](acceptance-attestations.md) uses contract
label `0.15.0` for either receipt. This label is independent of the
installed package version. The recipient still checks the signers, trust
inputs and technical decision against their own policy.

[Captured comparisons](evaluation-records.md) and
[judge measurements](judge-measurements.md) have separate formats.

## Regenerate a comparison

Native verification, reporting and acceptance require report v3. Keep
packs with report v1 or v2 and their original receipts intact for audit.
A new import has its own request, manifest and signature. A recipient
must approve the new inputs independently before relying on the result.

If the report format is unsupported, native verification returns exit
code `4` without a verdict or a new receipt. Editing the format field would
invalidate the signed evidence. A receipt or summary alone cannot reconstruct
the comparison.

1. Obtain the original paired records, schedule and complete provider files
   for both sides. Check their source before using them. If the inputs are
   incomplete, collect a new evaluation.
2. Create a separate [import request](../user-guide/evaluation-request.md#import-mode)
   with the approved policy and a fresh output directory. Run
   `invarlock evaluate` on the request. An import checks the recorded
   observations and rebuilds the comparison without running either model.
3. Give the recipient the new pack and arrange independent access to its
   trust inputs. The recipient [verifies the comparison](../user-guide/evidence-and-verification.md)
   and signs a new receipt. Check integrity and the policy verdict separately.

See the [public examples](../user-guide/public-evidence.md#published-evidence)
for comparisons that identify both the imported observations and their source.

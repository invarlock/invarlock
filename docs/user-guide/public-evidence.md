# Publish public evidence

> **User guide**
>
> **Outcome:** Verify a public evidence entry, publish it locally or as a
> release asset with a digest, and update the wheel index.
>
> **Audience:** Maintainers publishing evidence for independent review.
>
> **Prerequisites:** An immutable signed pack, a separately signed receipt,
> independent anchors, permission to publish every record and a clean
> checkout.

The [public index](https://github.com/invarlock/invarlock/blob/main/public_evidence/evidence_index.json)
lists signed native `invarlock/evidence-pack-v1` directories and their
separate verifier receipts. Each published comparison covers 400 paired
records from a pinned public dataset. Review the complete pack and receipt
for disclosure before adding an entry.

## Published evidence

All seven comparisons passed their own policies. Each policy required at
least 400 pairs. A pass describes the comparison on that schedule. It
does not establish general model quality, equivalent outputs or deployment
readiness.

The three GGUF entries are original runs. The Mistral 7B, Qwen2.5 14B,
Qwen2-VL and TinyLlama entries are signed imports. They reuse the original
provider observations and paired schedules without running the models again.
Their new signatures cover the imported comparisons and their verification.
The [archived runs and original manifest hashes](https://github.com/invarlock/invarlock/tree/main/public_evidence#runs-and-imports)
identify the source evidence for each import.

**Exact match.** The change and its paired 95% interval are in percentage
points. The policy required a lower bound of at least −2 points and a width
of at most 10 points. The three GGUF comparisons also required at least
20% accuracy on each side.

| Comparison | Baseline → candidate accuracy | Change | 95% interval |
| --- | ---: | ---: | ---: |
| Qwen3.5 9B, BF16 → Q5_K_M GGUF | 53.00% → 54.75% | +1.75 | −0.83 to +4.32 |
| Qwen3.8 27B, BF16 → Q5_K_M GGUF | 63.00% → 64.50% | +1.50 | −0.74 to +3.75 |
| Ministral 3 8B, BF16 → Q5_K_M GGUF | 44.75% → 45.25% | +0.50 | −1.12 to +2.12 |
| Qwen2-VL, 2B → 7B | 14.50% → 25.50% | +11.00 | +6.34 to +15.67 |
| TinyLlama 1.1B, two TensorRT-LLM engines | 0% → 0% | 0.00 | −0.95 to +0.95 |

**Why did two zero scores pass?** TinyLlama's policy checked the change
and precision without an absolute accuracy floor. Neither engine matched
any expected answer. The evidence exercises the TensorRT-LLM runtime path
but cannot establish that the engines gave the same answers.

The GGUF comparisons use Hugging Face Transformers for the baseline and
llama.cpp for the quantized derivative. Ministral is an additional model
family outside the evaluator qualification matrix. Qwen2-VL uses the
Hugging Face vision-text provider.

**Normalized negative log likelihood (NLL).** For each Hugging Face text
checkpoint, the candidate has weights scaled by 0.99. The ratio divides
the candidate mean NLL per expected UTF-8 byte by the baseline mean.
Both upper bounds meet the 1.05 ceiling and both interval widths meet the
0.05 limit.

| Checkpoint | Ratio | Paired 95% interval |
| --- | ---: | ---: |
| Mistral 7B | 0.9979 | 0.9970 to 0.9988 |
| Qwen2.5 14B | 0.9985 | 0.9955 to 1.0015 |

A ratio of 1 means equal mean loss. The Mistral interval lies entirely
below 1. The Qwen2.5 interval includes 1, so those observations remain
consistent with equal mean loss. The policy allows a small increase in
loss for both comparisons.

The text schedule draws 28 or 29 cases from each of 14 MMLU-Pro test
domains. The vision-text schedule draws 13 or 14 cases from each of 30
MMMU-Pro Vision test subjects. In each schedule, every answer choice
from A through J is correct for 40 cases. The
[qualification-suite manifest](../reference/qualification-suites.manifest.json)
records dataset revisions, licenses, filters, selection procedure, selected
IDs, distributions and schedule digests. The tables round values for display.
Use the signed records for the exact values.

## Captured comparison reference

The [captured reference index](https://github.com/invarlock/invarlock/tree/main/examples/captured-results/references)
covers signed pack-v2 comparisons, including likelihood scores, hosted
responses and evaluator exports. It is separate from native runtime
qualification. For example, the K2 Horizon 32B routing comparison contains
4,000 pairs. Offline replay aggregates the recorded scores and reproduces
the original regression. Its authenticated receipt records a rejection.

## Choose where to publish<span id="publication-boundary"></span>

Choose a carrier based on pack size and where you can retain the original files.

| Carrier | Contains | Intended use |
| --- | --- | --- |
| Repository-local entry | Full evidence directory, receipt, and metadata beneath `public_evidence/evidence/SLUG/` | Small packs that are appropriate for Git history |
| External release asset | Archive available over HTTPS plus digest metadata in the index | Large packs retained outside Git while remaining content-addressed |

The wheel includes the compact `evidence_index.json` with locations and
hashes. It omits the public packs and receipts. Verify retrieved evidence using
[independent anchors](evidence-and-verification.md#obtain-each-anchor-independently)
and validate its signed receipt.

## Prepare a local entry

Choose a stable, portable slug. Stage these three objects under it.

```text
public_evidence/evidence/example-comparison/
├── evidence/                       # immutable invarlock/evidence-pack-v1 directory
├── verification.receipt.json      # separately signed receipt
└── evidence.meta.json              # publication metadata
```

Use the closed `evidence.meta.json` format shown below.

```json
{
  "artifact_paths": {
    "evidence_pack": "evidence",
    "verification_receipt": "verification.receipt.json"
  },
  "format_version": "invarlock/public-evidence-meta-v1",
  "summary": "Authenticated baseline-versus-subject comparison under the published policy"
}
```

The pack must be a real directory, the receipt must be a regular file beside
it, and neither may be a symbolic link. The metadata paths are relative to the
entry and cannot escape it.

Before indexing, rerun strict verification with independent inputs and
a new receipt path outside the pack. Validate the original receipt with
`verify_signed_verification_receipt`. A local entry requires a signed native
receipt recording `ok: true`, `integrity_ok: true`, `policy_verdict: pass`
and `verification_status: 0`. All seven entries include the normalized request
digest in a signed v2 receipt. To check that binding, pass an independently
approved `--expected-request-digest` to the CLI and the same digest as
`expected_request_digest` to the receipt verifier. GGUF evidence requires
this binding.

## Review what can be shared<span id="disclosure-review"></span>

Review the pack, receipt and any reports you plan to share. Check prompts,
outputs, case IDs, group labels, locators, runtime descriptions and error
messages. Exclude all of the following from publication.

- Private or proprietary prompts and outputs.
- Access tokens, credentials, private keys and signed download URLs.
- Absolute user, host, cache and temporary paths.
- Private host names, addresses and environment dumps.
- Unpublished model or dataset identifiers.
- Internal operational notes.

Cryptographic validity does not make content safe to disclose. If redaction
would change authenticated bytes, keep the original private and create a
new evaluation from publication-safe material.

## Build and audit the index

For local entries, rebuild the compact index and run the audit from the
repository root.

```bash
make public-evidence-sync
make public-evidence-audit
```

Check these fields in each generated entry.

- Slug, logical path, summary and evidence class.
- Pack kind, file count, total bytes and control-file hashes.
- Receipt path, byte size and SHA-256 digest.

For local entries the audit checks the pack, signed receipt and recorded
pass. It verifies the receipt signature against the embedded key and checks
the fingerprint, manifest and input bindings. Independent authorization
comes from the verification and receipt-validation steps in
[Prepare a local entry](#prepare-a-local-entry). Retain those review inputs
outside the submitted pack.

The synchronizer rebuilds the source index from local metadata, preserves
validated external-only entries, and writes the same bytes to the package-owned
index. Every local directory must appear in the index. External entries
can coexist without empty placeholder directories. Reported artifact sizes,
file counts, and hashes are checked against each local carrier.

## Use an external release asset

For a large pack, create a deterministic archive containing the immutable
evidence directory and signed receipt. Publish the archive as a release asset,
then record an HTTPS URL and independently computed SHA-256 in the corresponding
artifact summary's `external_asset` object.

```json
{
  "external_asset": {
    "sha256": "sha256:VERIFIED_ARCHIVE_DIGEST",
    "url": "https://github.com/OWNER/REPOSITORY/releases/download/TAG/ASSET"
  }
}
```

Use a real lowercase digest in the index. The shown value, owner, repository,
tag, and asset name are placeholders. The audit requires HTTPS and a canonical
`sha256:` value when the local artifact is absent.

For an external-only entry, edit `public_evidence/evidence_index.json`.
Use the same fields as a local entry and add `external_asset` to each
absent artifact's summary. Run `make public-evidence-sync`, then
`make public-evidence-audit`. Avoid an empty local directory. The
synchronizer expects a complete local entry and gives it priority when
the same slug appears in both places.

The audit checks the external listing. Verify the archive itself separately.

1. Obtain the expected archive digest from the independently maintained index.
2. Download the exact asset without executing it.
3. Hash the downloaded bytes and compare the result with the expected digest.
4. Extract into a new bounded directory without following links.
5. Run `invarlock verify` with independent anchors and a fresh receipt path.
6. Validate the original receipt against the expected verifier identity and
   fingerprint. Check the signed verdict separately.

The URL locates the asset. Its digest identifies the bytes. Revalidate the
digest and publication record after moving or replacing an asset.

## Keep a valid empty index<span id="empty-state-behavior"></span>

For a repository with no entries, use this empty index.

```json
{
  "carrier_policy": {"installed_wheel": "compact_index_only"},
  "entries": [],
  "evidence_count": 0,
  "evidence_file_count": 0,
  "evidence_size_bytes": 0,
  "format_version": "invarlock/public-evidence-index-v1",
  "status": "not_created",
  "status_label": "Evidence not yet created"
}
```

Keep the **Evidence not yet created** state until a strictly verified,
disclosure-reviewed pack and receipt are publishable.

## Final publication checklist

- [ ] The pack matches the original signed evidence.
- [ ] Strict verification succeeds with independently approved inputs.
- [ ] The signed receipt verifies independently and stays outside the pack.
- [ ] Disclosure review covers every byte intended for publication.
- [ ] The local or external carrier is immutable and identified by digest.
- [ ] `make public-evidence-sync` makes only the expected index changes.
- [ ] `make public-evidence-audit` succeeds.
- [ ] Documentation and release notes describe only available evidence.

For artifact roles, see [Evidence artifacts](../reference/artifacts.md). For
acceptance semantics, see [Verify evidence and receipts](evidence-and-verification.md).

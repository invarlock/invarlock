# Completed client review examples

These worked examples demonstrate a fully populated handover: intended use,
assessed change, business purpose, sample and threshold rationale, owner,
recommendation, completed decision and a dated next action. The fictional
organization and owners are labeled in the opening. Measurements, policies,
identities and recipient outcomes come from retained real references.

Both examples use structured context v2. Each brief pairs the policy result
with the owner's scoped decision and next action. **Decision rationale**
uses the optional authored `summary` to explain the most important risk or
limitation. The full review adds the cited basis and a test record. The
technical appendix leads with unresolved checks and retains the methods.
The score bars use a shared scale starting at zero; exact values remain beside
them. Each result links to its source and requirements. Suggested follow-up actions
explain unresolved checks without changing the owner's decision or the policy.
The HTTP example also cites two retained cases: a punctuation difference that
changes a literal-match score and a match lost by the candidate. Their selection
rule is explicit. The author's tally across all 400 pairs shows 13 gains,
9 losses, 11 shared matches and 367 shared misses. The change of four matches
alone hides the losses. Expand the lost or gained matches in the HTML brief to inspect the case IDs.
Packaging counts literal matches and checks the totals against both retained
means. This does not replay the policy or call the model.

| Example | Technical result | Fictional owner decision |
| --- | --- | --- |
| Mistral likelihood comparison | Regression under the recorded policy | Decline the checkpoint replacement; retain the baseline and assess instruction following separately. |
| Local HTTP comparison | Comparative policy passes; absolute scores remain low | Accept the engineering rehearsal; decline application release and prepare a workload-specific evaluation. |

The 400 cases are real retained observations. Their documented origin is an
existing fixed LAMBADA subset. The fictional business rationale illustrates why
an owner might choose that bounded scope; it does not invent a historical sample
size calculation or claim production representativeness. Similarly, the recorded
thresholds predate measurement, while the business explanations in these examples
are authored afterward.

## Build the complete packages

From an installed source checkout, choose a fresh output directory:

```bash
python examples/client-review/build.py --output output/client-review-worked
```

Open `output/client-review-worked/index.html`. Each example includes:

- `brief.html` and `brief.md`: concise decision record with links to the full review.
- `verification.html` and `.md`: recipient steps using separately approved inputs.
- `review-context.json`: reusable versioned commentary input.
- `review.html` and `review.md`: the completed client review.
- `authored-scenario.json`: editable fictional context, separate from evidence.
- `technical-report.html` and `.md` show the technical results with the owner's
  scope and restrictions in a separate section. The full review includes the
  author's narrative, examples and rationale.
- `evidence/`: the original signed pack, copied unchanged and independently
  verifiable with approved trust inputs.
- The original receipt, public keys, source inventory and source README, plus
  retained original report files where the reference includes them.
- `original-file-hashes.json`: identities of the copied original files.
- `package-manifest.json`: unsigned file inventory and generator identity.
- A ZIP containing the complete package. Extract it to read or verify it offline.

The generator uses the public `build_client_review` API and validates the captured
pack for rendering. Historical receipts are copied unchanged and labeled as
unverified attachments; their signatures and authority are not checked by packaging. It does not issue a new
recipient receipt or an organizational approval. A fictional owner decision is
ordinary attributed commentary, separate from the retained recipient result.
No model calls are made and existing output directories are refused.

## Use your own evidence and context

Copy `context.example.json`, replace its illustrative text, and run:

```bash
invarlock report /path/to/evidence --review-context context.json \
  --package output/client-handoff
```

A missing owner decision remains pending. Add `--retained-receipt` only to attach
an existing receipt with a matching evidence reference. The guide in the generated
package explains how recipients perform their own verification. See the
[client handoff guide](../../docs/user-guide/client-handoff.md) for field constraints.

## Check print delivery

Use the complete delivery exporter with an installed Playwright module and browser:

```bash
python examples/client-review/export.py \
  output/client-review-worked/likelihood-adverse output/client-review-delivery \
  --browser-module /absolute/node_modules/playwright --paper A4
```

The fresh delivery contains full and summary-only archives, PDF exports and a
separate final inventory. PDFs print evidence and snapshot identities and state
the companion-package requirement; they contain no local file URLs. Use `Letter`
for US paper. Long valid content continues onto further pages without truncating
conditions. A page-count target is not a comprehension guarantee.

The lower-level `print.cjs` writes PDFs and runtime metadata in a fresh package
copy for diagnostics. Use `export.py` when distributing an inventoried delivery.
See the client handoff guide for authenticated historical snapshots, structured
context v2, audience restrictions and reproducibility boundaries.

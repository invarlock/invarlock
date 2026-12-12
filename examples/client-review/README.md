# Would you ship either change?

One Mistral comparison failed its policy. The other passed with only 24 exact
matches in 400 cases. These examples show why a release owner might decline
both changes. **The measurements are real. The business decisions are fictional.**

## Build the complete packages

Install the core package from this checkout, then run the following from the
repository root. Choose a new output directory. The example makes no model calls.

```bash
python examples/client-review/build.py --output output/client-review-worked
```

Open `output/client-review-worked/index.html` and choose **Decision brief**
under either heading.

| Review | Recorded outcome | Example decision |
| --- | --- | --- |
| [Service handover](../hosted-service/references/mistral-7b-http/README.md) | The HTTP comparison passed its regression limit with no minimum accuracy. | Accept the rehearsal, decline deployment and plan a workload-specific evaluation. |
| [Text completion](../captured-results/references/mistral-7b-likelihood/README.md) | Prediction loss rose beyond the allowed 5%. | Keep the baseline and assess instruction following separately. |

## Look past the average

In **Service handover**, expand the gained and lost matches. The candidate
gained 13 matches and lost 9. Both versions matched on 11 cases and missed
on 367. The net gain of four conceals the losses.

The brief shows how punctuation can change a literal match and identifies a
case the candidate lost. The full review explains how the examples were
selected. The builder counts matches and checks both totals against the
saved means. It does not replay the policy.

Both comparisons use an existing 400-passage LAMBADA subset. The thresholds
predate measurement. The fictional owners' explanations came later and
cannot establish that this sample represents a production workload.

## Read the package

Start with the brief and use the other files to check the reasoning.

| File | What to look for |
| --- | --- |
| `brief.html` | Policy result, verification status, decision rationale and next action |
| `review.html` | Full review with examples and the author's rationale |
| `technical-report.html` | Unresolved checks, methods and measurements, separate from the owner's restrictions |
| `verification.html` | How to verify the original evidence with independently approved inputs |

Each page has a Markdown copy. `review-context.json` contains structured
context v2. Edit `authored-scenario.json` to change the fictional context.
The optional `summary` supplies the decision rationale.

The ZIP contains the unchanged `evidence/` directory, historical receipt,
public keys, source inventory, source README and available original reports.
`original-file-hashes.json` identifies the copied files. `package-manifest.json`
is an unsigned inventory.

**These examples leave the historical receipt unverified.** The builder uses
`build_client_review` to validate the captured pack for rendering and copies
the receipt as an attachment. It neither issues a new receipt nor grants
release approval.

## Use your own evidence and context

Copy `examples/client-review/context.example.json` to `context.json`, replace the
illustrative text and point the command at your evidence directory.

```bash
invarlock report /path/to/evidence --review-context context.json \
  --package output/client-handoff
```

A missing owner decision remains pending. Add `--retained-receipt` only to attach
an existing receipt with a matching evidence reference. The guide in the generated
package explains how recipients perform their own verification. See the
[client handoff guide](../../docs/user-guide/client-handoff.md) for field constraints.

## Check print delivery

With Playwright and a browser installed, export the text completion review.

```bash
python examples/client-review/export.py \
  output/client-review-worked/likelihood-adverse output/client-review-delivery \
  --browser-module /absolute/node_modules/playwright --paper A4
```

The fresh delivery contains full and summary-only archives, PDFs and a
separate final inventory. PDFs print evidence and snapshot identities and state
the companion-package requirement. They contain no local file URLs. Use `Letter`
for US paper. Long valid content continues onto further pages without truncating
conditions. A page-count target is not a comprehension guarantee.

The lower-level `print.cjs` writes PDFs and runtime metadata in a fresh package
copy for diagnostics. Use `export.py` when distributing an inventoried delivery.
See the client handoff guide for authenticated historical snapshots, structured
context v2, audience restrictions and reproducibility boundaries.

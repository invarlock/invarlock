<a id="would-you-ship-either-change"></a>

# Review two Mistral model changes

One Mistral comparison failed its policy. The other passed with only 24 exact
matches in 400 cases. The release manager declined both changes.

The measurements and policy checks come from retained evidence. The release
decisions and follow-up actions are illustrative.

## Build the complete packages

Install the core package from this checkout, then run the following from the
repository root. Choose a new output directory. The example makes no model calls.

```bash
python examples/client-review/build.py --output output/client-review-worked
```

Open `output/client-review-worked/index.html` and choose **Release decision**
under either heading.

| Review | Recorded outcome | Example decision |
| --- | --- | --- |
| [Service handover](../hosted-service/references/mistral-7b-http/README.md) | The HTTP comparison passed its regression limit with no minimum accuracy. | Accept the rehearsal, decline deployment and plan a workload-specific evaluation. |
| [Text completion](../captured-results/references/mistral-7b-likelihood/README.md) | Prediction loss rose beyond the allowed 5%. | Keep the baseline and assess instruction following separately. |

## Look past the average

In **Service handover**, open **Full review** to see the case breakdown.
The candidate gained 13 matches and lost 9. Both versions matched on 11
cases and missed on 367. The net gain of four conceals the losses.

Open **Changed answers** and select **11** in the Gained column.
In these 11 cases, only trailing punctuation changed. Select **7** in the
Lost column to see where the word itself changed. The builder checks the
match totals against the saved means. Grouping the cases leaves the recorded
scores unchanged.

The worked example opts into displaying short scored answers for the public
handover data. Packages built with the CLI show case IDs by default.
The loss comparison has no generated answers to compare.

Both comparisons use the same 400 LAMBADA passages and thresholds set
before measurement. The sample may not represent a production workload.

## Read the package

Start with **Release decision**. Use **Policy check** to inspect the limits
and **Verification** to repeat the check with independently approved inputs.
The HTML pages link to each other and work offline.

| File | What to look for |
| --- | --- |
| `brief.html` | Policy result, verification status, decision rationale and next action |
| `changes.html` | Changed answers and highlighted differences in the service handover |
| `policy.html` | How the interval compares with the policy limit and where to inspect each check |
| `review.html` | Full review with examples and the author's rationale |
| `technical-report.html` | Unresolved checks, methods and measurements, separate from the owner's restrictions |
| `verification.html` | How to verify the original evidence with independently approved inputs |

The brief, review, technical appendix and verification instructions also have
Markdown copies. The builder writes structured context v2 to `review-context.json`
and copies each source entry to `authored-scenario.json`. To change a decision
or its rationale, edit `scenarios.json` and rebuild in a fresh directory.

The ZIP contains the unchanged `evidence/` directory, historical receipt,
public keys, source inventory, source README and available original reports.
`original-file-hashes.json` identifies the copied files. `package-manifest.json`
is an unsigned inventory.

**These examples leave the historical receipt unverified.** The builder uses
`build_client_review` to validate the captured pack for rendering and copies
the receipt as an attachment. It neither issues a new receipt nor grants
release approval.

## Use your own evidence and context

Copy [the v2 template](context.example.json) to `context.json` and replace
the sample text. To migrate a v1 file, transfer the review details into the
template and fill in `intended_use`, `excluded_uses` and `decision_conditions`.
A policy pass alone cannot supply the owner’s decision.
Keep `decision_state` set to `pending` until the owner records a decision.
Point the command at your evidence directory.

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

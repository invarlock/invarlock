# Prepare a client review package

> **User guide**
>
> **Outcome:** Deliver a decision brief, an attributed review, a technical
> appendix and the original evidence with verification instructions.
>
> **Audience:** Evaluation engineers, client reviewers and release owners.
>
> **Prerequisites:** Python 3.12+, a compatible InvarLock installation, the
> evidence directory and a separately written review context.

Open **Release decision** for the owner's decision and next action.
**Policy check** shows the measured change and limits. **Verification**
shows the recipient status and next steps. For signed evidence, select a
command block to copy it in full. For unsigned evidence, request a fresh
signed package from the original inputs before independent verification.
Use **Back to top** on any page to return to the same set of review links.

Start with [two worked Mistral reviews](https://github.com/invarlock/invarlock/blob/main/examples/client-review/README.md).
In **Service handover**, the model passes its comparison and the release
manager declines deployment. In **Text completion**, the comparison itself
fails. You can build both packages without making model calls.

To create your own package, [supply the context](#supply-the-context) and
[build a fresh package](#build-a-fresh-package). If you received one, go to
[Verify the package and record a decision](#verify-the-package-and-record-a-decision).

Packaging validates native, captured, judge or combined evidence for
rendering without running models. An attached receipt remains unverified
unless you [authenticate a snapshot](#authenticate-a-receipt-snapshot)
with independent expectations. Combined snapshots recheck the components.
The release decision remains with the owner.

## Supply the context

Start from the [context example](https://github.com/invarlock/invarlock/blob/main/examples/client-review/context.example.json)
and replace the sample text. Save it as `review-context.json` using
`invarlock/client-review-context-v2`. If you have an older context, start a
new one with the owner. The builder rejects v1 and never infers approval from
prose.

| Field | Meaning |
| --- | --- |
| `format`, `title` | Format identifier and client-facing review title |
| `review_date`, `byline` | Date as `YYYY-MM-DD`, and author, role or accountable team |
| `context` | Nonempty list of rows, each containing a label and explanation as two strings |
| `intended_use`, `excluded_uses` | Workloads and users covered by the review and those outside its scope |
| `decision_conditions` | Conditions and limits on the owner's decision |
| `decision_state` | `pending`, `accepted`, `rejected`, `conditional` or `exception` |
| `exception_rationale` | Required for an [owner exception](#structured-decisions-and-generated-facts) |
| `next_action` | Named follow-up, owner and timing |
| `label` | Optional attribution label. The default is **Authored client review**. |
| `recommendation`, `decision` | Optional statements that explain the owner's position |
| `basis` | Optional labeled rationale rows, distinct from recorded measurements |
| `summary` | Optional plain-language summary of up to four labeled rows, each string at most 600 characters |

In `context`, explain what changed, why it matters and how
the cases and thresholds were chosen. Record gaps in workload coverage.
If the sample size has no documented rationale, say so. Name the decision
owner and put the next step, accountable person and date in `next_action`.

The optional `summary` appears under **Decision rationale** in the brief and
full review. Explain the main risk in plain language. Distinguish a measured
decline from an interval too wide to support a pass. A pass alone establishes
neither improvement nor suitability for deployment. Without a summary, the
brief shows the measurements and flags the missing interpretation.

The author must check commentary against the evidence. In `basis`, cite record
paths and JSON pointers, explain how you chose examples and include available
counterexamples. An illustration cannot establish frequency or general
capability. The technical appendix retains the methods and source records.

Use plain text. The reader rejects unknown fields, duplicate keys and invalid
dates. The context limit is 64 KiB, with up to 4,000 characters per text field
and 32 rows per list. The tighter `summary` limits in the table take precedence.

## Build a fresh package

```bash
invarlock report ./evidence \
  --review-context ./review-context.json \
  --package ./client-handoff \
  --retained-receipt ./historical-verification.receipt.json \
  --json
```

Omit `--retained-receipt` when no historical receipt is supplied. The receipt
must fit within 8 MiB and name the same evidence. Without independent
[receipt expectations](#authenticate-a-receipt-snapshot), packaging checks
only the attachment's structure and evidence reference. It labels the
attachment unverified.

The output directory must be new and outside the evidence. Symlinks and special
files are rejected. Evidence copies are bounded to 2 GiB, 4,096 entries including
directories and the root, and 16 nested directory levels. A source change during
preparation aborts publication. Keep individual report outputs, `--explain`
and `--case-id` in a separate command.

Open `client-handoff/brief.html`. Deliver the directory or its `handoff.zip`.
Extract the ZIP before following links.

| File | Purpose |
| --- | --- |
| `README.txt` | Where to start and what the package contains |
| `brief.html`, `brief.md` | Concise owner decision, recorded result, key values, limits and next action |
| `changes.html` | Changed literal matches, when available, grouped by gain, loss and punctuation |
| `policy.html` | All results, uncertainty intervals, policy limits and links to the original checks |
| `review.html`, `review.md` | Full attributed context and rationale with technical results |
| `technical-report.html`, `.md` | All metric results and exact checks, with owner restrictions shown separately |
| `verification.html`, `.md` | Package-local verification steps and troubleshooting |
| `review-context.json` | Exact supplied commentary bytes |
| `evidence/` | Every original evidence file, copied byte for byte |
| `verification.receipt.json` | Optional unchanged historical receipt or stored evidence-set result |
| `verification-snapshot.json` | Receipt check and recipient outcome, only when independent expectations were supplied |
| `original-file-hashes.json` | SHA-256 identities of copied originals |
| `package-manifest.json` | Generator identity and hashes of delivered files, excluding itself and the ZIP |

The brief preserves all conditions and blockers. It counts omitted passing
results and links to the appendix for details. The generated HTML uses local
links and no remote assets. Print the brief for a short decision record and
keep the full review alongside it. The [PDF exporter](#export-a-pdf) includes
the evidence and snapshot identities needed to find the companion package.

Expand **Results at a glance** for score bars, policy limits and a link from each
displayed result to its checks in the technical appendix. **Decision rationale**
contains the author's interpretation when supplied. **Generated facts** includes
coverage, receipt status, unresolved observations and the digests printed
with the brief.

Score bars start at zero. Accuracy uses the full 0–100% scale. Judge ratings
use the 0–1 rubric. Read them as ratings, never as accuracy percentages.
Loss comparisons label a shared scale in the recorded NLL units. Custom
metrics and missing or unsupported values use text without an inferred scale.
Use the linked checks to see how uncertainty and the exact policy rule
affected the decision.

Open **Case changes and resource use** in the brief or full review for
exploratory findings. Follow **Inspect cases in this report** to the technical
appendix to filter outcomes and inspect [group patterns and measurements](../reference/reports.md#investigate-the-observed-change).
The regression test shortlist identifies cases for follow-up. The case
index uses local answer labels and includes IDs and short grouping labels.
Review these before sharing, even when scored answer text is omitted.
Anyone receiving the full package also receives the original evidence.

Unmet checks have suggested follow-up actions, such as resolving missing results,
reviewing uncertainty or investigating candidate behavior. These suggestions do
not change the policy, authorize another run or replace the author's next action.
The brief and full review retain family-specific limits.
The unsigned inventories let you compare bytes against the listed hashes.
They cannot establish signer authority or client acceptance. The delivery
exporter preserves the original inventory and creates a separate inventory
and archive covering the PDFs.

## Verify the package and record a decision<span id="recipient-verification-and-decision"></span>

Open **Verification** (`verification.html`) in the extracted folder and obtain
approved trust inputs independently. Use absolute paths outside the package
for `TRUST_PROFILE` and a new `RESULT_DIR`. Keep private verifier keys
outside the package. A submitted key or historical receipt cannot serve as
an independent trust anchor.

Run the supplied command from the folder containing `brief.html` and
`evidence/`. For judge evidence, also set `VERIFIER_KEY` and
`VERIFIER_IDENTITY`. The command writes `verification.result.json`
and, when issued, `verification.receipt.json` into `RESULT_DIR`.

Only `verify` exit `0` confirms acceptance under your inputs. The owner still decides
whether to release. Exit `7` means verification completed without acceptance.
For example, a comparison can pass integrity checks and still miss a policy
threshold. Read the JSON result and the
[exit codes for your evidence type](../reference/cli.md#exit-and-write-behavior)
before acting. Evidence-set results preserve each component receipt's scope.
The aggregate result adds no new signed attestation.

Retain the original evidence, context, review, new verification result and receipt,
approved input identities and separately recorded owner decision. For full trust
semantics, see [Verify evidence and receipts](evidence-and-verification.md) and
[reports and receipts](../reference/reports.md).

## Separate owner decisions from computed results<span id="structured-decisions-and-generated-facts"></span>

Set `decision_state` to `pending` until the owner records a decision. If no
exclusions or conditions apply, say “None declared” in the relevant field.
The builder rejects empty strings. An explicit exception requires
`exception_rationale`. If the recorded policy is unmet or unavailable,
acceptance and conditional acceptance also require that rationale. The report
displays either as an owner exception and preserves the recorded verdict.

A byline supplies attribution without authenticating authority. The builder
rejects unknown fields, unknown states and attempts to supply verification
status in the context. The report shows all conditions in full.

All package formats share generated result, authentication, quality-requirement
and family-limit facts. Authored interpretation remains separate and may be
incorrect. It cannot override those facts. Missing observation and verification
times remain unavailable. A review date does not establish evidence freshness.

## Authenticate a receipt snapshot

Supply both `--retained-receipt` and
`--receipt-expectations /absolute/independent-inputs.json` in package mode.
Obtain the expectations file independently. Keep it and the referenced policy
outside the submitted evidence. The file accepts up to 64 KiB and exactly
three fields.

| Field | Value |
| --- | --- |
| `format` | `invarlock/report-verification-inputs-v1` |
| `kind` | `runtime`, `captured`, `judge` or `evidence_set`, matching the evidence |
| `expectations` | An object containing the fields for that evidence family |

Native (`runtime`) and captured evidence use the keyword arguments of
`verify_signed_verification_receipt`. Supply `policy_path`,
`expected_pack_signer_fingerprint`, `expected_verifier_identity` and
`expected_verifier_fingerprint`, plus the applicable bindings.

- For native evidence, include `expected_artifact_digests`,
  `expected_schedule_digest` and `expected_runtime_digests`. Include
  `expected_request_digest` for native v2.
- For captured evidence, include `expected_run_digests` and
  `expected_request_digest`.
- For either family, supply `expected_trust_profile_digest` when the receipt
  was issued with a profile. Omitting it requires the absence of a recorded
  profile.

Judge expectations contain `recipient_policy_path`, `expected_verifier_identity`
and `expected_verifier_fingerprint`. The independently supplied policy's canonical
identity must match the authenticated receipt, which must name this exact evidence.
For an evidence set, supply only `recipient_policy_path` in `expectations`.
The verifier rechecks both components and compares the complete stored result.
The independent profiles must supply the verifier signing configuration.
The check adds no signed joint attestation. Keep private keys outside the package.
Relative policy paths resolve from the expectations file's directory.

`verification-snapshot.json` records exact evidence, receipt and independent-input
identities, verifier identity, receipt authentication time and acceptance separately.
The snapshot excludes local policy paths and private keys. Its
`receipt_check_time` is the local check time. The field
`original_verification_time` stays `null`. Historical
acceptance does not establish current signer authorization or evidence freshness.
Changing evidence, policy or expectations requires a new check and package.

With independent expectations, a wrong binding, unauthorized verifier or
corrupt receipt aborts publication with exit `2`. Successful packaging exits
`0` for all three `recipient_verification` states in the JSON output.

| State | Meaning |
| --- | --- |
| `not_performed` | No check was requested. Any attached receipt is unverified. |
| `authenticated_acceptance` | The checked receipt or component result records acceptance. |
| `authenticated_rejection` | The checked receipt or component result records rejection. |

Packaging performs no model inference. A successful package can deliver a
rejection.

## Review the decision and select cases<span id="reading-layers-and-case-selection"></span>

Start with the owner’s decision and next action. Check the scope and
exclusions before acting. The recorded policy result and recipient verification
appear separately. Unsigned evidence carries a warning.
For example, an owner can accept an engineering rehearsal and decline an
application release in the same review. Long decisions and exceptions appear
with the full conditions. The technical appendix separates the owner's scope
and conditions from generated facts and omits the owner's narrative summary.

For a comparison with a resolved change check, compare the interval endpoint
with the policy limit. The distance uses unrounded values. In the hosted example
the lower bound is about −1.444 percentage points and the minimum is −2.
The display reads **Inside limit 0.5562 pp** using the unrounded bound. The interval
includes zero, so the comparison does not establish improvement. Check coverage,
precision and absolute quality requirements separately. The linked result
retains the exact check when a rounded display could hide the difference.

For a proposed release, use the
[context example](https://github.com/invarlock/invarlock/blob/main/examples/client-review/context.example.json)
to document the most consequential failure still possible, who monitors it,
which observation would stop the rollout and how to restore the baseline.
Describe which model, prompt, workload or policy changes reopen the review.
Identify missing operational evidence explicitly. These are owner statements.
The report does not infer a risk rating, authorize rollout or start monitoring.

For complete captured comparisons using literal exact match, the brief can
list lost and gained matches. Packaging compares each output with its retained
reference and checks both match totals against the reported means. Only
overall results with matching totals qualify. Expand a gain or loss count
to see up to 20 case IDs in sorted order, without the prompts or outputs.
A changed match may reflect punctuation alone. This tally does not replay
the policy or authenticate the evidence.

Open **Changed answers** for complete literal comparisons with at least one
gain or loss. Each nonzero count opens up to 20 cases per group, sorted by ID.
The punctuation group contains scored answers that differ only in trailing
Unicode punctuation and share a nonempty stem. All counts use the original
literal scoring rule. The full review keeps the outcome grid for small
comparisons with changes and at most 400 pairs.

By default, this page shows IDs only. Add `--include-scored-answers` to the
package command only when the expected, baseline and candidate text is cleared
for sharing. The page omits all three fields for a case if any exceeds 160
characters. The option changes the HTML and snapshot identity. The accompanying
evidence always contains the original records, so restrict access to the ZIP
regardless of this setting.

Open **Policy check** for all results, starting with unmet or unresolved
requirements. The dot marks the estimated change, the band shows the interval
and the solid line marks the policy limit. When available, the dashed line
marks no change. The margin compares the lower bound with a minimum or the
upper bound with a maximum. In the text-completion example the estimated
NLL increase is about 9.12%. Its upper bound of 9.806% exceeds the 5%
limit by 4.806 percentage points.
Follow the result link to inspect the exact checks.
**Verification** separates the recorded decision from the recipient's check
and explains how to verify with independent inputs.

For each overall captured metric, the engineering review selects the first
record ID in each category in sorted order. It identifies empty categories
and shows outcomes and IDs without repeating the raw inputs or outputs.

| Metric | Categories in the case explanation |
| --- | --- |
| Recorded score | Improved, regressed, unchanged or missing, using the declared direction |
| Normalized NLL | Paired likelihoods or missing, even when both generated answers are absent |
| Other captured metrics | Output changed, unchanged or missing, without inferring quality from a text change |

Counts cover the retained pairs once per metric. Do not add overlapping
slices. Attempts and exclusions outside the retained runs remain unknown.
Other evidence families describe their own paired counts and independent
units. Judge repetitions never add independent cases. Operational observations
remain supplementary and leave the policy requirements unchanged.

## Export a PDF<span id="export-a-portable-pdf-delivery"></span>

Install Node.js, the Playwright package for Node.js and its supported
Chromium locally. Set `browser_module` to the installed Playwright directory.
Pass the original package directory, including `handoff.zip`. An extracted
ZIP alone lacks that file. The same 2 GiB, 4,096-entry and depth limits
now apply to the entire package, including the archive.

```python
from pathlib import Path
from invarlock.engine import export_client_review

export_client_review(
    Path("client-handoff"),
    output=Path("delivery"),
    browser_module=Path("/absolute/node_modules/playwright"),
    paper="A4",  # or Letter
)
```

The source-checkout equivalent is `python examples/client-review/export.py
client-handoff delivery --browser-module /absolute/node_modules/playwright`.
`INVARLOCK_REPORT_BROWSER_EXECUTABLE` optionally selects an approved installed
browser. The exporter validates the package inventory and writes into a fresh
staged directory. A missing browser, stale inventory or interrupted export cannot
publish a completed delivery. It never modifies the source package or evidence.

Deliver `delivery.zip` for the full extracted offline package, or `summary.zip`
for the brief PDF and its inventory only. The summary identifies the withheld
companion evidence and cannot replay it. The exporter requests tagged PDFs and
heading bookmarks from Chromium. Check the reading order in your PDF reader.
Both PDFs show evidence and snapshot identities and omit HTML navigation.
The full PDF includes the review basis when supplied and a test record with
per-result checks and evidence paths. `delivery-inventory.json` covers the final files and
`print-runtime.json` records browser, Node and paper configuration. Neither an
inventory nor its containing archive claims to hash itself.

Renderer identity covers the installed Python sources, templates and contract
resources, not just the package builder. Deterministic HTML, Markdown and ZIP
outputs repeat byte-for-byte with identical renderer, evidence, context, answer display
setting and verification snapshot. A new receipt check changes its recorded local check time.
PDF bytes can vary with browser metadata and timestamps. Retain their exact
hashes and compare extracted content when testing repeat exports.

Review distribution permissions before sharing. Full evidence contains retained
inputs and outputs. Summaries omit those records but can still disclose authored
context and declared model names. The SDK checks supporting files for a private
PEM key marker. Review all files for other sensitive content. Do not
redact signed evidence in place.
An audience-specific summary must say which content was withheld and retain its
companion identity. Keep credentials and private trust-profile paths external.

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
`invarlock/client-review-context-v1`.

| Field | Meaning |
| --- | --- |
| `format`, `title` | Format identifier and client-facing review title |
| `review_date`, `byline` | Date as `YYYY-MM-DD`, and author, role or accountable team |
| `context` | Nonempty list of two-string rows: label and explanation |
| `next_action` | Named follow-up, owner and timing |
| `label` | Optional attribution label; defaults to authored client review |
| `recommendation`, `decision` | Optional owner statements; absent decisions stay explicitly pending |
| `basis` | Optional labeled rationale rows, distinct from recorded measurements |
| `summary` | Optional plain-language summary: up to four labeled rows, each string at most 600 characters |

In `context`, explain the intended use, what changed, why it matters and how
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

Omit `--retained-receipt` when no historical receipt is supplied. Its evidence
reference must match, but packaging does not authenticate the receipt's signature,
authority or claimed result. It remains visibly labeled an unverified attachment.

The output directory must be new and outside the evidence. Symlinks and special
files are rejected. Evidence copies are bounded to 2 GiB, 4,096 entries including
directories and the root, and 16 nested directory levels. A source change during
preparation aborts publication. Individual report flags and case selection cannot
be combined with package mode.

Open `client-handoff/brief.html`. Deliver the directory or its `handoff.zip`:

| File | Purpose |
| --- | --- |
| `brief.html`, `brief.md` | Concise owner decision, recorded result, key values, limits and next action |
| `changes.html` | Changed literal matches, when available, grouped by gain, loss and punctuation |
| `policy.html` | All results, uncertainty intervals, policy limits and links to the original checks |
| `review.html`, `review.md` | Full attributed context and rationale with technical results |
| `technical-report.html`, `.md` | All metric results and exact checks, with owner restrictions shown separately |
| `verification.html`, `.md` | Package-local verification steps and troubleshooting |
| `review-context.json` | Exact supplied commentary bytes |
| `evidence/` | Every original evidence file, copied byte for byte |
| `verification.receipt.json` | Optional unchanged historical receipt |
| `original-file-hashes.json` | SHA-256 identities of copied originals |
| `package-manifest.json` | Generator identity and hashes of delivered files, excluding itself and the ZIP |

The brief preserves full conditions and all blockers; omitted passing results are counted and remain available in the appendix. HTML uses local links and no remote assets.
Print the brief for a short decision record and keep the full review alongside it.
The supported PDF exporter prints evidence and snapshot identities and explicitly requires the companion package for supporting records and replay.

Expand **Results at a glance** for score bars, policy limits and a link from each
displayed result to its checks in the technical appendix. **Decision rationale**
contains the author's interpretation when supplied. **Generated facts** includes
coverage, receipt status, unresolved observations and the digests printed with the brief. Score bars start at zero. Accuracy uses the full 0–100% scale; judge
ratings use their 0–1 rubric and are explicitly not accuracy percentages. Loss
comparisons use the recorded NLL units and label their shared scale. Custom
metrics and missing or unsupported values use text without an inferred scale.
The observed scores and the uncertainty range have different roles: the linked
checks retain the exact rule that produced the recorded decision.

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
Unsigned inventories identify bytes relative to an inventory; they do not establish
signer authority or client acceptance. The delivery exporter creates a separate inventory and archive covering the PDFs; it preserves the original package inventory unchanged.

## Verify the package and record a decision<span id="recipient-verification-and-decision"></span>

Extract the ZIP, open **Verification** (`verification.html`), and obtain approved trust inputs from
an independent source. Keep trust profiles and private verifier keys outside the
package. The guide supplies commands for its evidence family and writes a new
result and receipt to a fresh external directory. A historical receipt or a public
key in a submitted package is not an independent trust anchor.

Only exit `0` confirms acceptance under your inputs. The owner still decides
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

The optional `invarlock/client-review-context-v2` format adds required plain-text
`intended_use`, `excluded_uses`, `decision_conditions` and `decision_state` fields.
Keep the other v1 required fields. Use explicit text such as “None declared” when
no exclusion or condition is supplied; an empty string is rejected. Decision state
is `pending`, `accepted`, `rejected`, `conditional` or `exception`. An exception
requires `exception_rationale`. Acceptance or conditional acceptance alongside an
unmet or unavailable recorded policy also requires that rationale and is displayed
as an owner exception. It never changes a recorded requirement or verdict.

Version 1 inputs remain supported and their original bytes are retained. They are
labelled legacy unstructured commentary: arbitrary decision prose is never parsed
into an approval state. A byline identifies the supplied attribution; it does not
authenticate authority. Unknown fields, states and forged verification fields are
rejected. All conditions remain visible without excerpts, including long inputs.

All package formats share generated result, authentication, quality-requirement
and family-limit facts. Authored interpretation remains separate and may be
incorrect; it cannot override those facts. Missing observation and verification
times remain unavailable. A review date does not establish evidence freshness.

## Authenticate a receipt snapshot

Add `--receipt-expectations /absolute/independent-inputs.json` to package mode to
check the attached receipt. The closed JSON object has `format` equal to
`invarlock/report-verification-inputs-v1`, `kind` equal to `runtime`, `captured`,
`judge` or `evidence_set`, and an `expectations` object. Obtain this file through
an independent trusted channel; never populate it by trusting the submission.

For native (`runtime`) and captured evidence, expectations are the keyword
arguments of `verify_signed_verification_receipt`: `policy_path`,
`expected_pack_signer_fingerprint`, `expected_verifier_identity` and
`expected_verifier_fingerprint`, plus family bindings. Native requires
`expected_artifact_digests`, `expected_schedule_digest` and
`expected_runtime_digests`; captured requires `expected_run_digests` and
`expected_request_digest`. Supply `expected_request_digest` for native v2 and
`expected_trust_profile_digest` when the receipt was issued with a profile.
Omitting the latter expects no recorded profile, rather than disabling checking.

Judge expectations contain `recipient_policy_path`, `expected_verifier_identity`
and `expected_verifier_fingerprint`. The independently supplied policy's canonical
identity must match the authenticated receipt, which must name this exact evidence.
Combined expectations contain `recipient_policy_path`; the existing combined
verifier freshly rechecks both components and compares the complete stored result.
Its independent profiles must provide the existing verifier signing configuration.
This is not a new signed joint attestation. Keep private keys outside the package.
Relative policy paths resolve from the expectations file's directory.

`verification-snapshot.json` records exact evidence, receipt and independent-input
identities, verifier identity, receipt authentication time and acceptance separately.
The snapshot excludes local policy paths and private keys. The original verification
time remains unavailable where the receipt contract has no timestamp. Historical
acceptance does not establish current signer authorization or evidence freshness.
Changing evidence, policy or expectations requires a new check and package.

An authentic rejection is rendered as a rejection. A wrong binding, unauthorized
verifier or corrupt receipt aborts publication with exit 2. Successful rendering
still exits 0 for both accepted and rejected snapshots; use `recipient_verification`
in the JSON output to distinguish them. Without expectations, a supplied receipt
remains an unverified attachment. Invalid evidence is rejected rather than given
an apparently valid report. This workflow performs no model inference.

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
That leaves about 0.556 percentage points inside the limit. The interval
includes zero, so the comparison does not establish improvement. Check coverage,
precision and absolute quality requirements separately. The linked result
retains the exact check when a rounded display could hide the difference.

For a proposed release, use the
[structured example](https://github.com/invarlock/invarlock/blob/main/examples/client-review/context-v2.example.json)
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
upper bound with a maximum. For example, a loss increase of 9.12% with an
upper bound of 9.806% exceeds a 5% limit by 4.806 percentage points.
Follow the result link to inspect the exact checks.
**Verification** separates the recorded decision from the recipient's check
and explains how to verify with independent inputs.

The engineering review includes captured-case explanations selected by stable ID:
one improved, regressed, unchanged and missing example per overall metric when
per-case scores are retained. Likelihood comparisons count paired likelihoods
and missing records. They do not treat two absent generated answers as an
unchanged output. Other comparisons show changed, unchanged and missing
outputs without scoring again or inferring quality. Counts cover the retained
paired run. They are not added across
overlapping slices. Examples show scoring outcomes and record IDs without repeating
raw inputs or outputs. Missing categories are stated explicitly. Attempted and
excluded totals outside the retained runs remain unknown. Other evidence families
retain their own paired-count and independent-unit explanations and case detail
where supported; judge repetitions are never counted as additional independent
cases. Authenticated operational observations remain supplementary and do not
change the policy requirements.

## Export a PDF<span id="export-a-portable-pdf-delivery"></span>

Install Playwright and its supported Chromium locally, then use the public API:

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
PDF bytes can vary with browser metadata and timestamps: retain their exact hashes
and compare extracted content when testing repeat exports. No byte reproducibility
claim is made for PDFs across environments.

Review distribution permissions before sharing. Full evidence contains retained
inputs and outputs; summaries omit those records but can still disclose authored
context and declared model names. Private PEM key attachments are rejected, but
this is not a general secret detector. Do not redact signed evidence in place.
An audience-specific summary must say which content was withheld and retain its
companion identity. Keep credentials and private trust-profile paths external.

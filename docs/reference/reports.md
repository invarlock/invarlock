# Reports and receipts

> **Reference**
>
> **Surface:** Runtime reports, canonical comparisons, verification results,
> signed receipts and summaries.
>
> **Stability:** Machine formats are versioned. Console text and HTML layout
> can change.
>
> **Use this page when:** Parsing a verdict, validating a receipt or checking
> which statements a signature covers.

Keep the provider's observations, the evaluator's comparison and the
verifier's decision distinct. A summary helps readers inspect those records.

Start with the evidence family. `invarlock report` produces a presentation
and a rendering result. `invarlock verify` uses independent expectations
to decide whether the recipient can accept the evidence.

| Evidence family | Recorded comparison | Successful `report --json` format | What rendering checks |
| --- | --- | --- | --- |
| Native deterministic | [Canonical comparison report](#canonical-comparison-report) | `invarlock/evidence-report-v2` | Signed inventory, report bindings and consistency |
| Captured comparison | [Metrics and slices](evaluation-records.md#policy-and-identity) | `invarlock/evidence-report-v2` | Inventory, bindings, consistency and embedded signature when signed |
| Judge, including native and captured judge requests | [Judge analysis](judge-measurements.md#statistical-scope) | `invarlock/judge-evidence-report-v1` | Offline measurement and analysis replay, with signature presence shown separately |
| Combined | [Both component decisions](evidence-sets.md) | `invarlock/evidence-set-report-v1` | Component rendering checks, index pins and shared inputs |

For a [workflow review](../user-guide/workflow-review.md#hand-off-the-review),
`report` requires the recipient's `--trust-profile` and verifies the signed
review before rendering. Its JSON output is an `invarlock/workflow-profile-v1`
or `invarlock/workflow-profile-v2`. Read each workflow's coverage, policy
result and critical cases separately. A verified profile can show a
regression while the owner's decision is still pending. Use `verify` to
issue a signed verifier receipt.

The native runtime sections below cover exact match, normalized NLL and
deterministic extensions. Judge evidence has its own analysis contract,
including when native models produced the answers.

## Read the first screen

Run `invarlock report evidence/` or follow the
[three-command example](cli.md#try-a-local-comparison) with the installed CLI.
Start with the recorded policy result. Compare the observed bound with the
requirement and check whether an independent minimum score also applies.
**Candidate** is the side called `subject` in evidence files and CLI flags.
The suggested next check and exploratory findings do not change the policy.

**Unsigned local evidence** means the report can be inspected locally.
Recipient verification requires new signed evidence from the original
inputs, in a fresh directory. For combined evidence, every component
must be signed. A signature alone grants no release approval.

## Report appearance

The client brief pairs the policy outcome with the owner's decision and
verification status. Expand **Results at a glance** for the change range,
requirements and links to the recorded checks. For complete captured
exact-match comparisons, the brief shows matches lost and gained when both
totals agree with the reported scores. The HTML brief lists up to 20 case IDs
per group in sorted order. The Markdown brief shows the counts only.

The full review and technical report put findings before detailed context,
with required findings first. Each result keeps its original number and
supporting record. Counts name the unit, so readers can distinguish usable
pairs from complete independent units.

When a change check has a resolved outcome and the values can be distinguished
at display precision, the report shows the relevant endpoint, threshold and
distance to the limit. The compact chart uses a separate linear scale for each
result. The point is the observed change, the solid bar is the interval and the
vertical markers locate the limit and, where defined, no change. Read the
numbers when markers overlap. For loss ratios, 1.05 means a 5% increase in
loss. The distance between percentage changes is in percentage points (pp).
A loss ratio of `1.0004` means the candidate loss increased by 0.04%.
Reports keep extra digits when rounding would turn a ratio into `1`
or make two different loss values look equal. This also applies to
the separate perplexity comparison when available. Only the loss
ratio enters the change check.

Score labels and interval endpoints use extra digits when rounding
would hide a difference or make a score look equal to its limit.
For example, 49,999 matches out of 50,000 appear as `99.998%`.
For recorded scores, case counts and individual outcomes use the same
floating-point precision as the comparison. If two distinct integers
round to the same score, the report explains the tie.

A margin describes only that bound check. An unresolved check, unavailable
threshold or ambiguous rounding leaves the detailed checks as the reference.

If conversion to percentages would make distinct values look equal,
the report keeps the original scale. For example, 7 matches in 10
give an accuracy of `0.7`. A minimum of `0.7000000000000001` is higher,
even though both convert to `70%` in floating-point arithmetic. The
runtime report shows both accuracy checks as fractions in this case.
A captured binary result uses score units throughout that result.
The policy always compares the recorded values.

The paper lockup retains InvarLock's bracket-and-signal geometry with a single
ink stroke and live-text name. It omits the app icon's tile, translucent overlays
and small center dot. The report uses no remote fonts or images.

This structure draws on the intended-use and evaluation context in
[Model Cards for Model Reporting](https://research.google/pubs/model-cards-for-model-reporting/)
and [SageMaker Model Cards](https://docs.aws.amazon.com/sagemaker/latest/dg/model-cards.html).
[Promptfoo's exports](https://www.promptfoo.dev/docs/configuration/outputs/) also
separate stakeholder reports from full evaluation data. InvarLock applies these
patterns to a specific baseline-to-subject change, with recorded requirements,
supporting file locations and separate recipient verification.

[LangSmith experiment comparisons](https://docs.langchain.com/langsmith/compare-experiment-results)
show why a net score can hide losses on individual cases. Where retained scores
permit, review gains and losses separately. For deployment decisions, the
[NIST AI RMF Measure guidance](https://airc.nist.gov/airmf-resources/playbook/measure/)
and [Manage guidance](https://airc.nist.gov/airmf-resources/playbook/manage/)
inform the prompts for accountable decisions, remaining risks and monitoring.
These prompts are voluntary and do not establish compliance.

For non-specialist readers, client briefs also draw on
[Anthropic's summary-to-system-card structure](https://www.anthropic.com/transparency),
[Braintrust's behavioral explanations of comparison results](https://www.braintrust.dev/foundations/how-to-analyze-your-eval-results),
and [Promptfoo's findings-to-actions structure](https://www.promptfoo.dev/docs/enterprise/remediation-reports/).
The optional **Decision rationale** explains the practical meaning of the result
and remaining risks. Generated results, verification state and blockers precede
lengthy commentary. The full review includes the test record. The technical
appendix puts unresolved checks first and retains the detailed methods.
Test comprehension with the intended readers.

## Release review<span id="reading-a-report-for-a-release-review"></span>

Start with the **Recorded policy result** and **What was checked**. A passing
result alone establishes neither recipient acceptance nor release approval.
Use **Decision context** to identify the compared artifacts and recorded changes.
When there is no authored review, the report marks missing business context,
decision owner and recommendation as not supplied.

A client handover supplies that context as separately attributed commentary.
The shared presentation view can include an `AuthoredReview` with a label,
author, context, recommendation, decision, rationale and next action. It appears in both
HTML and Markdown without changing the technical result, evidence or receipt.
Use `invarlock report evidence/ --review-context context.json --package handoff` to supply
the versioned context and generate a decision brief, full review, technical
appendix, policy page and verification guide. A complete literal comparison
with gains or losses also includes **Changed answers**. See
[client review packages](../user-guide/client-handoff.md).
This workflow does not change signed evidence or act as an approval system.

The [worked reviews](https://github.com/invarlock/invarlock/blob/main/examples/client-review/README.md)
show how a release manager records a decision, its scope and the next action.
Evidence-only reports can leave the decision pending.

For a single metric, read the baseline, candidate and change together. Compare
the relevant end of the interval with the policy limit. In a standalone HTML
report, expand **Comparison summary** when the explanation is collapsed.
In a client package, open **Policy check** to review the limits and follow
the links to individual checks. **Full review** opens the test record for
unresolved findings and includes it in print.

Interpret an adverse result using the method that produced it.

| Family | When uncertainty reaches past the allowed change |
| --- | --- |
| Native deterministic | A failing interval endpoint gives `fail`. Count, width or side accuracy can also fail the comparison. |
| Captured | With complete results and enough pairs, a failing endpoint gives `regression` even if the interval also exceeds its width limit. Subject limits apply to the observed mean. |
| Judge | Check coverage, unit count and precision first. A gate gives `regression` only when its entire interval is strictly beyond the allowed limit. An interval spanning the limit is inconclusive. |

A policy rejection alone cannot establish a deterioration larger than the
allowance. An advisory judge result cannot satisfy a required gate.

A multi-metric opening summarizes all scopes and explains an adverse or
unresolved result without ranking unlike metrics by their numeric values.
Combined evidence reports name both required component outcomes. Advisory
judge reports identify their advisory role in the title and at the start of
the explanation. Browser-tab titles include the recorded outcome.

**Findings to review** lists a metric and scope once if its recorded decision
is anything other than `pass` or if any check failed or remains unresolved.
Required results appear first, followed by advisory results. Their original
result numbers link to the checks. When retained cases are available, follow
the case link to the relevant losses, missing results, slice or full group.
These scopes can overlap. Repeated answers and other exploratory observations
help explain a result without creating additional policy findings.

**Scope and limitations** and **Next decision** remain visible before the
detailed statistics.

Each finding also supplies a **Suggested follow-up** tied to its unresolved
checks. Missing results, insufficient independent evidence, a wide range and
unmet score requirements lead to different actions. This generated guidance
neither changes acceptance requirements nor authorizes further execution.

The opening also gives a **Review action** appropriate to the recorded result.
The report generates this guidance independently of the owner's recommendation.
The **Change context** preview quotes a retained comparison note and identifies
additional notes below. Missing context does not count as an observed change.
Outcome counts refer to metric and scope results. An unavailable outcome uses a
neutral treatment, and absent limitations or check details are explicitly labeled.
When an authored review is supplied, its **Owner recommendation**, **Owner decision**,
**Review rationale** and **Decision follow-up** replace the generic business-context
placeholders and next-decision guidance. Their attribution stays visible in print.

Each metric's **Supporting record** gives a path relative to the evidence root
and a JSON pointer after `#`. An empty pointer identifies the whole JSON object.
Captured metric pointers retain original array positions even when the display
puts failures first. Combined reports prefix the component's actual member path.
Use these references to locate the recorded result. Authentication requires
a separate check.

**What was checked** lists the operations performed by reporting. See
[rendering and recipient acceptance](#report-rendering-and-recipient-acceptance)
for the limits of those checks. For example, the captured renderer rejects
a recorded pass that contradicts a displayed requirement. This consistency
check does not replay the full policy.

Use **What was compared** to confirm the baseline, subject, task and recorded
configuration change. The report distinguishes model-artifact identity from a
hosted service's reported identity, and native execution from imported records.
Use the retained fields for complete configuration comparisons.

Read the units in **Results and requirements**. Exact-match values are
accuracies. NLL values are nats per UTF-8 byte with a subject-to-baseline
ratio. Judge values are normalized rubric scores. Keep judge case counts,
repeated ratings and independent units distinct. Check the interval and all
configured requirements alongside the point estimate.

| Reader | Use the report to | Keep with the handoff |
| --- | --- | --- |
| Evaluation engineer | Identify the changed inputs, affected metrics, missing results and unmet checks. | Original evidence, capture configuration and the example's reproduction commands. |
| Customer or internal reviewer | Check the comparison against the expected candidate and agreed requirements. | Independently approved verification inputs and the resulting signed receipt. |
| Release owner | See which requirements passed, failed or remain unresolved. | The intended workload, rationale for the thresholds and the organization's release decision. |
| Integration partner | Connect the compared model artifact to the package being delivered. | The ModelKit mapping, recipient-owned artifact and package expectations, and the separate delivery-check result. |

A policy can correctly pass a comparison whose absolute quality is unsuitable
for an application. Confirm that the declared requirements cover that workload,
including an absolute quality minimum when needed. Record the rationale for
those requirements with the release decision.

Use **Cases and resource use** to [investigate the observed change](#investigate-the-observed-change).
Use **Evidence details** for retained identities and exact values. Judge reports
can show selected retained text with `report --case-id`. The source records
remain in the evidence bundle.

Metric and scope headings use readable labels for identifier-style names, such
as `grounded_qa-judge-quality` becoming **Grounded QA judge quality**. If two
metrics or two slices would get the same label, captured comparison reports
use their recorded names. For example, `west_coast` and `west-coast` stay
distinct in the summary and results. For formatted labels, see **Recorded
metric and scope identifiers** for the original names. Formatting leaves
grouping, verification inputs and JUnit identifiers unchanged.

### Client review packages<span id="deliver-a-complete-review-package"></span>

An **original technical report** and its evidence remain unchanged when shared.
A **client review package** also includes the interpretation, intended use,
change rationale, known limitations and the owner's recommendation or an explicit
statement that these were not supplied. Label authored commentary separately
from signed evidence, and keep the independent verification receipt and any
organizational approval as distinct records. A rendered report alone does not
contain these additional decisions.

Keep the explanation in the downloaded and printed package. HTML and Markdown
preserve the review context. Print styles expose collapsed explanations and
all metric tabs. Open raw evidence details before printing to include
them in the printout. Original
evidence files, hashes and signatures are unaffected by rendering. Generating a
new presentation does not replace a historical canonical download.

Print layouts place the result and review action together, then let assurance
checks flow below. Running page numbers help keep longer copies in order.
Identity labels stay with their values, and keyboard focus outlines are omitted
from paper. The browser tests exercise Chromium on A4 and US Letter. Other
print engines may handle pagination differently.

The accessibility checks draw on W3C guidance for
[reflow](https://www.w3.org/WAI/WCAG22/Understanding/reflow.html),
[contrast](https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html),
[text spacing](https://www.w3.org/WAI/WCAG22/Understanding/text-spacing.html) and
[keyboard tabs](https://www.w3.org/WAI/ARIA/apg/patterns/tabs/).
They exercise narrow layouts, explicit status words, local navigation and text
equivalents for interval graphics. They do not establish full accessibility
conformance or substitute for assistive-technology testing with users.

## Where the interval comes from

**How this interval was calculated** explains the retained method and sample
structure beside the chart. The marker is the observed comparison. The bar spans
the recorded interval. A lower-bound requirement tests the left endpoint against
the minimum, while an upper-bound requirement tests the right endpoint against
the maximum. Other configured checks, such as completeness, sample count and
precision, still apply.

**Paired binary outcomes** use the Newcombe hybrid score method for a
nominal 95% interval on the accuracy difference. This includes exact match
and the captured binary metrics `normalized_match`, `numeric_tolerance` and
`json_exact`. Native exact-match reports also show all four paired outcome
counts. A change from 70% to 72% is a gain of two percentage points. The
confidence level describes the method. It gives no probability that an
individual answer is correct.

**NLL and other resampled scores** use paired percentile intervals.
Baseline and subject records are resampled together. Native NLL and
deterministic extensions use 2,048 replicates. Captured NLL, `token_f1`,
`json_fields` and recorded scores also use 2,048, including recorded scores
that happen to be binary. The endpoints describe the central 95% of the
resampled ratios or changes on that schedule. They do not establish
population uncertainty.

**Judge scores** average repeated ratings within cases, then cases within
declared independent units. Each unit receives equal weight. Two-sided
Hoeffding bounds use the rating range and independent-unit count. The report
shows the error budget and allocation across the declared comparison family.
More repetitions add no independent units. Read changes in normalized rubric
score points.

None of these methods establishes that the selected cases represent
production traffic. Rely on the recorded decision and exact checks. Rounded
chart values can obscure a boundary.

## Runtime-side report

The baseline and subject each have a runtime report with format
`invarlock/runtime-side-report-v1`.

```json
{
  "format": "invarlock/runtime-side-report-v1",
  "provider": "hf_transformers",
  "artifact_identity_sha256": "...",
  "scoring_observation_sha256": "...",
  "schedule_sha256": "...",
  "record_count": 20
}
```

It binds one side to its artifact identity, scoring observation, provider, and
schedule. Detailed settings and runtime identity remain in the provider
receipt, observation, artifact identity, and runtime manifest. The verifier
reconstructs the runtime-side object exactly.

## Canonical comparison report

Native exact-match/NLL and deterministic-extension evaluations write
`reports/evaluation.report.json` as an
`invarlock/comparison-report-v3` object. Verification reconstructs this
report from the recorded observations and checks each field.

| Field | Interpretation |
| --- | --- |
| `format`, `comparison_id`, `metric`, `record_count` | Version, identity, scoring method and number of pairs |
| `baseline.mean_score`, `subject.mean_score` | Mean of each side's record scores |
| `comparison`, `uncertainty` | Point estimate, change limit and interval in metric-specific units |
| `paired_binary` | Exact-match outcome counts and paired statistics |
| `derived_measurements` | NLL perplexity interpretation or reason it is unavailable |
| `scorer_extension`, `scorer_replay` | Authorized extension and per-side replay bindings |
| `policy_digest` | Identity of the comparison policy |
| `sample_qualification` | Count and interval-width checks when configured together |
| `side_accuracy` | Both exact-match accuracy checks when a minimum is configured |
| `verdict` | `pass` or `fail` across all applicable checks |

This example has 20 pairs, a five-point gain and a lower bound just above
the −15 point minimum. It includes count and width checks without a side
accuracy floor.

```json
{
  "baseline": {"mean_score": 0.75},
  "comparison": {
    "kind": "exact_match_delta_pp",
    "minimum": -15.0,
    "value": 5.0
  },
  "comparison_id": "cmp-example",
  "format": "invarlock/comparison-report-v3",
  "metric": "exact_match",
  "policy_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
  "record_count": 20,
  "subject": {"mean_score": 0.8},
  "paired_binary": {
    "baseline_pass_subject_fail": 1,
    "baseline_fail_subject_pass": 2,
    "both_pass": 14,
    "both_fail": 3,
    "discordant_pairs": 3,
    "mcnemar_exact_two_sided_p_value": 1.0,
    "effect_size_pp": 5.0,
    "effect_size_confidence_interval": {
      "method": "newcombe_hybrid_score_paired_v2",
      "confidence_level": 0.95,
      "lower_pp": -14.975805254302834,
      "upper_pp": 24.866848542801065
    }
  },
  "sample_qualification": {
    "record_count": {"minimum": 20, "observed": 20, "passed": true},
    "interval_width": {
      "maximum": 50.0,
      "observed": 39.8426537971039,
      "unit": "percentage_points",
      "passed": true
    },
    "passed": true
  },
  "uncertainty": {
    "interval_mass": 0.95,
    "lower": -14.975805254302834,
    "method": "newcombe_hybrid_score_paired_v2",
    "scope": "paired_binary_outcomes",
    "upper": 24.866848542801065
  },
  "verdict": "pass"
}
```

The identity and thresholds are illustrative. Verification reconstructs the
whole object and requires canonical equality. It checks the stored means,
point comparison, interval bounds, threshold and verdict.

### Exact match

```json
{
  "kind": "exact_match_delta_pp",
  "value": 1.5,
  "minimum": -2.0
}
```

Compute `value` as
`math.fsum(s - b for b, s in pairs) / record_count * 100.0`, where each
pair holds the baseline and subject scores in that order. The metric-bound
check passes when
`uncertainty.lower >= comparison.minimum`, where `minimum` comes from
`resolved_policy.metrics.exact_match.delta_min_pp`. If sample qualification is
present, its count and width checks must also pass. If side-accuracy
qualification is present, both side means must meet its minimum. The final
verdict is the conjunction of all applicable checks.

For this metric, baseline and subject `mean_score` are literal exact-match
accuracies between `0` and `1`. Comparison and interval bounds are percentage
points between `-100` and `100`.

`paired_binary` reports baseline-pass to subject-fail regressions,
baseline-fail to subject-pass improvements, both-pass and both-fail counts, the
number of discordant pairs, and the exact two-sided McNemar probability. Its
effect size is the same subject-minus-baseline percentage-point delta. The
continuity-corrected paired Newcombe hybrid-score 95% interval is repeated as
the canonical `uncertainty` object. The policy uses its lower bound for
the accuracy change check.

The exact two-sided McNemar p-value is positive. A very small value can
round to `0.0` in the report. For example, if all 1,076 discordant pairs
favor the same side, the probability is `2^(-1075)`, which rounds to zero
in binary64. The same value occurs for gains and losses. Check the counts
for direction. The p-value does not control the verdict.

Sum the paired differences, divide by the record count, then multiply
by `100.0`, in that order. Computing the same mathematical delta by subtracting
separately rounded side means can produce different floating-point bytes.
See [exact replay arithmetic](../assurance/decision-semantics.md) for the contract.

### Sample and precision qualification

Sample qualification is optional. When enabled, supply
`minimum_record_count` (an integer from 1 through 10,000) and the
corresponding width limit together.

| Metric | Width field | Allowed width limit |
| --- | --- | --- |
| Exact match or authorized scorer extension | `maximum_interval_width_pp` | Positive, at most 200 percentage points |
| Normalized NLL | `maximum_interval_width_ratio` | Positive, in ratio units |

The observed width is `uncertainty.upper - uncertainty.lower`.
With sample qualification enabled, the complete pass condition is

```text
metric bound passes
and observed record count >= minimum record count
and observed interval width <= maximum interval width
and both side means meet minimum_side_accuracy if configured
```

The report therefore distinguishes a metric rejection from insufficient count
or precision without allowing a favorable point value to bypass either gate.

### Side-accuracy qualification

An exact-match policy may independently set `minimum_side_accuracy` from `0`
through `1`. A v3 report then includes `side_accuracy` with the configured
minimum, each side's observed exact-match mean and pass result, and a combined
`passed` result. Both sides must meet the inclusive floor. This check is
independent of the coupled sample controls, and the final verdict also requires
it to pass.

### Normalized NLL per UTF-8 byte

```json
{
  "kind": "normalized_nll_ratio",
  "value": 0.98,
  "maximum": 1.05
}
```

Each side's `mean_score` is the arithmetic mean of verifier-derived per-record
teacher-forced expected-continuation
`-logprob_sum / utf8_byte_count`. The baseline mean must be positive and
`value = subject_mean / baseline_mean`. The metric-bound check passes when
`uncertainty.upper <= comparison.maximum`, where `maximum` comes from
`resolved_policy.metrics.normalized_nll_per_utf8_byte.ratio_max`.

Each record gets equal weight, even when continuation lengths differ.
The ratio measures the change in expected-continuation likelihood under
the authenticated inputs and runtime. It cannot establish general model quality.

### Derived perplexity ratio<span id="derived-perplexity-interpretation"></span>

```json
{
  "perplexity_ratio": {
    "status": "available",
    "basis": "authenticated_target_likelihood",
    "method": "target_token_weighted_perplexity_ratio_v1",
    "tokenizer_metadata_sha256": "...",
    "target_token_count": 4096,
    "baseline_perplexity": 12.3,
    "subject_perplexity": 12.6,
    "ratio": 1.0243902439
  }
}
```

Native normalized NLL always includes `derived_measurements.perplexity_ratio`.
The object above illustrates the available form. Both artifacts must bind
the same tokenizer metadata. Within each pair the target-token counts
must be positive and equal. Counts can differ across records.

For each side let `t = -math.fsum(logprob_sums) / total_target_tokens`.
The side perplexity is `exp(t)` and the ratio is
`exp(subject_t - baseline_t)`. This weights target tokens equally. The
NLL policy gives each record equal weight and normalizes by UTF-8 bytes.

Different tokenizers, missing or unequal target-token counts, or a result
outside the positive finite range give `status: unavailable` and a reason.
The derived ratio has no policy threshold, interval or verdict authority.

### Paired resampling for normalized NLL<span id="normalized-nll-paired-resampling-interval"></span>

The native NLL report records a paired resampling interval in `uncertainty`.

```json
{
  "method": "paired_percentile_bootstrap_sha256_v1",
  "scope": "authenticated_schedule",
  "interval_mass": 0.95,
  "replicates": 2048,
  "lower": 0.98,
  "upper": 1.04
}
```

Index draws are derived from SHA-256 of the authenticated schedule digest,
replicate number, and draw number. Baseline and subject scores at each selected
schedule position are resampled together. The verifier computes the ratio
for 2,048 replicates. The `lower` and `upper` endpoints are the linearly
interpolated 2.5th and 97.5th percentiles. A one-record schedule yields a
point interval directly.

The baseline mean must stay positive in every replicate. A zero denominator
stops the comparison. The verifier never drops that replicate or redraws it.
The `authenticated_schedule` scope describes stability on the fixed schedule
only.

### Authorized deterministic scorer extension

An extension reports the change in percentage points.

```json
{
  "kind": "scorer_extension_delta_pp",
  "value": 2.5,
  "minimum": -1.0
}
```

For each side, an explicitly authorized deterministic scorer replays exactly
the authenticated expected output, output text, and output digest for every
record and returns one higher-is-better value in `[0, 1]`. The engine owns the
arithmetic mean and computes
`value = math.fsum(s - b for b, s in pairs) / record_count * 100.0`. It
then applies the same fixed
2,048-replicate paired schedule-resampling method to the paired record values.
The metric-bound check passes only when
`uncertainty.lower >= comparison.minimum`, where
`minimum` comes from `resolved_policy.metrics.scorer_extension.delta_min_pp`.

`scorer_extension` records the bound scorer ID, version, descriptor digest,
and configuration digest. `scorer_replay` binds the per-side deterministic
replay results. Verification requires the caller to authorize the same scorer
in a `ScorerExtensionRegistry`, runs it twice, and reconstructs the complete
report. A stored scorer result is never accepted as an aggregate assertion.

The scorer-extension v1 contract supports deterministic text replay. Core ships
`invarlock.normalized_match`, `invarlock.numeric_tolerance`,
`invarlock.json_fields`, `invarlock.json_exact` and `invarlock.token_f1`.
The CLI can use these without installed-scorer authorization. SDK callers supply a
`ScorerExtensionRegistry(allow_installed=False)`. Other implementations, such as
a separately supplied VQA normalization scorer, require explicit authorization.
SQL or code execution, model-based semantic similarity,
network services or externally assigned ratings, and LLM judges are outside scorer-extension
acceptance replay. The built-in `judge` scorer replays its bounded measurement
contract and, for native run/import evidence, its retained runtime capture. Its
report shows both evaluated model identities, runtime settings and digests,
judge model and configuration, rubric, counts and uncertainty. Native
supplementary observations cannot decide policy. A separate captured policy
may explicitly score attributed ratings as a `recorded` metric. That path
provides no replay of the judge calls.

## Supplementary diagnostics and review

Optional NumPy diagnostics can be published as authenticated observations.
Verification checks their retained bytes and bindings without making them
verdict inputs. An RMT observation keeps its numerical method identifier. The
explicit `column_standardized_smaller_gram_eigh` method additionally reports
`gram_dimension`, `gram_matrix_bytes` and `minimum_upper_edge_distance` inside
its payload. The distance is descriptive. It supplies neither an error
bound nor a significance level. See [diagnostics](../user-guide/diagnostics.md#bound-the-covariance-allocation).

The [exact-match sensitivity helper](../assurance/decision-semantics.md#explore-hypothetical-exact-match-edits)
returns a separate Python advisory. It is not a comparison-report field or a
signed verification result. Preserve the recorded verdict and interpret its
hypothetical edits and search limits separately.

The standalone [score contribution recipe](evaluation-records.md#explain-an-additive-score-change)
produces a separate explanation of an additive total. It is not emitted by
`invarlock report` or added to a signed comparison. Validate source completeness,
unit weights and score-versus-percentage-point units before using it. The
residual measures a gap from a supplied total. It cannot establish numerical
error or causality.

## Verification result

For native deterministic comparisons, `invarlock verify --json` returns
`invarlock/evidence-pack-verify-v1`. Read the verification fields together.

| Field | Meaning |
| --- | --- |
| `ok` | Integrity passed and the replayed policy verdict is not `fail` |
| `integrity_ok` | Structural, signature, digest, cross-binding, and semantic replay passed |
| `reports_verified` | The canonical report, including interval and verdict, matched verifier replay |
| `verification_scope` | `paired_comparison` only after successful complete replay |
| `assurance_status` | `verified` or `not_verified` |
| `policy_verdict` | `pass`, `fail`, or unavailable when replay could not complete |
| `observations` | Authenticated observation IDs, kinds, scopes and content digests, excluded from the verdict |
| `authenticity` | `pinned` when the evidence signer matches the independent signer anchor, otherwise `mismatch` |
| `anchors` | Policy path/digest, artifact and schedule digests, runtime digests, and signer fingerprint supplied by the caller |
| `warnings`, `errors` | Closed diagnostic arrays |

The high-level transaction adds `signed_receipt`, `verifier_identity`, and
`verifier_fingerprint`. Profile-based verification also adds
`trust_profile_digest`. Use stdout within the process and the separately
signed receipt to transfer the verifier's assertion.

On GitHub Actions, `verify` can also append a job summary for captured,
judge and combined evidence. It separates integrity, replay, policy and
acceptance. When the rendered evidence identity and decision match the
verified result, the summary can show details for up to six results and
point to the local report for the rest. A missing or unwritable summary
does not change the verification status or receipt.

Captured verification emits `invarlock/evidence-pack-verify-v2` with
`kind: captured`, `ok`, `integrity_ok`, `policy_verdict`, `decision`,
`replay_status`, `signed_receipt`, `pack_manifest_digest`, and `metric_summaries`.
A completed `regression` or `insufficient_evidence` decision has
`policy_verdict: fail`, `integrity_ok: true`, and `ok: false` (exit `7`).
A local work-budget refusal or unsupported scoring environment stops
verification with exit `2` and no new receipt. It leaves integrity undecided.

Do not infer acceptance from `integrity_ok` alone. Native deterministic acceptance
requires `assurance_status: verified`. Captured acceptance requires
`replay_status: completed`. Both require status `0`, `ok: true`,
`integrity_ok: true`, exact anchors, and a valid receipt when the result crosses
a process boundary.

## Signed verification receipt

Native and captured deterministic receipts contain a `statement` and a
`signature`. The statement format determines the required anchors.

| Statement format | Evidence family | Request anchor |
| --- | --- | --- |
| `invarlock/evidence-verification-receipt-v1` | Native deterministic | Absent |
| `invarlock/evidence-verification-receipt-v2` | Native deterministic | Required, including for `llama_cpp` or `vllm_offline` on either side |
| `invarlock/evidence-verification-receipt-v3` | Captured | Required alongside both complete-run digests |

The following example shows the statement inside a native v1 receipt.
Digest values are abbreviated.

```json
{
  "format": "invarlock/evidence-verification-receipt-v1",
  "pack_manifest_digest": "sha256:...",
  "anchors": {
    "policy_digest": "sha256:...",
    "artifact_digests": {
      "baseline": "sha256:...",
      "subject": "sha256:..."
    },
    "schedule_digest": "sha256:...",
    "runtime_digests": {
      "baseline": "sha256:...",
      "subject": "sha256:..."
    },
    "pack_signer_fingerprint": "sha256:..."
  },
  "verifier": {
    "identity": "release-verifier",
    "signing_key_fingerprint": "sha256:...",
    "trust_profile_digest": "sha256:..."
  },
  "verdict": {
    "ok": true,
    "integrity_ok": true,
    "policy_verdict": "pass",
    "verification_status": 0
  }
}
```

The signature envelope is
`invarlock/evidence-verification-receipt-signature-v1`. It uses Ed25519, embeds
the verifier public key in PEM form, and signs canonical statement bytes. The
embedded key supplies verification material. Obtain trust independently.
A native receipt reader must supply the expected verifier identity and
fingerprint, pack, policy,
artifact digests, schedule digest, runtime digests, and expected evidence
signer. For profile-based verification, it must also supply the expected
canonical trust-profile digest. Explicit-option receipts record `null` for that
field.

A receipt is written for a completed policy or integrity rejection when the
transaction can form a safe statement, then the command exits nonzero. A
successful receipt is internally consistent only when `ok` and `integrity_ok`
are true, `policy_verdict` is not `fail`, and `verification_status` is zero.

Downstream readers use
`invarlock.engine.verify_signed_verification_receipt`. The stable API returns a
`ReceiptVerification`. Its `ok` authenticates the receipt, including an authentic
rejection. Also require `statement["verdict"]["ok"]` to be true for acceptance.

Captured packs use only `invarlock/evidence-verification-receipt-v3`. Its
`verification_scope: captured_comparison` cannot authorize native acceptance or
deployment. Anchors bind the expected complete baseline/subject runs, policy,
normalized request and signer. The `pack_manifest_digest` identifies the manifest
actually examined, even if it differs from those expectations. `replay_status`
is `not_started`, `failed`, or `completed`. `scoring_assurance` is an ordered
array of `{name, slice, kind, scoring_assurance}` entries with each assurance
`recomputed` or `recorded`, populated only for complete matching replay under
intact bindings. Integrity rejection carries `null`, even after replay completed.
A signed rejection may record an unsigned input pack without authenticating it.
A valid signature on a rejection receipt may authenticate successfully while
`statement.verdict.ok` remains false. Receipt authentication does not replay
payloads or promote a rejection to acceptance. Native receipt v1/v2 semantics
and historical bytes remain unchanged.

The receipt reader compares the verifier's signed statement with the
following independent inputs. It does not rerun the pack verifier or
recompute evidence scores. Run `verify` again to check the current payloads
and policy against current expectations.

| Caller-supplied input | Receipt check |
| --- | --- |
| Evidence directory | Digest of the supplied manifest bytes against `pack_manifest_digest` |
| Independent policy file | Policy digest against the signed policy anchor |
| Native baseline and subject artifact digests | Both signed artifact anchors |
| Native canonical schedule digest | Signed schedule anchor |
| Native baseline and subject runtime digests | Both signed runtime anchors |
| Captured complete-run digests | Both signed run anchors |
| Expected request digest | Signed request anchor for native v2 and captured v3 |
| Expected evidence-signer fingerprint | Signed evidence-signer anchor |
| Expected verifier identity and fingerprint | Statement identity, embedded verifier key and receipt signature |
| Expected trust-profile digest or `null` | Statement's verifier profile binding |

For a native request anchor the reader also checks the supplied pack's
request identity. For an integrity-passing captured receipt it checks
the manifest's signer, references and comparison identity. A captured
rejection can describe a malformed or unsigned submission. Its signed
anchors identify what the recipient expected, even when the pack disagreed.

## Console and HTML reports

Use a fresh path for each output. The renderer refuses to overwrite files.

```bash
invarlock report evidence/ --html comparison.html
invarlock report evidence/ --explain
invarlock report evidence/ --html report.html --junit results.xml --json
```

For native deterministic and captured comparisons, `invarlock report` checks
the closed inventory, checksums, canonical JSON and embedded evidence
signature when present. Judge rendering replays measurements and analysis.
Use `verify` to authenticate the judge signer against recipient pins.

The console displays a summary. Self-contained HTML works offline and
can be printed. Keep outputs outside the evidence directory. Rendering
preserves every bundle byte. With `--json`, read the rendering result and
the paths of requested files separately from recipient acceptance.

Native deterministic and captured comparisons use
`invarlock/evidence-report-v2` for individual report outputs. The last
command above produces a result like this for captured evidence.

```json
{
  "format_version": "invarlock/evidence-report-v2",
  "kind": "captured",
  "ok": true,
  "pack_manifest_digest": "sha256:...",
  "requested_outputs": {"html": "report.html", "junit": "results.xml"},
  "written_outputs": {"html": "report.html", "junit": "results.xml"},
  "failed_output": null,
  "errors": []
}
```

Native deterministic reports use `kind: runtime`. For `kind: judge`, read
`evidence_digest` for the envelope. For `kind: evidence_set`, read
`index_sha256`. [Package mode](../user-guide/client-handoff.md) returns a
separate `invarlock/client-review-package-v1` result.

Destination maps can contain `html`, `markdown`, `junit` and `insights`.
All paths must be distinct, new and outside the evidence directory.
An upfront collision refusal writes nothing. A later write failure
returns `ok: false`, lists completed files in `written_outputs` and
identifies the failed format. Rendering does not discover or authenticate
adjacent receipts. Unsigned captured packs remain explicitly local.

JUnit maps native `fail` and required `regression` results to failures.
Required `insufficient_evidence` results are errors. An advisory judge
metric is skipped, with `policy_decision` and `decision_role` in the
suite properties.

### Read the result and its requirements

The opening shows the recorded policy result. Read the baseline and candidate
scores, observed change and pair count together. The [quickstart report](../assets/quickstart-report.png)
shows a zero change with an interval wide enough to include both losses and
gains. The lower bound still clears the configured regression limit.

Use **Inspect checks** to review the recorded requirements and **View context**
to identify the comparison in a standalone report. When a chart is available,
compare the interval endpoint with the limit. The no-change reference is zero
for a difference and one for a ratio. Count, precision and absolute score
checks still apply. The evidence and technical details retain exact values.

For captured comparisons, the technical details identify both recorded runs,
their complete-run digests, attributed artifact digests and evaluator
source name and version. These fields make the report traceable to the exact
supplied runs. Optional model and prompt context describes the evaluator-recorded
change. Those descriptions alone cannot establish checkpoint identity.

Hosted captured evidence attributes a service observation, with an explicit
configuration, harness and observation window, instead of asserting an immutable
weight artifact. An observed model name or exposed revision remains a source
assertion. Replaying or rendering the evidence does not make new service calls
or establish current service behavior.

Use the [failure-state table](#failure-states) to distinguish
an authentic policy rejection from a submission that cannot be verified.

For native exact match, means normally appear as percentages and changes
as percentage points. The policy tests the paired interval's lower bound.
An improving candidate can still fail an absolute accuracy floor. When
configured, the report shows observed and required record count, interval width,
and the separate baseline and candidate accuracy checks. An absent requirement
is identified as absent. Rendering does not supply a new threshold.

For normalized negative log-likelihood, the change is a candidate-to-baseline
ratio and the upper ratio bound is compared with the policy maximum. Its
finite-schedule resampling interval describes stability on the authenticated
schedule. It does not establish population uncertainty. Available derived
perplexity values appear separately and do not affect acceptance. An unavailable
interpretation includes its recorded reason.

Complete binary-mean results can also show exact match counts when the retained
mean and record count determine an integer count consistently. Missing results
and fractional scores do not acquire match counts. HTML places match counts
beneath the corresponding score, and missing, included and required pair counts
beneath the usable-pair count. Required counts appear only when policy is bound.

HTML includes expandable identities, exact comparison data, paired outcome
analysis where available, and supplementary authenticated observations.
`--explain` adds technical details to the text view. Paired outcome analysis can
include improvement and regression counts, discordant pairs and the exact
McNemar probability. Those diagnostics cannot replace the configured decision.

### Understand the comparison

HTML, Markdown and the terminal identify the comparison near the result.
The heading uses the recorded models or runs and available task context.
When both sides have comparable settings, it shows up to two changes as
baseline → candidate. It prioritizes configuration, quantization, precision,
prompt, role, runtime and deployment. This ordering helps you locate a change.
It cannot establish which change affected the outcome.
Open **What was compared** in HTML or use `--explain` in the terminal to
inspect the complete labels. The section aligns baseline and subject
fields side by side, highlights differences
and groups matching displayed fields with the recorded workflow, task, dataset
and coverage information under **Additional recorded context**. Matching
previews do not establish equality of the complete retained fields. They appear
under **Matching displayed fields**, separately from additional context and
ambiguous entries. The renderer preserves acronyms and original ambiguous
labels. On small screens it stacks baseline and subject values with explicit
labels and retains the table headers for assistive technology.

Native run and import reports use the authenticated request and input identities.
They show recorded model IDs and provider names, dataset preparation and schedule
identity when available. Different artifact digests distinguish artifacts.
They cannot establish which model setting, prompt or weight changed.

Captured reports inspect context across every record. Consistent recorded model
keys, revisions, capture roles, dataset labels and message structure appear as
comparison context. Missing or mixed values are explicit. A matching model key is
a recorded label. It cannot establish identical weights or runtime settings.
The renderer does not infer a model revision from filenames or external catalogs.

For paired prompt changes, the report compares retained message sequences by
case ID. Effective messages and captured HTTP request messages are distinct
projections. Neither can reveal hidden service-side instructions.
When every pair differs only by one uniform added system instruction, the report
identifies that change and includes a bounded instruction preview in the details.
It does not display full case prompts by default. Missing or inconsistent context
cannot establish a uniform prompt change. Comparison-only SDK reports cannot
recover record context without the associated evidence.

### Investigate the observed change

Run `invarlock report evidence/` to see the findings in the terminal. HTML,
Markdown and client packages include them automatically. They describe the
retained sample and leave the recorded decision, verification and JUnit checks
unchanged. Comparison-only views cannot recover cases without the runs.

**Check how the answers changed.** For complete literal text comparisons,
the report reconciles case counts with the recorded result. It then ignores
trailing Unicode punctuation, outer whitespace and letter case separately
on both answers and the reference, including cases both sides missed.
An empty transformed reference keeps the original match result.

In the [hosted Mistral example](https://github.com/invarlock/invarlock/tree/main/examples/hosted-service/references/mistral-7b-http),
the candidate went from 20 to 24 matches in 400 pairs, gaining 13 and
losing nine. Only trailing punctuation changed in 11 gains and two losses.
Ignoring trailing punctuation across **all** pairs gives 300 baseline
matches and 286 candidate matches. The observed change reverses from
+1 to −3.5 percentage points. This exploratory count leaves the literal
policy result unchanged. Decide which rule reflects the intended use
before designing the next test.

Open **Inspect cases in this report** in HTML to filter by outcome, case ID,
detail or available group. Follow a finding to its matching rows. Sort by ID
or magnitude of change, enter a page number or use the up and down arrow keys
on a case link. The local link preserves the selection and filters as numeric
positions for this exact report. It omits the search text and original answers.
Use **Regression test shortlist** to jump to
suggested cases when available. **Copy ID** copies a case identifier. If
the browser denies clipboard access, copy the selected text manually.

The offline index covers all retained cases for each interactive metric.
A short initial preview does not limit which IDs you can find.
Open a case list to load its search and filters. Each page shows up to ten
cases, with regressions and missing results first and IDs sorted within each
outcome. The HTML file grows with the number of retained rows. Markdown,
print and browsers without JavaScript show a short preview. Small comparisons
with at most 50 unchanged outputs and no per-case information can also use
that preview. Counts always use the full retained sample.

On narrow screens, multi-result reports with interactive controls keep each
score, change and explanation visible. Open **Checks and interval** or
**Checks and evidence** to inspect the supporting details. Following a
result link opens them directly.

- Recorded scores use the declared direction. Lower reference loss per byte
  is better. Judge case means require all repetitions on each side. The
  policy still weights independent units equally.
- For normalized matching, token F1, exact JSON, selected JSON fields and
  numeric tolerance, the report checks built-in agreement on complete pairs
  with matching references and inputs. It shows the resulting directions only
  when both means reproduce the recorded values. This check runs locally
  without a model call or policy replay.
- Without recorded or reconciled case outcomes, the index describes
  output differences and repeated changes such as removed fields or empty
  answers. It leaves the quality direction open.
- The index holds identifiers, outcomes, measurements, short grouping labels
  and descriptive details. It adds no raw prompts, answers or references.
  Check IDs and labels before sharing. Existing judge excerpts and original
  evidence in a client package may contain sensitive text.

**Check recurring changes.** When answers are available, the report counts
how many regressions switched to the same answer and how often a particular
baseline answer changed to a particular candidate answer. Counts use exact
retained values. For outputs without scores the denominator is changed cases and
the report leaves quality open. A repeated answer can suggest a common
fallback. Establish the cause separately.

**Compare outputs** shows the two sides using labels local to these runs.
The same answer or field name gets the same number. Text spans use one-based
character positions after removing the shared prefix and suffix. For objects
and arrays, inspect up to four edits through four levels of nested fields and
array positions. Changes below that depth show the type and size where
available. The report omits the actual field names and values.

To see the original answers in a captured HTML comparison, select the two
original files `records/baseline.json` and `records/subject.json` together in
**View original answers locally**. Browsers with local file and Web Crypto
support check the two file digests against this report before showing
formatted JSON in **Compare outputs**. Values over 4,096 formatted characters
are omitted. Browsers that cannot preserve the exact number text also omit
answers containing numbers. The files stay in the tab. **Clear originals**
removes this view. Switch between character and word highlights to isolate
a changed span. The field view lists up to 32 differences using JSON paths.
The original answers stay out of the saved report and its print layout.
Matching the files to a report does not authenticate the report.

**Look for concentrations of regressions.** Reports check up to four shared
categorical metadata fields such as category, family, language and region,
with two to 16 short labels each, and their two-field intersections.
A group needs at least two regressions, more regressions than improvements
and a regression rate above the overall rate. The denominator includes
missing results. The report highlights the largest net loss, the highest
single-field regression rate and the highest rate across eligible groups.
It skips repeated populations and fills remaining places by net loss, up
to three groups. Review the count alongside each rate, especially for small
groups. Extra digits distinguish rare nonzero rates and close comparisons.
The group index can show up to 24 declared slices alongside exploratory
groups. Captured v1 policies allow up to 16 slices. Groups can overlap.
The 95% Wilson ranges describe a single
regression proportion assuming independent cases. They do not account for
selecting groups, testing several groups or correlation within sources.

**Check the sampling unit.** The report checks each supplied source field
separately (`source_cluster_id`, `dialogue_id`, `conversation_id`, `session_id`
and `document_id`). Missing or blank IDs reduce the coverage count. If
an ID repeats, the report shows how many distinct IDs the cases with
that field contain. For example, a report can flag missing conversation
IDs and repeated document IDs together. The warnings show counts and
field names without listing source IDs.

When several cases share a source and the report finds regressions, it
compares the case regression rate with the mean of the source-specific rates.
This comparison requires complete source IDs and outcomes. Differences show
how heavily large sources influence the result. The source sensitivity link
shows all cases from sources with at least one loss, including their other
outcomes. The failure concentration link shows only regressions in the
three most frequent repeated transitions. Formatting links show cases whose match
status would change under that rule, including cases where both sides missed.

Distinct record IDs alone cannot establish independence. The warnings leave
the paired comparison and judge unit weights unchanged. See the
[example of repeated pairs](../user-guide/captured-results.md#check-for-repeated-cases).

**Check judge consistency.** One rating per side cannot establish how
consistently the judge scores a fixed answer on that side. The baseline and
candidate can still receive different scores for the same answer and
normalized request. This is a reason to inspect the ratings before attributing
the change to the candidate. The judge scores the answers against a fixed
rubric. The report uses the saved scores and makes no judge calls.

| Finding | How to read it |
| --- | --- |
| Repeatability | Count each complete case once if either side received more than one distinct score. Open the case to see its scores in scheduled order. |
| Disagreement | Compare every pair of scores for the same answer on the same side. Three ratings of `1, 1, 0` disagree in two of three pairs. Pairs can share a rating. |
| Matching inputs | Compare the answer and normalized request digests across sides. Among exact matches, check for different scores anywhere on either side, even when the means agree. |
| First disagreement | With at least three ratings, see how many additional cases first showed variation at the last scheduled position. The count depends on the scheduled order. |
| Schedule sensitivity | For complete schedules, drop the same rating position from every answer in turn. Inspect the range of mean changes and whether any individual check differs. Also compare each shorter sequence starting from rating one. |
| Next plan | Choose between checking consistency and collecting more independent units. The suggestion applies to a future plan. |

Sensitivity uses the original equal weights across independent units, score
scale, interval method and policy thresholds. It can identify a change to
the candidate bound even when the paired mean stays fixed. The full schedule
alone determines the recorded result. An unchanged check does not establish
that a shorter schedule will work on new data. Incomplete case pairs are
excluded from the descriptive counts. Any incomplete trial prevents a
schedule sensitivity calculation.

**Regression test shortlist** suggests up to five retained IDs per overall
metric with losses. It draws from frequent transitions, large declines,
affected groups and different output changes, breaking ties by ID. Use the
IDs to reproduce a failure and test a fix. Keep the full schedule for the
policy comparison. Output differences alone never populate this list.

**Save a local investigation.** Download suggested IDs and reasons as JSON
or download just the matching cases. These files carry the comparison
identity and omit original answers. IDs and group labels may still be
sensitive. For a separate export, use
`invarlock report evidence/ --insights findings.json`.

| In the insights file | What to inspect |
| --- | --- |
| `metrics[].counts`, `metrics[].cases` | All available outcomes, including IDs outside the preview |
| `metrics[].judge_consistency` | Complete and excluded cases, disagreement counts by side and input matches. `first_disagreements` starts at rating two. The `sensitivity` object includes the omission range, checks that changed and the mean changes for the first one through all scheduled ratings. Unavailable measurements are `null`. |
| `resources[].issues` | Missing or invalid measurements and the affected side, field and ID when available |
| `retest` | Suggested metric, scope, ID and reason for each follow-up |
| `evidence_digest`, `decision`, `exploratory` | The source identity, recorded result and exploratory status |

Repeat `--case-id ID` with up to 50 distinct IDs available in the case
data. Selections leave counts, exports of all outcomes and policy
decisions unchanged.

**Check evidence gaps.** Review missing pairs and any shortfall against
the declared count or width limits. For an inconclusive judge result,
the report uses the plan's score range and confidence requirements to
estimate a conservative independent-unit target for interval width. The
search covers up to 10,000 units. Extra repetitions do not add independent
units. For eligible complete paired comparisons above a width limit, a rough
planning estimate scales the current count by the square of the ratio between
observed and required widths. Captured reports suppress this estimate
when source ID fields are present. It assumes independent pairs, comparable
variation and inverse square root scaling. Meeting a planning target cannot
guarantee precision or acceptance.

**Compare quality and resource use.** The report pairs by case ID and
shows per-case means only when both runs have complete, finite, nonnegative
measurements in the same field. It shows the source, coverage, absolute
change and relative change when the baseline is positive. Recorded scores
require matching measurement provenance and units. When timings vary, the
95th percentile uses the nearest rank on each side of the same set of pairs.
Timing values recorded in seconds stay in seconds if converting to
milliseconds would hide a difference or exceed the numeric range.
The exported mean and 95th percentile use the same unit.
From 20 pairs onward the report also shows the 5th and 95th percentiles
of paired latency changes. These differ from subtracting separate percentiles.
The HTML plot groups nearby cases by their changes in timing and score.
Larger points represent more pairs. Positive score changes favor the candidate
only for higher-is-better measures. Partial measurements show the missing or
invalid count on each side and omit the aggregate comparison.
Use **Inspect affected cases** to see the case ID, side, field and reason
for each gap. A missing field, a negative value and an unmatched HTTP
observation need different fixes. The terminal and Markdown show up to
three examples. The `resources[].issues` list in the insights export
includes every recorded gap for that unavailable measure. A declaration
or unit mismatch applies to the runs as a whole.
The report also recognizes
`context.http_observation.elapsed_seconds` bound to the same ID and these
fields directly in `context` or `scores`.

| Measure | Recognized fields |
| --- | --- |
| Latency | `latency_ms`, `duration_ms`, `elapsed_s`, `elapsed_seconds` |
| Memory | `memory_bytes`, `memory_mib`, `memory_mb` and their `peak_` variants |
| Output length | `generated_tokens` |

A complete declared measurement takes precedence over HTTP timing and
other context fields for the same measure. Native run observations require
one value per side of the same kind and field. Recognized measurement kinds
are `resources`, `resource_usage`, `performance`, `measurement`, `latency`
and `memory`. Missing or ambiguous values remain unavailable. Configured
memory limits do not establish measured usage. Check that workloads and
timing conditions are comparable before interpreting the differences.

**Paired changes** counts lower, equal and higher values across cases.
For latency, any increase counts as slower. Read the median of the
individual changes alongside the mean and 95th percentile on each side.
The report flags when mean latency moves against the majority of cases
and breaks down timings for quality gains and losses. Differences may
include measurement noise.

For at least four changes, the middle half spans the linearly interpolated
25th and 75th percentiles. When the quartiles differ, the report flags
values more than 1.5 times their separation beyond either quartile and
names extreme cases. Tied quartiles suppress this rule. No cases are
excluded by these diagnostics.

### Follow cases across two comparisons

Use `--compare-with` when you have signed evidence from an earlier comparison.
For example, from a repository checkout, follow the same 400 cases from the
base model to the post-trained model and then to its GGUF version.

```bash
invarlock report public_evidence/evidence/qwen3.5-9b-bf16-to-q5-k-m-gguf/evidence \
  --compare-with examples/evaluator-qualification/signed-transactions/qwen35-inspect-ai/evidence \
  --html changes.html --insights changes.json
```

The opening keeps the current case finding alongside the earlier comparison.
The last step gained 17 matches and lost 10. Two of those losses switched to
the same answer. Of the 37 earlier losses, 11
recovered and 26 persisted. Six earlier gains reversed, and four new losses
appeared. The first and last outcomes differ on 57 cases. Use the links under
**Earlier and current exact matches** to inspect each group in the current
report. The checkpoint tree and intermediate observations match in this
example, while the recorded runtimes and revision metadata differ. These
results alone cannot isolate the effect of quantization.

Both inputs must belong to the same supported family.

- **Native exact match** requires the same ordered schedule and inputs.
  The earlier candidate and current baseline must have the same observations
  and match results. Their artifact identities must match, except that a
  different revision is allowed when the checkpoint tree digest and all
  other identity fields agree.
- **Captured comparisons** require the same IDs, inputs, references, metadata
  and input projection, including the original inputs. Execution context can
  contain answers. Following a change requires an identical intermediate run
  digest and complete literal exact-match outcomes in both reports.

If both sides repeat the same observations, count the cases once. For
captured evidence, both run digests must match for this check. Different
evaluator names alone cannot establish independent replication. An incompatible
comparison stops before any output is written. Supply both packs explicitly.
The command never searches nearby folders.

The current evidence remains the source of the recorded result, JUnit checks
and retest list. The findings identify the earlier manifest separately.
Verify each pack with its own trust inputs. Each policy decision keeps its
original scope.

### Compare multiple metrics and scopes

**Changes across metrics** shows how often the same case improved on one
metric and declined on another, or declined on several metrics. Follow the
metric links to compare the same IDs. For example, a shorter response time
and a lower accuracy score can move in opposite directions for review.
The report uses each metric's declared direction and counts each complete
case once per group. It skips slice results and repeated names for the same
score. If a policy assigns conflicting directions to one score, the report
omits this comparison. A case needs a score on every included metric.
With three or more
metrics the groups can overlap. These counts describe cases, including
judge case means where available. They do not change the policy weights.

Use **Compare results** near the decision to jump to an overview of every metric
and scope. It shows the baseline, candidate, change, observed pair count, decision
and any failed or unavailable checks. The overall verdict and result counts
remain visible when choosing a metric. Selecting one result does not change
the overall decision. The overview opens automatically if any result fails or
needs more evidence, so adverse checks are visible before choosing a tab.

Metric tabs group related scopes together. For example, quality and latency
measured overall and on an exceptions slice produce four results under two
metrics. Select a tab or an overview result to inspect its details. Use the arrow
keys, Home and End to move between tabs, or **Show all** to read every metric in
one page. Reports with one metric do not need tabs. Overlapping scope counts
must not be added together as though they were separate cases.

The report remains one offline HTML file. A fixed, hash-authorized script handles
navigation and case filtering. Evidence labels and values stay outside executable code.
Without JavaScript, all metric details remain visible and section links still
work. Printing includes every metric, even when only one tab is selected, and
the contents of closed explanations, including interval methods. Raw evidence
details print when opened, keeping the default review from expanding into a long
dump of technical data. Complete exact values remain in the HTML and original
evidence either way.

The optional real-browser regressions check default and expanded PDF text on A4
and US Letter, including printing without backgrounds, first-page review actions,
page numbering and 320-pixel overflow for native, captured, judge and combined
evidence. A separate synthetic stress fixture checks keyboard navigation,
hidden-result links, computed text/graphic contrast, enlarged text spacing,
long identifiers, offline use and operation without JavaScript. With an installed
Playwright Node module and a Python interpreter containing `pypdf`, run
the following tests.

```bash
INVARLOCK_REPORT_PLAYWRIGHT_MODULE=/absolute/path/to/playwright \
INVARLOCK_REPORT_PDF_PYTHON=/absolute/path/to/python \
PYTHONPATH=src python -m pytest \
  tests/reporting/test_report_browser_print.py \
  tests/reporting/test_report_browser_access.py
```

The check makes no model calls or dependency downloads. It is skipped when the
two tool paths are absent. Ordinary unit tests cannot establish browser
print behavior.

For a screen reader check, open the local starter HTML in Firefox with
Orca. Navigate by heading to the policy result, then follow **Inspect cases**
for the recurring answer. Confirm the link announces its purpose and three
cases, focus lands on **Case ID or detail** and entering `case-0` announces
one match. Tab through **Outcome**, **Group** and **Sort by** and check that
the group still identifies the recurring answer. Clear the search and
confirm that the full group returns. This exercises the synthetic starter
without sending records to a service.

### Report rendering and recipient acceptance<span id="keep-rendering-separate-from-recipient-acceptance"></span>

The assurance panel distinguishes checks performed during rendering from
independent recipient acceptance. Obtain policy, identity and signer
expectations independently. Use `invarlock verify` to check the evidence
against them. Native deterministic and captured verification issue signed
receipts when a safe statement can be formed. Judge receipts are optional.
An evidence set retains component receipts inside an unsigned local result.

Record the organizational release decision separately, with its scope and
remaining conditions.

A successful `report` invocation indicates that rendering completed, including
when the recorded policy verdict is `fail`. Automation should parse verified
JSON or validate a receipt, never scrape the console or HTML. Renderer failures
use the selected text or JSON mode. Argument-parser errors remain usage errors.

### Reports from captured evaluation exports

```bash
invarlock evaluate request.yaml --signing-key signing-key.pem
invarlock verify evidence/ --trust-profile recipient/trust-inputs.json \
  --receipt verification.receipt.json
invarlock report evidence/
```

The trust profile must independently supply the captured policy, complete-run
and request pins, evidence signer, and verifier identity and key. The core
commands retain JSON output for automation. `report` regenerates presentations
from bounded evidence after checking the closed inventory, payload digests,
canonical JSON, cross-file bindings and embedded signature for signed packs.
Exploratory summaries can recompute built-in per-case agreement and compare
the means against the stored result. Use `verify` to authenticate the signer
independently and replay the full policy.

Captured reports distinguish unsigned local evidence, an embedded signature
validated without recipient authorization, and unavailable signing information
in a comparison-only view. They preserve `pass`, `regression` and
`insufficient_evidence` as the recorded decisions. A `regression` decision means
a policy bound failed, which can be an absolute floor even when the observed
candidate improved. Missing paired results remain missing. Counts from
overlapping scopes cannot be treated as independent samples. Advanced
configuration and missing-ID lists use labeled previews. The original
values remain in bound evidence.
Configuration previews use indented text with explicit limits and truncation
markers. Read the complete configuration in the evidence. Small screens
stack each requirement with labeled Observed, Required and Result values.
HTML uses the light color scheme regardless of system appearance, including
when printed.

Successful captured report regeneration exits `0` regardless of the stored
policy decision. Evaluation exits `0` on publication unless `--fail-on-policy`
requests the local gate. Independent verification rejects adverse decisions.
See the [captured-results guide](../user-guide/captured-results.md) for
the full workflow and its assurance limits.

## Failure states<span id="failure-state-interpretation"></span>

For native deterministic and captured comparisons, use the verification
status and JSON together. A reporting exit code belongs to a different
operation.

| State | Integrity | Policy verdict | Receipt | Interpretation |
| --- | --- | --- | --- | --- |
| Accepted | True | `pass` | Signed success | The bound and all configured count, precision and absolute score checks passed under the supplied anchors. |
| Policy rejection | True | `fail` | Signed rejection | Replay completed. For captured evidence read `decision` to distinguish regression from insufficient evidence. |
| Integrity rejection | False | Unavailable or untrusted | Signed rejection if safe to issue | Do not rely on the submission. |
| Precondition failure | Incomplete | Unavailable | May be absent | Correct the inputs, environment or local allowance before retrying. |
| Render success only | No independent verification | Recorded verdict only | None from rendering | The presentation was produced. Check recipient verification separately. |

For [judge evidence](judge-measurements.md#replay-authentication-and-acceptance)
and [combined evidence](evidence-sets.md#verification-and-report-commands),
read `verified` and `accepted` separately. A verified result can still be
unaccepted.

## Related documentation

- [Decision rules and calculations](../assurance/decision-semantics.md) defines the exact
  score, interval, and threshold arithmetic.
- [Evidence artifacts](artifacts.md) maps reports to fixed bundle paths.
- [Public contracts](contracts.md) specifies canonical bytes and signature
  dependency order.
- [Command-line interface](cli.md) documents JSON modes and exit status.
- [Python API](api-guide.md) defines result and signed-receipt types.

For bounded frozen-answer ratings, see [judge measurements](judge-measurements.md).
Judge reports keep offline replay, signer authentication and recipient acceptance
distinct and use additive judge-specific JSON formats. Rendering replays the
retained measurements. The `verify` command authenticates the envelope
signature against the recipient policy. Judge details show up to 50 cases
by default in ID order. Repeat `report --case-id ID` to inspect up to 50
distinct retained IDs. Case selection leaves the complete replay and
recorded policy decision unchanged.

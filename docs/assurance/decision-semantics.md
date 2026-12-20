# Decision rules and calculations<span id="decision-semantics"></span>

> **Assurance note**
>
> **In plain language:** A comparison can miss its policy even if the
> average looks acceptable. Check which end of the interval matters.
>
> **Question:** How do the retained measurements produce this verdict?
>
> **Decision use:** Identify the rule that passed or failed and reproduce
> the calculation under the original contract.
>
> **Evidence:** The approved policy, paired records, scorer facts,
> report version, interval and results of the required checks.

## Choose the decision contract

| Workflow | How to read the result |
| --- | --- |
| Native exact match, normalized NLL or deterministic extension | `fail` means at least one requirement failed. Check the interval endpoint and any count, width and accuracy limits. |
| [Captured comparison](#captured-scores-and-slices) | Check every metric overall and in every declared slice. A failed comparison or subject bound gives `regression`. Missing results, low counts or excessive width alone give `insufficient_evidence`. |
| [Bounded judge](#bounded-judge-decisions), including native judge | Check trial completeness, unit count and interval width first. Only an entirely adverse interval can establish `regression`. An interval crossing the boundary is inconclusive. |

For example, suppose a higher-is-better metric allows a drop of 2 percentage
points and the paired interval runs from −3 to +1 points. With all other
requirements met, native exact match fails its lower-bound check. Captured
exact match reports `regression` under the equivalent score-unit threshold.
A judge interval that crosses its own boundary yields `insufficient_evidence`.
These labels describe different rules.

An [evidence set](../reference/evidence-sets.md) requires acceptance of both
the eligible captured comparison and the required judge. Each keeps its own
statistical scope.

The native derivations below apply to one ordered schedule of at most 10,000
records. New evaluations emit `invarlock/comparison-report-v3`. Verification
preserves historical `comparison-report-v2` without side-accuracy qualification
and `comparison-report-v1` with its original exact-match interval. Captured
comparisons and judge plans have separate limits.

## Arithmetic and replay

Native and captured comparisons use Python `float`, normally binary64.
Operation order, summation, interpolation and threshold equality matter.
Use the original report builder to reproduce stored values.

| Quantity | Calculation |
| --- | --- |
| Native exact-match and extension delta | Sum paired subject-minus-baseline differences with `math.fsum`, divide by the number of pairs, then multiply by `100.0`. |
| Captured point delta | Subtract the separately computed side means in score units. |
| Normalized NLL ratio | Divide the subject mean loss per byte by the baseline mean loss per byte. |
| Bounded judge | Use exact rational aggregation and controlled decimal arithmetic with outward-rounded interval endpoints. |

For example, baseline `[2**54, 0]` and subject `[2**54, 1]` have an exact
mean change of `0.5`. The captured point delta is `0.0` because the two
rounded means coincide. The captured continuous delta interval uses
within-pair differences. Its endpoint still controls the comparison check.

The [score contribution recipe](../reference/evaluation-records.md#explain-an-additive-score-change)
reconciles a supplied additive total, visible contributions and the remainder.
Check completeness, weights and units before attributing a residual to rounding.

Keep the original package, Python and platform identities when investigating
a discrepancy. Compare the stored numbers before rounding for display.
Optional [array diagnostics](../user-guide/diagnostics.md#bound-the-covariance-allocation)
have separate numerical methods and never change the decision.

## Explore hypothetical exact-match edits

The optional Python helper below asks how many subject outcomes would need to
flip to change a current native v3 exact-match verdict, with the baseline,
policy and record count fixed.

```python
from invarlock.exact_match_sensitivity import exact_match_sensitivity

baseline = [1] * 75 + [0] * 25
subject = [1] * 72 + [0] * 3 + [1] * 3 + [0] * 22
advisory = exact_match_sensitivity(
    baseline, subject, policy={"delta_min_pp": -10.0}, max_changes=8
)
assert advisory["status"] == "exact"
assert advisory["minimum_changes"] == 4
```

The `policy` argument contains exactly the native `metrics.exact_match` fields.
Count, interval width and side-accuracy qualification still apply. Even an
improved subject outcome can widen an interval enough to fail a width gate.

`exact` means all smaller edit distances were ruled out and a witness was
replayed through the native report builder. `subject_flip_indices` are zero-based
positions in the supplied input order. `lower_bound` means only distances through
`checked_through_changes` were completely searched. `minimum_changes` stays
`null`. If all possible distances were checked without a witness,
`no_flip_possible` applies to this fixed edit model. A search stopped partway
through a distance does not claim that distance was ruled out.

The default search examines at most 2,048 candidate tables through eight edits.
The supported upper bounds are 5,000 tables, 32 edits and 10,000 paired records.
The input digest binds the supplied outcomes and policy. Establish provenance separately.
Keep this advisory separate from signed evidence and the official decision.
It does not authenticate outcomes, estimate rerun risk, support historical v1/v2
arithmetic, or apply to captured multi-slice, continuous or judge comparisons.

## Notation

| Symbol | Meaning |
| --- | --- |
| $n$ | Number of scheduled records, $1 \le n \le 10{,}000$ |
| $i$ | Schedule position, $i \in \{1, \ldots, n\}$ |
| $B$, $S$ | Baseline and subject sides |
| $y_i$ | Scheduled expected output for record $i$ |
| $\hat{y}_{X,i}$ | Authenticated output text for side $X$ |
| $L_{X,i}$ | Authenticated sum of target-token log probabilities |
| $u_i$ | Positive UTF-8 byte count of $y_i$ |
| $w_i$ | Positive target token count used only for a derived perplexity interpretation |
| $x_{X,i}$ | Verifier-derived record score for side $X$ |
| $\bar{x}_X$ | Arithmetic mean of side $X$ record scores |
| $\tau_{\Delta}$ | Policy floor `exact_match.delta_min_pp` |
| $\tau_A$ | Optional exact-match floor `minimum_side_accuracy` for each side mean |
| $\tau_{N}$ | Policy ceiling `ratio_max` for `normalized_nll_per_utf8_byte` |
| $\tau_{S}$ | Policy floor `scorer_extension.delta_min_pp` |
| $[q_L,q_U]$ | Metric-specific paired interval |
| $n_{\min}$ | Optional policy minimum `minimum_record_count` |
| $w_{\max}$ | Optional policy maximum interval width in percentage points or ratio units |

## Requirements for native comparisons<span id="shared-preconditions"></span>

For native pack v1, verify the signed manifest and independently approved
policy bytes, signer fingerprint, artifact identities, canonical schedule
digest and runtime digests. Match the normalized-request digest if supplied.
It is mandatory when either side uses `llama_cpp`.

Check the task, provider collection metric, runtime and report bindings.
Each provider must report the scheduled IDs in order, matching input digests
and `status: ok` throughout. A failed [pairing check](pairing-and-replay.md)
prevents verification. The verifier cannot assign a low score or drop the
record to continue.

The native policy can require a minimum record count and a maximum interval
width. Supply these fields together or omit both.

- `minimum_record_count` is an integer from 1 through 10,000.
- Exact match and scorer extensions use `maximum_interval_width_pp`,
  greater than zero and at most 200 percentage points.
- Normalized NLL uses a positive `maximum_interval_width_ratio` in ratio units.

The interval width is $q_U-q_L$. The count and width tests are inclusive.
When configured, both must pass. `sample_qualification` records the individual
checks, their units and their combined result. Only apply controls present in the policy.

## Exact-match change in percentage points<span id="exact-match-percentage-point-delta"></span>

A match requires literal Unicode string equality. Whitespace, capitalization
and punctuation count. For each side $X$ and record $i$ the score is

$$
x_{X,i} = \mathbf{1}\!\left[\hat{y}_{X,i}=y_i\right].
$$

The side means describe accuracy, $\bar{x}_X = \sum_i x_{X,i}/n$.
For the native change, sum the paired differences with `math.fsum` before
dividing and converting to percentage points.

$$
\Delta_{\mathrm{pp}} =
\frac{\sum_i (x_{S,i}-x_{B,i})}{n}\times 100.
$$

With $g$ gains and $r$ losses, `comparison.value` equals
`(g - r) / n * 100.0`.

The following example policy permits a drop of
2 percentage points. It also requires 400 pairs, a width of at most 10
points and at least 50% accuracy on **each** side.

```json
{
  "resolved_policy": {
    "metrics": {
      "exact_match": {
        "delta_min_pp": -2.0,
        "maximum_interval_width_pp": 10.0,
        "minimum_record_count": 400,
        "minimum_side_accuracy": 0.5
      }
    }
  }
}
```

The lower endpoint must meet the floor, $q_L \ge \tau_{\Delta}$.
Equality passes. `delta_min_pp` is an absolute percentage-point floor.

When the policy requires count and precision, also check $n \ge n_{\min}$
and $q_U-q_L \le w_{\max}$. If it sets `minimum_side_accuracy`, both
$\bar{x}_B$ and $\bar{x}_S$ must meet $\tau_A$. That optional floor lies
between 0 and 1 inclusive and can apply independently of count and width.

### Gains, losses and the McNemar probability

The report counts gains, losses, cases both sides matched and cases both
missed. McNemar's exact two-sided test uses the $r+g$ discordant pairs.
It describes the imbalance between gains and losses. The policy never
compares its probability with a threshold.

The calculation uses an exact fraction, then stores a binary64 value. With
1,076 losses and no gains the two-sided probability is $2^{-1075}$. It is
positive even though it rounds to `0.0`. Check the direction in the counts.
See the [report reference](../reference/reports.md).

### Paired interval

Current v3 and historical v2 reports use the paired Newcombe hybrid-score
95% interval with method `newcombe_hybrid_score_paired_v2`. The following
example lower bound of −1.8 clears a floor of −2 points. The other configured
checks still apply.

```json
{
  "method": "newcombe_hybrid_score_paired_v2",
  "scope": "paired_binary_outcomes",
  "interval_mass": 0.95,
  "lower": -1.8,
  "upper": 0.7
}
```

A signed v1 report uses `newcombe_hybrid_score_paired_v1`. Replay preserves
the original method.

## Normalized NLL per UTF-8 byte

The provider scores the scheduled continuation under teacher forcing.
It excludes prompt tokens from the target loss. The verifier checks the
finite log-probability sum $L_{X,i}$ and requires the positive byte count
$u_i$ to match the target's UTF-8 length.

$$
x_{X,i} = -\frac{L_{X,i}}{u_i},
\qquad
\bar{x}_X = \frac{\sum_i x_{X,i}}{n}.
$$

Divide the subject mean by the baseline mean.

$$
R_{\mathrm{NLL}} = \frac{\bar{x}_S}{\bar{x}_B}.
$$

Every score must be finite and nonnegative. Each record gets the same
weight regardless of target length. The baseline mean must be positive
for the full sample **and every resample**. The ratio must be finite.

This policy sets a ceiling of 1.05 on the upper bound of the loss ratio.

```json
{
  "resolved_policy": {
    "metrics": {
      "normalized_nll_per_utf8_byte": {
        "maximum_interval_width_ratio": 0.05,
        "minimum_record_count": 400,
        "ratio_max": 1.05
      }
    }
  }
}
```

Require $q_U \le \tau_N$ for the upper endpoint. Apply any configured
count and width checks too.

A ratio above 1 means higher mean loss for the subject. This comparison
measures the likelihood of the specified continuations. Pooling all bytes
or weighting by token count answers a different question.

### Worked normalized-NLL example

The two targets contain 10 and 20 bytes. Each cell shows the negative
log probability divided by the byte count.

| Record | Baseline | Subject |
| --- | ---: | ---: |
| 1 | 5 / 10 = 0.5 | 5.5 / 10 = 0.55 |
| 2 | 20 / 20 = 1.0 | 22 / 20 = 1.1 |

The baseline mean is 0.75 and the subject mean is approximately 0.825.
Every possible paired resample has a ratio of about 1.1. Its upper bound
exceeds 1.05, so the ratio check fails. These two records illustrate the
arithmetic only. The example policy above also requires 400 records.

### Derived perplexity ratio<span id="derived-perplexity-interpretation"></span>

Native normalized-NLL pairs include `derived_measurements.perplexity_ratio`.
A value requires matching authenticated tokenizer contracts and equal positive
target token counts $w_i$ for both sides of each pair.

For each side, sum the log probabilities with `math.fsum` before dividing
by the total token count. Compute the ratio by exponentiating the difference
between the two token losses.

$$
\mu_X = -\frac{\sum_i L_{X,i}}{\sum_i w_i},
\qquad
P_X=\exp(\mu_X).
$$

$$
R_{\mathrm{PPL}}=\exp(\mu_S-\mu_B).
$$

Dividing two rounded perplexities can produce a different last digit.
When available, the object records the method, basis, tokenizer digest,
total target tokens, both perplexities and the ratio. All three
values must be finite and positive. If a requirement fails, the object
records `unavailable` and a reason.

Perplexity is explanatory. Only the normalized-NLL ratio has a policy
threshold and paired interval.

### Paired resampling for normalized NLL<span id="normalized-nll-paired-resampling"></span>

The method and replicate count are fixed. The endpoints here are illustrative.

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

Decode the canonical schedule digest into 32 bytes $d$. For each replicate
$r$ from 0 to 2,047 and draw $j$ from 0 to $n-1$, append $r$ and $j$ to
$d$ in that order. Encode each index as an unsigned 64-bit big-endian integer.

Hash those 48 bytes with SHA-256. Read the first eight digest bytes as
an unsigned big-endian integer $v$. Use $k_{r,j} = v \bmod n$ as the
record index.

Draw both scores at $k_{r,j}$ together. Recompute the ratio for each
replicate and sort all 2,048 values. Linearly interpolate the percentiles
at 0.025 and 0.975. With a single pair the interval equals the point value.

Even identical baseline and subject scores `[0, 1]` can produce a resample
containing only zeroes. Its denominator is zero. The comparison stops
without discarding or retrying the draw. A deterministic stream makes the
calculation replayable. It says nothing about how the original cases were
sampled.

## Authorized deterministic scorer extension

An explicitly authorized scorer receives the authenticated expected and
observed text for each record. It returns a score $x_{X,i}$ in $[0,1]$,
where higher is better. The core computes the native point delta.

$$
\Delta_{S,\mathrm{pp}} =
\frac{\sum_i (x_{S,i}-x_{B,i})}{n}\times 100.
$$

The following policy illustrates the scorer identity and configuration
pins. Replace the example digests with approved values.

```json
{
  "resolved_policy": {
    "metrics": {
      "scorer_extension": {
        "scorer_id": "example.token_f1",
        "scorer_version": "1.0.0",
        "descriptor_sha256": "5555555555555555555555555555555555555555555555555555555555555555",
        "configuration_sha256": "6666666666666666666666666666666666666666666666666666666666666666",
        "delta_min_pp": -2.0,
        "maximum_interval_width_pp": 10.0,
        "minimum_record_count": 400
      }
    }
  }
}
```

The scorer runs twice during replay. Both canonical results must match.
The core uses the same paired schedule draws as native NLL, computing
a percentage-point delta on each draw. The lower endpoint must meet
$q_L \ge \tau_S$. Apply any configured count and width checks as well.

The [scorer contract](../reference/reports.md#authorized-deterministic-scorer-extension)
includes `invarlock.normalized_match`, `invarlock.numeric_tolerance`,
`invarlock.json_fields`, `invarlock.json_exact` and `invarlock.token_f1`.
Independently review and authorize any additional scorer. This contract
excludes SQL and code execution as scoring tasks, network services, external
models, externally assigned ratings and LLM judges.

## Captured and judge decisions<span id="captured-comparison-and-bounded-judge-decisions"></span>

### Captured scores and slices

The `invarlock/multi-metric-comparison-v1` report evaluates each declared
metric overall and within each requested slice. Check `scoring_assurance`.
A `recomputed` score uses retained facts. A `recorded` score comes from the
named source with approved provenance and a rubric binding. Replay checks
the aggregation without repeating the original judgment.

- **Binary scores** use paired Newcombe intervals in score units. A change
  of `0.02` equals 2 percentage points. This rule applies to `exact_match`,
  `normalized_match`, `numeric_tolerance` and `json_exact`.
- **Mean changes** for `json_fields`, `token_f1` and `recorded` use
  `paired_mean_shake256_percentile_v1` on within-pair differences, even
  when all observed scores happen to be binary.
- **Normalized NLL** uses `paired_percentile_bootstrap_sha256_v1` for
  ratios of means. The seed comes from the sorted cases in the scope.

Each slice uses its own cases. Captured delta resampling uses a SHAKE-256
stream with rejection sampling. Native resampling and captured likelihood
use the SHA-256 method described above. These streams are part of replay.

For a `json_fields` policy selecting `/amount` and `/currency` equally,
suppose the reference is `{"amount":10,"currency":"USD"}`.

- **1.0** if both values match.
- **0.5** for `{"amount":10}`. The currency field is missing.
- **0.5** for `{"amount":10,"currency":"\ud83d"}`. The currency parses
  but cannot be encoded as a valid UTF-8 string. The amount matches.
- **0** for `{"amount":10` because the answer is malformed JSON.

An errored record is a missing measurement, even when the payload contains
text. Validate every selected **reference** field before scoring. If the
answer omits a field, the scorer can skip the corresponding reference
comparison. See [policy and identity](../reference/evaluation-records.md#policy-and-identity).

### Captured decision order

After validation and [pairing](pairing-and-replay.md#captured-records-and-judge-trials),
apply these rules to each metric and scope in order.

1. A missing measurement or unmet minimum count yields
   `insufficient_evidence`. Means and interval remain unset.
2. For higher-is-better scores the lower endpoint must be at least
   `-maximum_regression`. For lower-is-better scores the upper endpoint
   must be at most `maximum_regression`, or `ratio_max` for likelihood.
   Optional absolute bounds apply to the **observed subject mean**.
   Any violation yields `regression`, even if the interval is too wide.
3. If those bounds hold but the interval exceeds `maximum_interval_width`,
   the result is `insufficient_evidence`.
4. Otherwise the row passes.

Any regression takes precedence across rows. If none regresses, the
comparison passes only when every row passes.

The [joint-slice example](../user-guide/captured-results.md#catch-regressions-with-joint-slices)
shows why the policy matters. The overall result and each individual
language and channel pass, yet two language–channel combinations lose
20 percentage points each. Only requested slices enter the decision.
Overlapping slices reuse cases. Do not add their counts or claim simultaneous
coverage from separate intervals. Report suggestions and shared source
warnings cannot add a gate or change the sampling unit.

### Bounded judge decisions

The `judge` contract uses `fixed-benchmark-hoeffding-v1`. Replay averages
repetitions within each case, then cases within each declared unit. Each
unit has equal weight. The interval concerns expected performance on the
fixed benchmark under the assumption of independent units. Replay checks
the grouping and arithmetic. The study design must justify independence.

The method applies a Bonferroni adjustment using the declared family size
and error budget, including published advisory intervals. Constant ratings
can still have positive interval width. The
[preflight forecast](../reference/judge-measurements.md#frozen-answer-requests-and-preflight)
assumes complete trials and independent units. More repetitions within
the same units do not improve that forecast.

1. Correctly retained incomplete trials yield `insufficient_evidence` with
   no interval. Missing slots or inconsistent parses fail validation.
2. For each gate, an unmet minimum unit count or excessive interval width
   yields `insufficient_evidence` before the threshold check.
3. With sufficient precision, an interval wholly on the acceptable side
   passes. One wholly beyond tolerated degradation gives `regression`.
   An interval spanning both sides yields `insufficient_evidence`.
   Any absolute subject gate uses the subject **interval**.

Among required gates, regression takes precedence over insufficient evidence.
Only a required judge pass can support recipient acceptance. Advisory
metrics remain visible. Optional reference-label studies can assess judge
quality separately. See [judge statistics](../reference/judge-measurements.md#statistical-scope).

## What the verifier recomputes<span id="verifier-owned-replay"></span>

For native pack v1, the verifier rebuilds the pairs, scores, comparison,
interval and policy checks from the authenticated facts. It also reconstructs
the exact-match counts and McNemar value, or the normalized-NLL perplexity
object where applicable. A mismatch with the canonical report fails replay.

See [`build_comparison_report`](https://github.com/invarlock/invarlock/blob/main/src/invarlock/evidence_pack_contract.py)
and [`verify_comparison_evidence`](https://github.com/invarlock/invarlock/blob/main/src/invarlock/evidence_pack_verification.py).

## What the tested cases establish<span id="finite-schedule-interpretation"></span>

A pass covers the measured cases and configured checks. It cannot establish
general model quality, safety, fairness, robustness, statistical power,
equivalence across a population or proof of execution. Selecting the best
run after seeing results can bias even a fully replayable comparison.

For population inference, define the sampling frame, independent units
and statistical protocol in advance. Retain that evidence alongside the
comparison. See [selection assumptions](pairing-and-replay.md#selection-assumptions).

## References

- [RFC 3629: UTF-8, a transformation format of ISO 10646](https://www.rfc-editor.org/info/rfc3629/), Internet Standard, 2003.
- McNemar, Q., [Note on the sampling error of the difference between correlated
  proportions or percentages](https://www.cambridge.org/core/journals/psychometrika/article/abs/note-on-the-sampling-error-of-the-difference-between-correlated-proportions-or-percentages/698C2461BE63F5848763502D54E534FD),
  *Psychometrika* 12, 153–157, 1947.
- Newcombe, R. G., [Improved confidence intervals for the difference between
  binomial proportions based on paired data](https://pubmed.ncbi.nlm.nih.gov/9839354/),
  *Statistics in Medicine* 17(22), 2635–2650, 1998.
- National Institute of Standards and Technology,
  [Artificial Intelligence Risk Management Framework 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf),
  2023.

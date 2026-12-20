# Set the schedule and policy<span id="schedule-and-policy"></span>

> **User guide**
>
> **Outcome:** Fix the cases, scoring rule and policy before collecting
> candidate results.
>
> **Audience:** Evaluation owners, dataset curators, policy authors and
> reviewers.
>
> **Prerequisites:** A specific claim to test, fixed source data, stable case
> IDs, a supported metric or authorized scorer and an independent way to
> distribute the policy.

Use the same ordered cases on both sides. In a native run, the request
pins the source file, field mapping and policy. Choose the cases and
thresholds before seeing the candidate's answers. A precise result on
unrepresentative cases still tells you little about your intended use.

The [Gemma 4 comparison](../assurance/assurance-case.md#what-a-verified-pass-means)
shows why the policy needs an interval rule. The candidate lost 1.5
percentage points overall. The lower end of the 95% interval was −3.84
points, below the allowed −2. The comparison failed even though the
observed change alone was within the limit.

[![Gemma 4 lost 14 matches and gained 8 in 400 pairs. The lower end of the interval falls below the −2 point limit.](../assets/user-guide-pairing-contract.svg)](../assets/user-guide-pairing-contract.svg)

## Design the decision first

1. Name the intended use and what a failure should stop.
2. Select prompts and expected outputs before inspecting either model's results.
3. Pick a metric. Use `exact_match` for literal answers or
   `normalized_nll_per_utf8_byte` to measure the likelihood of an expected
   continuation. A deterministic text scorer can give partial credit.
4. Set the tolerance in the correct units. Decide whether to require a
   minimum case count, a maximum interval width or a minimum accuracy.
5. Freeze the JSONL file, field mapping, optional prefix length and file digest.
6. Approve the policy file and give verifiers an independent copy.

For example, a release owner might require 400 paired responses and an
exact-match interval no wider than 10 percentage points, with a lower
endpoint of at least −2 points. The [policy below](#exact-match-policy)
encodes these three requirements. A new dataset, scorer or threshold
requires a new comparison.

The examples here cover native exact match, normalized NLL and deterministic
extensions. For ratings of frozen answers, the [judge contract](../reference/judge-measurements.md)
also fixes the rubric, independent units, repetitions, reference mode and
collection budgets. For existing evaluator exports, follow the
[captured results guide](captured-results.md).

## Pin the local JSONL source<span id="primary-input-pinned-local-jsonl"></span>

This small example shows how to select a prefix. Save both JSONL lines
below as `inputs/release-regression.jsonl` in UTF-8 with LF line endings,
including a final newline. The digest covers both lines. The setting
`limit: 1` selects only the first case. This example demonstrates mapping
and cannot meet the 400-case policy.

```yaml
dataset:
  path: inputs/release-regression.jsonl
  sha256: "b5f0e5d36c35609a190fc411da56c7624d6378a8e1f646c30fe9776b954662ce"
  format: jsonl
  name: release-regression
  split: validation
  input_field: prompt
  expected_output_field: expected
  id_field: case_id
  limit: 1
```

Use these two input records.

```jsonl
{"case_id":"release/001","prompt":"Return A","expected":"A"}
{"case_id":"release/002","prompt":"Return B","expected":"B"}
```

InvarLock verifies the source SHA-256 before parsing, preserves line order,
selects exactly the declared prefix, maps the named top-level text fields, and
builds canonical schedule bytes. A file with fewer lines than the declared limit fails. Omitting the limit
selects every line.

If `id_field` is absent, deterministic position IDs are generated as
`record/00000000`, `record/00000001`, and so on. Prefer durable source IDs when
they exist so you can find a failed record even after reordering a dataset.

The source may contain additional metadata fields. The declared ID, input,
expected-output and optional content mappings enter the schedule; unmapped
metadata does not. See the [dataset mapping contract](evaluation-request.md#dataset-for-a-run)
for authenticated media inputs. Preserve any separate
provenance, licenses or adjudication records needed to justify the selection.

## Inspect the prepared schedule<span id="canonical-prepared-schedule"></span>

The prepared contract is
[`invarlock/runtime-behavioral-schedule-v1`](https://github.com/invarlock/invarlock/blob/main/contracts/runtime_behavioral_schedule.schema.json).
The prepared schedule for the first case is shown with indentation for readability.

```json
{
  "dataset_identity": {
    "config_name": "evaluation-records-jsonl-v1",
    "dataset_name": "release-regression",
    "provider": "local",
    "revision": "b5f0e5d36c35609a190fc411da56c7624d6378a8e1f646c30fe9776b954662ce",
    "split": "validation"
  },
  "format_version": "invarlock/runtime-behavioral-schedule-v1",
  "records": [
    {
      "expected_output": "A",
      "input_parts": [
        {
          "kind": "text",
          "role": "prompt",
          "sha256": "577b00dc694a427d676d63076c8bb19ff06800e09242cf3f078c3c8580c1c367",
          "text": "Return A"
        }
      ],
      "input_sha256": "99997ee448561eff2f1ca7635038e8ca56ec584c1a968b8ca8803bee4551538b",
      "record_id": "release/001"
    }
  ],
  "task": "text_causal"
}
```

Canonical schedule JSON uses UTF-8, recursively sorted keys, compact separators,
finite numbers, and no trailing newline. Run mode prepares it inside the
transaction. Import mode instead requires the canonical file at both
`comparison.dataset` and `execution.schedule`.

The engine recomputes all three digests.

```text
text_part.sha256 = SHA-256(UTF-8(text_part.text))
input_sha256 = SHA-256(canonical JSON of ordered input_parts)
schedule_sha256 = SHA-256(canonical schedule bytes)
```

The normalized request preserves the source digest and field mapping. The
prepared schedule binds the resulting dataset identity, order, inputs, targets,
IDs, and selection. Both are included in the signed evidence transaction.

The source and prepared schedule each have their own size check.

| Boundary | Limit |
| --- | ---: |
| Local JSONL source or canonical schedule | 16 MiB |
| Selected records | 1 to 10,000 |
| `record_id` | 256 characters |
| Text in one input part | 65,536 characters |
| Input parts per record | 64 |
| `expected_output` | 65,536 characters |
| Dataset name | 512 characters |
| Split | 128 characters |

Record order is semantic. Baseline and subject observations must contain the
same IDs in exactly schedule order and repeat each corresponding input digest.
Pairing by position under different IDs, dropping errors, or sorting after
execution is rejected.

## Select cases for the schedule<span id="curate-the-finite-schedule"></span>

Check the following details for each selected record.

| Field | Review question |
| --- | --- |
| ID | Is it stable, unique, and meaningful outside array position? |
| Input | Is this the exact prompt and template both sides should receive? |
| Expected output | Is literal equality or teacher-forced scoring appropriate? |
| Source identity | Can the decision owner explain where the bytes came from? |
| Category metadata | Is coverage of the intended release behavior documented outside the schedule? |

Check for duplicates, training overlap, ambiguous labels and repeated
tuning on the same prompts. Compare the task mix and prompt templates
with those used in production. Keep source IDs for cases that share a
document or conversation. A unique record ID alone cannot show that
two observations are independent.

## Paired intervals by metric<span id="metric-specific-paired-intervals"></span>

For exact match the current paired 95% Newcombe interval measures
the change in accuracy in percentage points. The policy checks its
lower endpoint. The report counts gains, losses and both kinds of ties.
The two-sided McNemar probability describes the evidence against
equal marginal accuracy and has no role in acceptance.

Replay uses `newcombe_hybrid_score_paired_v1` for historical
`invarlock/comparison-report-v1` reports. Reports v2 and v3 use
`newcombe_hybrid_score_paired_v2`. Keep the original format and method
when checking old evidence.

For exact match, policy may also set `minimum_side_accuracy` to a finite value
from 0 through 1. Both arithmetic side means must meet the floor. The v3 report
records each observed mean and result in `side_accuracy`; this requirement is
combined with the paired-delta bound and any sample qualification. V1 and v2
reports cannot carry this field.

Normalized NLL uses paired resampling. The endpoints here illustrate the
output format. They are independent of the policy examples that follow.

```json
{
  "method": "paired_percentile_bootstrap_sha256_v1",
  "scope": "authenticated_schedule",
  "interval_mass": 0.95,
  "replicates": 2048,
  "lower": 0.0,
  "upper": 2.5
}
```

For each replicate and draw, InvarLock derives an index from SHA-256 of the
authenticated schedule digest, replicate number, and draw number. It resamples
schedule positions with replacement and recomputes the complete paired
comparison. Percentile endpoints are the linearly interpolated 2.5th and 97.5th
percentiles across 2,048 values. A one-record schedule produces a point
interval.

The algorithm never separates one baseline score from its paired subject score.
Its result is deterministic across verifier replay and does not depend on a
platform pseudo-random-number generator.

The normalized-NLL interval measures stability under paired resampling of this finite
authenticated schedule. Because the selected records are not asserted to be an
independent random sample from a defined population, the interval is not a
population confidence interval. It does not establish representativeness,
statistical power, equivalence, non-inferiority, or production safety.

## Exact-match policy

```json
{"resolved_policy":{"metrics":{"exact_match":{"delta_min_pp":-2.0,"maximum_interval_width_pp":10.0,"minimum_record_count":400}}}}
```

For paired baseline and subject binary record scores:

```text
point_delta_pp = math.fsum(subject_i - baseline_i) / record_count * 100.0
pass when interval.lower >= delta_min_pp
  and record_count >= minimum_record_count
  and interval.width <= maximum_interval_width_pp
```

With this policy, the lower bound of the paired Newcombe 95% interval
must be at least `-2.0` percentage points. The report also counts improvements
and regressions and gives the exact two-sided McNemar probability. Neither
the probability nor the point estimate determines whether the bound passes.

The table assumes the count and width checks pass. The last two rows have
the same point estimate but lead to different decisions.

| Point delta | Interval | Lower bound compared with the floor | Metric check |
| ---: | ---: | --- | --- |
| `+1 pp` | `[-1, +3]` | Above `-2 pp` | Pass |
| `0 pp` | `[-2, +2]` | Equal to `-2 pp` | Pass |
| `0 pp` | `[-3, +3]` | Below `-2 pp` | Fail |

Set both optional controls together or omit both.

- `minimum_record_count` accepts integers from 1 through 10,000.
- `maximum_interval_width_pp` must be greater than 0 and at most 200.

A schedule of 400 records meets the example's count requirement. You can
check the 10-point width limit only after scoring. For the exact order of
operations in the point delta, see [arithmetic and replay](../assurance/decision-semantics.md#arithmetic-and-replay).

## Normalized-NLL policy

```json
{"resolved_policy":{"metrics":{"normalized_nll_per_utf8_byte":{"maximum_interval_width_ratio":0.05,"minimum_record_count":400,"ratio_max":1.05}}}}
```

For each record and side:

```text
record_nll = -logprob_sum / utf8_byte_count
point_ratio = arithmetic_mean(subject_record_nll) / arithmetic_mean(baseline_record_nll)
pass when interval.upper <= ratio_max
  and record_count >= minimum_record_count
  and interval.width <= maximum_interval_width_ratio
```

Every record has equal weight, regardless of target length. The baseline
mean must be positive, both on the full schedule and in every resample.
If even one sampled baseline mean is zero, the ratio is undefined and the
comparison stops. InvarLock does not silently discard that draw.

The metric asks how much loss the model assigns to the expected continuation
per UTF-8 byte. It cannot establish instruction following or user preference.

If specified, the minimum count and maximum ratio width must appear together.
Use an integer count from 1 through 10,000 and a positive width.

Each illustration assumes 400 cases. An upper endpoint equal to `1.05`
is allowed. The width must also be at most `0.05`.

| Point ratio | Interval | Width | Policy result |
| ---: | ---: | ---: | --- |
| `0.98` | `[0.96, 1.00]` | `0.04` | Pass |
| `1.03` | `[1.01, 1.05]` | `0.04` | Pass at the upper limit |
| `0.98` | `[0.96, 1.02]` | `0.06` | Fail on width |
| `1.01` | `[0.98, 1.05]` | `0.07` | Fail on width |
| `1.04` | `[1.02, 1.06]` | `0.04` | Fail on upper limit |

## Deterministic scorer-extension policy

An extension policy pins the scorer and its configuration. Substitute the
approved descriptor and configuration digests for the example values.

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

The request binding and policy pins must match exactly. The authorized scorer
maps each authenticated expected-output/output-text pair to one deterministic
higher-is-better value in `[0,1]`. Core owns the remaining arithmetic:

```text
baseline_mean = arithmetic_mean(baseline_record_scores)
subject_mean = arithmetic_mean(subject_record_scores)
delta_pp = math.fsum(subject_i - baseline_i) / record_count * 100.0
pass when interval.lower >= delta_min_pp
  and record_count >= minimum_record_count
  and interval.width <= maximum_interval_width_pp
```

The interval is the same deterministic 2,048-replicate paired
schedule-resampling method used for normalized NLL, but it recomputes the
percentage-point delta and uses its lower bound. Extension code cannot redefine
aggregation, direction, interval, or verdict semantics.

As with exact match, scorer count and percentage-point width controls are
optional but coupled and use the same ranges.

Core ships `invarlock.normalized_match`, `invarlock.numeric_tolerance`,
`invarlock.json_fields`, `invarlock.json_exact` and `invarlock.token_f1`. The CLI
enables these without installed-scorer authorization. SDK callers supply an
explicit registry. Separately supplied scorers, such as VQA answer normalization,
require explicit authorization. Executable SQL/code tests, model-based semantic similarity,
network services or externally assigned ratings, and external-model calls are outside this extension
contract. The built-in `metric: judge` has its own bounded collection, retained
measurement, analysis-policy and recipient contracts. Other judge summaries may
be attached as observations, which have no acceptance authority.

## Derived perplexity ratio<span id="derived-perplexity-interpretation"></span>

For normalized NLL, the report includes a token-weighted perplexity ratio
when both artifacts bind the same authenticated tokenizer and every pair has
the same positive target-token count. It is derived from authenticated target
log probabilities and records both side perplexities, their ratio, the
tokenizer digest, and total target-token count.

This derived measurement is an interpretation of the likelihood facts. It has
no policy threshold, interval, or verdict authority. If the tokenizer or token
counts are not comparable, the report records why the interpretation is
unavailable while the byte-normalized NLL decision remains well-defined.

## Approve and share the policy<span id="policy-provenance-and-handoff"></span>

Policy JSON contains exactly one entry matching the request's built-in metric
or `scorer_extension` binding. Keep it
small, reviewed, and immutable. Evaluation binds the exact policy bytes into
the evidence. Verification reads an independently distributed copy and
requires the same digest.

```text
policy review
    |
    +--> approved bytes --> evaluation request
    |
    +--> independent copy --> verifier input
```

Whitespace changes create different bytes even when parsed values are
equivalent. Distribute the approved file rather than recreating it. Keep a record of the policy digest, when it takes effect, the metric and its
limits, and why those limits are appropriate. Include the source digest,
field mapping, selection and prepared schedule digest. Define what to do at
the boundary, after a policy rejection and after an integrity failure.

Threshold selection remains an external decision. InvarLock proves which bytes
and rule were applied; it cannot prove that the chosen threshold or selected
schedule is scientifically or operationally sufficient.

## Preflight checklist

- [ ] JSONL bytes are frozen and their SHA-256 matches the request.
- [ ] Field mapping is correct; selected IDs are stable and unique.
- [ ] Source order, prefix limit, prompts, and expected outputs were approved
      before subject results were inspected.
- [ ] Both providers support the selected task and built-in or collection
      metric.
- [ ] An extension scorer, if selected, is explicitly authorized and its
      request and policy identity pins match.
- [ ] For normalized NLL, expected continuations are suitable for
      teacher-forced likelihood comparison and its limits are understood.
- [ ] Any displayed perplexity ratio is treated as a derived interpretation,
      not as a policy result.
- [ ] The policy contains only the matching metric block and correct threshold
      unit.
- [ ] If sample qualification is enabled, the minimum-count and matching
      maximum-width fields are both present, use the correct units, and express
      requirements justified before subject results are inspected.
- [ ] Everyone using the result understands which interval bound controls the
      verdict.
- [ ] A preflight count pass is not described as a precision pass; interval
      width remains pending until execution.
- [ ] The verifier has an independently distributed, byte-identical policy.
- [ ] Representativeness, contamination, repeated-tuning, and operational
      limitations are recorded outside the bundle.

Continue with [Decision rules and calculations](../assurance/decision-semantics.md) for the
exact arithmetic and [Pairing and replay](../assurance/pairing-and-replay.md)
for record-level enforcement.

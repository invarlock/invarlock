# Captured evaluation limits<span id="evaluation-capacity"></span>

> **Reference**
>
> **Surface:** Size and work limits for captured evaluation and replay.
>
> **Stability:** These limits are part of the public core contract.
>
> **Use this page when:** Checking whether inputs fit or setting replay
> budgets for a recipient.

Captured evaluation checks inputs and planned work before scoring. The
recipient checks the work allowance again before replay. The completed report
and pack must also fit their byte limits. Preflight cannot predict their
exact size. Native runtime limits apply separately.

## Input and evidence limits

The table covers captured comparisons of recomputed scores, recorded scores
and normalized NLL. Captured `metric: judge` allows 128 MiB per run and
384 MiB across both runs, the recipe and any imported measurements. Its
[judge plan, trial and collection limits](judge-measurements.md#operational-bounds-and-measured-reference-workload)
govern the work. The bootstrap allowance does not apply to judging.

| Bound | Captured limit |
| --- | --- |
| Records per run / planned case set | 50,000 |
| Metrics / metadata slices | 16 / 16, plus overall scope |
| Record IDs, metric names and slice names | 128 characters each, no ASCII control characters |
| Metadata values / error messages | 4,096 characters |
| Record score or metadata maps | 100 properties |
| Authored or normalized request | 1 MiB |
| Canonical run, planned case set, policy or comparison payload | 128 MiB each |
| Manifest, checksums, or signature control file | 64 KiB each |
| Complete pack inventory | 384 MiB, including control bytes |
| External signed verification receipt | 1 MiB |
| Default complete comparison work | 102,400,000 planned bootstrap draws |

## Bootstrap work limit

Set `--max-bootstrap-draws` independently on `evaluate` and `verify`. Each
caller supplies a nonnegative integer. Before scoring, the comparison counts
each pair once overall and once for each slice it matches. Multiply that sum
by 2,048 and by the number of metrics that use resampling.

| Metric kind | Planned draws per pair in each scope |
| --- | ---: |
| `exact_match`, `normalized_match`, `numeric_tolerance`, `json_exact` | 0 |
| `json_fields`, `token_f1`, `recorded`, `normalized_nll_per_utf8_byte` | 2,048 |

For example, 40,000 pairs overall plus two overlapping slices of 10,000
pairs each cost 122,880,000 planned draws for one recorded metric. That
exceeds the default. Adding an exact-match metric requires no extra draws.
Missing scores and constant differences do not reduce the planned charge.

Use `evaluate --preflight --json` with the request and signing mode to compare
`required_bootstrap_draws` with `max_bootstrap_draws` before scoring. A budget
refusal exits `2` without a new pack or receipt. It leaves the comparison
incomplete and says nothing about policy or integrity. Retry with an allowance
the host can support. Raising one caller's limit leaves the other caller's
limit and signed policy unchanged. SDK `None` removes only the local work limit.

### Resampling large comparisons

When a scalar metric has at least 4,096 pairs with varying score differences,
InvarLock can use NumPy to select bootstrap samples if it is already installed.
The standard installation uses Python and needs no extra configuration.
Both paths use the same sequence of draws, reject the same out-of-range
values and sum each sample in the same order. The interval, the 2,048
replicates and the planned work limit stay the same. Each slice is handled
independently.

## Memory use and oversized inputs

These limits cover serialized bytes and planned work. Peak process memory
can be higher. Captured readers check the file's allowance, read at most its
observed size plus one byte, and recheck descriptor/path identity and length.
This avoids allocating against the full allowance for a small file. Parsed
objects, validation, statistical work and rendering can require additional
memory. Reducing the read allocation does not raise any contract limit.

Per-role and aggregate byte checks apply to physical bytes as well as bounded
canonical serialization. Oversized missing-ID arrays are refused before costly
comparison work, and diagnostics are bounded. Do not drop cases, truncate IDs,
or change policy to bypass capacity errors. Native runtime schedule, evidence,
and resource ceilings remain separate and unchanged.

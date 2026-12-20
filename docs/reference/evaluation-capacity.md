# Captured evaluation limits<span id="evaluation-capacity"></span>

> **Reference**
>
> **Surface:** Size and work limits for captured evaluation and replay.
>
> **Stability:** These limits are part of the public core contract.
>
> **Use this page when:** Checking whether inputs fit or setting replay
> budgets for a recipient.

Captured evaluation enforces bounded input, record, artifact, and comparison
sizes before doing statistical work. The verifier also charges the complete
planned replay budget before evaluating a metric. These limits protect the
recipient process and are independent of native runtime resource limits.

## Input and evidence limits

The table and bootstrap controls below apply to captured exact-match/NLL and
deterministic multi-metric comparisons. Captured `metric: judge` shares the
128 MiB per-run and 384 MiB combined-input ceilings but uses the separate
[judge plan, trial and collection limits](judge-measurements.md#operational-bounds-and-measured-reference-workload).
Its statistical work is governed by the judge plan; `--max-bootstrap-draws`
does not apply to judging.

| Bound | Captured limit |
| --- | --- |
| Records per run / planned case set | 50,000 |
| Metrics / metadata slices | 16 / 16, plus overall scope |
| IDs and short labels | 128 characters, no control characters |
| Metadata values / error messages | 4,096 characters |
| Record score or metadata maps | 100 properties |
| Authored or normalized request | 1 MiB |
| Canonical run, policy, or comparison payload | 128 MiB each |
| Manifest, checksums, or signature control file | 64 KiB each |
| Complete pack inventory | 384 MiB, including control bytes |
| External signed verification receipt | 1 MiB |
| Default complete comparison work | 102,400,000 planned bootstrap draws |

## Bootstrap work limit

Use `--max-bootstrap-draws` on `evaluate` and independently on `verify` to select
each caller's integer allowance. The complete metric/slice schedule is charged
before the first scorer call, including overlapping slices. Preflight reports
required work without computing scores. Exceeding a budget exits `2` without a
new pack or recipient receipt; it is incomplete verification, not a policy
decision or integrity finding. Retry with a reviewed adequate allowance. Raising
the evaluation allowance does not raise the verifier allowance or change signed
policy. SDK `None` explicitly removes only this local work limit.

## Memory use and oversized inputs

These ceilings bound serialized material and planned work, not peak process
memory. Captured readers check the file's byte allowance, read at most its
observed size plus one byte, and recheck descriptor/path identity and length.
This avoids allocating against the full allowance for a small file. Parsed
objects, validation, statistical work and rendering can require additional
memory; reducing the read allocation does not raise any contract limit.

Per-role and aggregate byte checks apply to physical bytes as well as bounded
canonical serialization. Oversized missing-ID arrays are refused before costly
comparison work, and diagnostics are bounded. Do not drop cases, truncate IDs,
or change policy to bypass capacity errors. Native runtime schedule, evidence,
and resource ceilings remain separate and unchanged.

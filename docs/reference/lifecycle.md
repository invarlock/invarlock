# Evaluation lifecycle and failures<span id="evaluation-lifecycle-and-failure-boundaries"></span>

> **Reference**
>
> **Surface:** What each transaction reads, writes and leaves behind on
> failure.
>
> **Stability:** The documented behavior of `evaluate`, `verify` and `report`
> is public.
>
> **Use this page when:** Finding where a run stopped, checking which files to
> expect or planning a retry.

This page follows native exact match, normalized NLL and deterministic
scorers. An evaluation can publish a policy rejection. A verifier can
then authenticate that rejection. A successful report only tells you
that rendering completed.

| Stage | Result |
| --- | --- |
| Load and run or import | The engine checks inputs, prepares the schedule and obtains both sides' observations. |
| Compare and publish | The engine derives the paired report, signs the manifest and publishes one complete directory. |
| Verify | A recipient checks the pack against independent expectations and signs a separate receipt. |
| Report | A reader can render the same pack before or after verification. |

For [captured results](../user-guide/captured-results.md), complete runs
and request digests replace native model and runtime expectations.
[Judge collection](judge-measurements.md) uses a private resumable workspace
and its own publication and recipient rules. A native judge retains the
runtime capture.

## 1. Load the request

The request loader applies the following checks.

- accepts one JSON-compatible YAML object no larger than 1 MiB;
- rejects aliases, tags, duplicate keys, merge keys, include-like directives,
  non-canonical scalars, excessive depth, and excessive node count;
- anchors every file reference beneath the real request directory;
- rejects absolute, URL, traversal, backslash, symbolic-link, and unsafe path
  components; and
- checks provider availability and metric capability.

The transaction repeats no-follow reads later and detects inputs that change
while being read. Request validation is therefore not the only filesystem
check.

## 2. Execute or import

### Run mode

Run mode requires an artifact `path` for each side and a digest-pinned local
JSONL dataset object. InvarLock preserves source order, resolves or derives
record IDs, authenticates each input, and prepares the canonical schedule. The
caller supplies runtime resources separately from the request. The host CLI
launches one independently pinned Docker or Podman worker for each side. Each
worker receives only its read-only job, canonical schedule, artifact, and
closed support resources, plus one isolated writable output directory. It emits
a report, runtime manifest, artifact identity, provider receipt, scoring
observation, and canonical runtime configuration. The host authenticates those
six files before deriving or signing the comparison.

If either side cannot produce complete strict evidence, the overall evidence
destination is not published.

For each side, provider execution follows one lifecycle:

1. validate the closed runtime spec;
2. authenticate the artifact and caller-owned resources;
3. open a session inside the strict runtime context;
4. score the canonical schedule in order;
5. obtain a provider receipt bound to the completed observation;
6. write and authenticate the side report and runtime manifest; and
7. close the session on success or failure.

Two CPU workers may run in parallel. Two workers assigned to different explicit
CUDA indexes may also run in parallel. Generic CUDA selection, the same explicit
CUDA index, and a CPU/CUDA pair run sequentially to avoid GPU contention.
Pairing depends on the authenticated schedule and record IDs, not on worker
concurrency.

### Import mode

Import mode requires, for both sides, an artifact identity, provider receipt,
scoring observation, runtime-side report, runtime manifest, and runtime config.
It also requires the canonical schedule and paired-record file.

The engine does not trust imported aggregates. It reproduces artifact identity
from the request/provider, authenticates receipt and runtime bindings, derives
paired records from observations and the schedule, and requires the imported
paired file to be canonical and exactly equal to that derivation.

Run and import therefore converge on the same bundle and verifier semantics.

| Required import material | Fresh verifier/evaluator action |
| --- | --- |
| Artifact identity | Reproduce through the selected provider and request spec |
| Provider receipt | Validate capabilities, artifact, settings, device, image, and observation binding |
| Scoring observation | Validate canonical bytes, schedule binding, record order, and facts |
| Side report | Reconstruct exactly from authenticated sidecars |
| Runtime manifest/config | Recheck strict runtime and sibling digests |
| Paired records | Re-derive from schedule and both observations, then require exact equality |

## 3. Derive the comparison

Both observations must match the schedule's ordered IDs and input digests.
The engine derives record scores, means, the change and its paired interval.
A lower limit applies to exact-match and extension score changes. An upper
limit applies to the normalized NLL ratio. Any configured count, width and
side-accuracy checks must also pass.

The comparison ID depends on the normalized request, both artifact
identities, schedule, policy, runtime digests and paired records. Repeating
the same inputs can produce the same ID. Use a separate attempt ID when
tracking retries.

New comparisons use `invarlock/comparison-report-v3`. Verification uses
the original calculation for a v1 or v2 report. See
[decision rules and calculations](../assurance/decision-semantics.md).

## 4. Publish once

Publication validates the complete candidate in a private staging directory,
writes canonical payloads and checksums, signs the manifest, and atomically
renames the directory into place. The destination and a sibling publication
lock are no-clobber. Only a completed staged tree is renamed into place. If a
publication check observes a changed path, the operation fails; completed or
competing output, or private staging, may remain for inspection. Cleanup does not
recursively remove a replacement at an old staging name.

Published permissions are read-only, and all later outputs remain external.
See [Evidence artifacts](artifacts.md) for the exact inventory.

The atomic rename protects visibility, while checksums, the signed manifest,
and later snapshot verification protect integrity. Read-only permissions are
defense in depth; they are not accepted as cryptographic proof.

## 5. Verify independently

Supply independent artifact digests for both models, the schedule digest,
the exact policy, both runtime digests and the expected evidence signer.
If either provider is `llama_cpp`, also supply the approved normalized-request
digest. The verifier needs its own identity and signing key.

A completed native verification writes a signed receipt outside the pack.
It can record an intact comparison that failed policy, or an integrity
failure. A structural error can prevent receipt creation altogether.
Check the command status and the receipt contents separately.

Receipt and report files are written in private staging, synchronized, and
published without replacing an existing destination. A synchronization or path
check failure after publication can leave a completed or competing file even
though the command failed. Inspect and authenticate any retained evidence, and
choose a new destination for a retry; file presence alone does not establish
successful verification.

Verification snapshots the submitted pack before replay so subsequent reads
refer to the same regular-file inventory. It validates syntax and signatures
before depending on semantic content, then reconstructs identities, pairings,
scores, interval, report, and policy decision under the independent anchors.

## 6. Render the authenticated report

For a native pack, `report` checks integrity and the embedded signature,
then reads the canonical report. It does not replay the entire comparison.
Request HTML, Markdown, JUnit or JSON findings as needed, or use
[package mode](cli.md#report) for a client review.

The writer checks destinations together before writing individual files.
A later failure can leave earlier completed files. The v2 rendering result
lists these in `written_outputs`.

## Failure classification

| Boundary | Representative failure | Result |
| --- | --- | --- |
| Request | Unsafe path, unknown field/provider, unsupported metric | No execution, no bundle |
| Runtime | Missing worker image, unpinned image, network enabled, incomplete side result | No bundle |
| Import | Sidecar mismatch, records not equal to derivation | No bundle |
| Publication | Destination exists, signing fails or the parent changes | No partial pack is published. Inspect any complete, competing or staged output. |
| Verification integrity | Signature, checksum, inventory, runtime, pairing, or report mismatch | Nonzero; rejection receipt when verification completed |
| Verification policy | Replayed report verdict is `fail` | Integrity may be true, but command is nonzero and receipt records failure |
| Reporting | Unauthenticated or malformed bundle, existing destination, later write failure | No bundle mutation; earlier completed outputs may remain after a later write failure |

Retries should use a new output or receipt path after correcting the underlying
input. InvarLock never treats overwriting an earlier result as a retry.

## Transaction outputs

The statuses below apply to native directory packs. See the
[CLI exit rules](cli.md#exit-and-write-behavior) for other workflows.

| Native result | Exit and files to check |
| --- | --- |
| Evaluation publishes | `0` by default. The pack contains the recorded verdict. With `--fail-on-policy` a rejection returns `7` and an unavailable verdict returns `2`. The pack remains. |
| Evaluation fails before publication | Nonzero. No new evidence directory. |
| Publication or finalization fails | Nonzero. Inspect any retained output before retrying. |
| Verification accepts | `0`. Read the signed success receipt. |
| Verification completes a policy rejection | `7`. The signed receipt records the rejection. |
| Verification fails an integrity check | Nonzero. A completed verification can still write a signed rejection. |
| Verification cannot complete | Nonzero. There may be no receipt. |
| Reporting succeeds | `0`. Inspect the requested outputs, even if the evidence describes a rejection. |
| Reporting fails | Nonzero. Earlier completed files may remain. |

Verification and reporting leave the evidence directory unchanged.

For forensic retention, preserve the immutable pack and any external signed
receipt together. Do not modify either to add annotations; store operator notes
as separate records that identify their target by manifest or receipt digest.

## Related documentation

- [Architecture](architecture.md) defines the component and trust boundaries
  behind each lifecycle stage.
- [Command-line interface](cli.md) maps transaction outcomes to public exit and
  write behavior.
- [Evidence artifacts](artifacts.md) describes the directory published at the
  evaluation boundary.
- [Reports and receipts](reports.md) interprets success and rejection outputs.

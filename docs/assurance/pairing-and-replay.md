# Pairing and replay

> **Assurance note**
>
> **In plain language:** Check that the two sides answer the same cases.
> Also check that the comparison includes all the cases you planned.
>
> **Question:** Which changes to order, inputs or measurements invalidate
> a comparison?
>
> **Decision use:** Diagnose a mismatch or an incomplete result before
> interpreting a score.
>
> **Evidence:** The approved schedule or case set, both sets of observations,
> the derived pairs and the replayed report.

| Workflow | What must match and what can go wrong |
| --- | --- |
| Native pack v1 | Match the ID and input digest at each schedule position. A missing or failed observation prevents pairing. |
| [Captured comparison](#captured-records-and-judge-trials) | Match unique IDs, inputs, expected values and metadata in any export order. A missing ID breaks pairing. A retained case with a missing measurement can leave a metric inconclusive. |
| [Bounded judge](#judge-trials) | Match every planned side and repetition to its frozen case. An omitted slot fails validation. A correctly recorded incomplete trial leaves the analysis inconclusive. |

The next sections describe native exact match, normalized NLL and deterministic
extensions.

## Notation

For each schedule position $i$ from $1$ through $n$, write $r_i$ for the
unique record ID, $q_i$ for the ordered input parts and $y_i$ for the expected
output. Let $H$ denote SHA-256 and $C_0$ the contract's canonical JSON bytes
without a final line feed.

- `input_sha256` covers the ordered parts of one input, $h_i = H(C_0(q_i))$.
- `schedule_sha256` covers the complete schedule $S$, including its format,
  task, dataset identity and ordered records. Its value is $H(C_0(S))$.
- `aggregate_source_sha256` covers the full ordered observation record
  array $R_X$ for side $X$. Its value is $H(C_0(R_X))$.

These inputs use UTF-8, sorted object keys, compact separators, finite
numbers and preserved array order. Other document types specify their own
final line feed rules. Follow the versioned encoding for each document.

## Canonical schedule contract

The native schedule identifies one task,
the dataset provider, name, configuration, split and any required immutable
revision. Its `invarlock/runtime-behavioral-schedule-v1` format supports
1 to 10,000 records. Each record has a unique, safe
`record_id`, ordered input parts with at least one text part, their digest
and an `expected_output` containing at least one character other than whitespace.

Text parts carry inline text and its digest. Content parts bind a path-free
content ID, media type, byte length and digest. The loader rejects unknown
fields, unsafe names, duplicate IDs, invalid revisions and inconsistent input
digests.

The full schedule digest identifies the dataset material. Reusing the dataset
name or hashing just the list of IDs cannot establish the same schedule.
Exact match compares against the expected output. NLL scores that continuation.
Native judge prompts include the reference only when the plan selects
per-case reference mode.

## Required provider observations<span id="provider-observation-contract"></span>

Each provider observation names the provider, artifact-identity
digest and schedule digest. The format is
`invarlock/runtime-scoring-observation-v1`. Each ordered record supplies
the ID, input digest, status and output or scoring facts. Verification
recomputes `aggregate_source_sha256` from the entire record array.

Provider receipts and runtime manifests link the artifact, observation,
provider implementation, execution settings, runtime image and device
claims. The `invarlock/runtime-side-report-v1` document binds the observation digest,
schedule, provider, artifact and record count.

## How the verifier builds pairs<span id="pair-derivation"></span>

For every schedule position the verifier checks all three conditions.

1. Both observation IDs equal $r_i$.
2. Both input digests equal $h_i$.
3. Both statuses are `ok`.

The resulting `invarlock/paired-records-v1` file contains each record's ID,
input digest, baseline and subject scores and a digest of each source
observation record. For normalized NLL the file also includes
`derived_measurements.perplexity_ratio`. Its status can be `unavailable`,
for example when token counts differ. The
[perplexity interpretation](decision-semantics.md#derived-perplexity-ratio)
has no policy threshold.

Verification reconstructs the complete canonical file and compares it with
the stored pairs. It then rebuilds the report, including the paired interval,
configured qualification checks and decision.

## Examples of pairing failures<span id="worked-mismatch-examples"></span>

Suppose the approved native schedule is `[A, B, C]`.

| Observations | Why native pairing fails |
| --- | --- |
| `[A, C, B]` | Correct IDs in the wrong order |
| `[A, C]` | Missing scheduled record `B` |
| `[A, B, C, C]` | Duplicate and extra record |
| `[A, B, C]` with a changed input digest for `B` | Input differs from the schedule |
| `[A, B, C]` with an error for `B` | Required observation failed |
| Correct records with a different `schedule_sha256` | The provider bound another schedule |

The verifier does not sort, truncate or take the intersection to produce
a usable subset.

## Native run and import equivalence

Run mode asks installed providers to authenticate and score both artifacts.
Import mode accepts complete provider evidence produced elsewhere. Both use
the same pair derivation, canonical comparison report and
`invarlock/evidence-pack-v1` publication path. Imported paired records must
match the pairs derived from the imported observations.

Native judge run and import modes reuse provider capture. They publish
separate judge evidence binding the frozen answers, trial plan and retained
measurements. See the [evaluation request guide](../user-guide/evaluation-request.md)
and [provider contracts](../reference/contracts.md#provider-contracts).

## Captured records and judge trials

### Matching records and checking coverage

Captured runs pair by unique ID. The comparator sorts by ID and checks the
canonical bytes of `input`, `expected` and `metadata` for each pair. A text
projection also retains the original input and context binding.

Suppose the planned cases were `A`, `B` and `C`.

| Baseline | Subject | Pairing result |
| --- | --- | --- |
| `A, B, C` | `C, A, B` | Same cases can pair. Changing export order changes the complete-run digest. |
| `A, B, C` | `A, C` | Pairing fails because `B` is missing on one side. |
| `A, C` | `A, C` | Both exports agree. Only checking against the original plan reveals the shared omission. |

To enforce the plan, freeze the IDs, inputs, expected values and metadata
**before collection** with `freeze_case_set`. Put its `case_set_digest`
in the policy as `expected_case_set_digest`. The comparator checks both
runs against that digest. Pin the complete runs separately to bind outputs,
source facts and original record order. See
[policy and identity](../reference/evaluation-records.md#policy-and-identity).

### Missing measurements and wrong answers

A retained error on either side, a missing recorded score or absent required
likelihood facts cause `insufficient_evidence` for the affected metric and
scope. Check `missing_ids`. The row has no means or interval. Its count
includes the missing cases.

A present answer can instead earn a low score. For example, malformed JSON
earns zero under `json_fields`. If the JSON parses, a selected field
that is missing or cannot be encoded loses only its share. See the
[scoring example](decision-semantics.md#captured-scores-and-slices).

### Judge trials

Judge replay binds frozen runs, the case set, the case-to-unit mapping and
every planned case, side and repetition. It checks attempts and parses
against retained responses. An omitted slot or inconsistent parse fails
validation. A valid record of an incomplete trial yields
`insufficient_evidence` without an interval. Extra favorable trials cannot
replace the missing measurement.

Repetitions are averaged within cases and cases within units. Review the
declared units against actual documents, sessions or subjects. Distinct
labels alone cannot establish independence. See
[judge statistical scope](../reference/judge-measurements.md#statistical-scope).

## Replay guarantees and limits

Native replay checks the signed identities, runtime declarations, schedule,
order, provider observations, derived scores and report against the verifier's
approved inputs. Captured verification pins complete runs and the normalized
request. Judge verification also checks the plan, measurements and analysis.

A consistent set of signed records can still misrepresent what ran. Seek
independent execution attestation for a claim about the original execution.
Use a [controlled rerun](reproducibility.md#rerun-controls) to assess
whether a result repeats.

## Selection assumptions

Fix the target behavior, sampling frame, split, records, answers and policy
before inspecting results. Retain unsuccessful attempts. Issue new evidence
for changed schedules or policies.

Pairing answers whether the cases match. It does not establish independent
observations. In a [worked example](../user-guide/captured-results.md#check-for-repeated-cases),
copying 100 pairs under new IDs changes a captured decision from
`regression` to `pass` with no new questions. The report checks supplied
source fields for incomplete coverage and repeated IDs. Warnings do not
change the sample size, weights or interval. Review the source grouping
before drawing conclusions beyond the fixed cases.

See the [schedule loader](https://github.com/invarlock/invarlock/blob/main/src/invarlock/core/runtime_provider/behavioral_schedule.py)
and [evidence pack contract](https://github.com/invarlock/invarlock/blob/main/src/invarlock/evidence_pack_contract.py).

## References

- [RFC 8259: The JavaScript Object Notation Data Interchange
  Format](https://www.rfc-editor.org/info/rfc8259/), Internet Standard, 2017.
- [RFC 8785: JSON Canonicalization Scheme](https://www.rfc-editor.org/info/rfc8785/),
  2020. InvarLock uses its own versioned canonical profile and does not claim
  RFC 8785 conformance.
- National Institute of Standards and Technology,
  [Secure Hash Standard](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.180-4.pdf),
  2015.

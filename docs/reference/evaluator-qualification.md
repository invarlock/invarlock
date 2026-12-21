# Evaluator qualification

> **Reference**
>
> **Surface:** The four qualification contracts, `invarlock-qualify-evaluator`
> and `invarlock.engine.qualify_evaluator_export`.
>
> **Stability:** The v1 qualification formats have closed schemas.
>
> **Use this page when:** Integrating an evaluator or checking which versions,
> entry points and metrics were exercised.

Use `qualify_evaluator_export` to check a normalized export against an
independent schedule and the evaluator's declared scoring rule. The core
reads files without loading the evaluator SDK. The example runners call the
upstream tools and prepare those files.

A matrix row covers the named version, entry point and retained metric. It
does not make the evaluator a built-in plugin. For a comparison of two runs,
use the [captured workflow](../user-guide/captured-results.md). It supports
additional metrics, slices and dedicated parsers for native JSON exports.

## Capture for exact match, likelihood and judge scoring

Dedicated native mappings cover all 19 ecosystems below. Export supported JSON
cases, reports, prediction tables or attempts from your existing environment,
then import them with `adapter: evaluator-native-json`. The optional installed
`invarlock.engine.export_evaluator_result` helper prepares a common envelope for
`adapter: evaluator-json` when SDK/core dependencies permit co-installation.
Every profile uses the same captured `evaluate`, independent `verify` and
`report` flow, with per-case metadata slices and attributed numeric metrics when
supplied. Recipients need no evaluator SDK or account. The
[native shape recipes](https://github.com/invarlock/invarlock/blob/main/examples/evaluator-qualification/maintained/CAPTURE.md#dedicated-native-shapes)
and [public API example](evaluation-records.md#dedicated-evaluator-exports)
describe the capture boundary. Canonical JSON, generic JSONL and the existing
Inspect, Harness, Promptfoo and Langfuse parser names remain available.

Separate the different kinds of evidence when choosing an integration.

| Evidence | What it exercises | Limit |
| --- | --- | --- |
| Historical qualification matrix | 17 deterministic per-record profiles and two observation-only profiles | MLflow aggregates and Garak detector summaries cannot supply missing rows. |
| Native and envelope import tests | Retained answers and likelihoods plus synthetic judge calls, in 19 profiles | Changing the export shape does not produce new measurements. |
| Pinned SDK checks | Upstream data objects, serializers, local API calls and a separately installed recipient | Wrapper fields required for serialization add no model observations. |
| Retained model campaigns | Actual callbacks, model runs, signed comparisons and offline replay | Results cover only the specified versions, cases and configurations. |

New MLflow prediction tables and Garak attempts can supply per-case facts
when the actual rows are available. The historical summaries retain their
original observation-only status.

The [Mistral 7B campaign](https://github.com/invarlock/invarlock/blob/main/examples/integrations/evaluator-live/references/mistral-7b-sentinel/README.md)
ran two models through 19 evaluator profiles on eight fixed cases, giving
304 model executions. The cases cover narrative continuation, answerable
questions and unanswerable questions. Two import routes and three scorers
give 114 primary comparisons, including 38 judge comparisons. The
[judge companion](https://github.com/invarlock/invarlock/blob/main/examples/integrations/evaluator-live/references/mistral-7b-sentinel/judge-README.md)
also retains controls and the original blocked attempts.

The [priority workflows](https://github.com/invarlock/invarlock/blob/main/examples/integrations/evaluator-live/references/priority-workflows/README.md)
ran Inspect, Harness, Promptfoo and Langfuse on 64 local and eight controlled
HTTP cases per model, giving 576 fresh case requests. Some
[judge controls](https://github.com/invarlock/invarlock/blob/main/examples/integrations/evaluator-live/references/priority-workflows/judge-README.md)
reuse the earlier eight-case captures. Four stop-and-resume checks preserved
the original checkpoint bytes.

| Retained campaign | Exact-match and NLL packs | Judge packs including controls | Judge observations |
| --- | --- | --- | --- |
| Mistral 7B, 19 profiles | 76 regressions | 52 insufficient evidence | 992 ratings and 32 blocked attempts |
| Priority workflows, four profiles | 32 regressions | 24 insufficient evidence | 1,288 ratings and 184 scheduled trials without a call in budget controls |

Independent replay reproduced these adverse and inconclusive outcomes.
The 184 packs exercise the integrations. They cannot establish production
quality, arbitrary cloud API support or hosted evaluator storage behavior.

InvarLock owns the selected scorer. Exact match requires string answers and
references. Judge requires task and answer text plus a declared recipe and
retained judge calls. A scalar rating is insufficient. Structured task
inputs require an explicit text projection that preserves the original facts.
Per-case judge references are opt-in and stay separate from the model input.
Normalized NLL requires typed reference-continuation log probabilities, byte and
token counts and bound source, evaluated subject, configuration and tokenizer
identities.
Naming an evaluator cannot supply these facts.

The [Mistral 7B likelihood reference](https://github.com/invarlock/invarlock/blob/main/examples/captured-results/references/mistral-7b-likelihood/README.md)
retains actual baseline-to-Instruct measurements for 400 paired narrative
continuations, both model identities, and signed evaluation and independent
recipient replay. The smaller [Harness likelihood control](https://github.com/invarlock/invarlock/blob/main/examples/captured-results/references/harness-likelihood/README.md)
retains the earlier six same-model CPU pairs. Both establish their declared
measurement profiles. The 19-profile import tests adapt these facts and
source bindings to exercise the shared interface.

The installed gate also evaluates unchanged real Luna measurements from the
grounded-QA held-out study (422 cases, 2,532 ratings, pass) and corrected pilot
(40 cases, 240 ratings, insufficient evidence). Both complete preflight,
signed evaluation, independent verification, reporting and measurement-tamper
rejection. Their original canonical runs and policies remain bound to the
ratings. The gate reuses those measurements without collecting new ratings
for each evaluator. See the
[runnable real judge journey](https://github.com/invarlock/invarlock/blob/main/examples/integrations/evaluator-parity/README.md).

## Adapter support, replay and signed evidence<span id="three-independent-status-axes"></span>

The repository does not assign one cumulative “integration level.” Support,
replay authority, and retained transaction evidence answer different questions
and cannot safely substitute for one another.

| Axis | Values | What to check |
| --- | --- | --- |
| Adapter support | `maintained_adapter` or an external adapter | Who maintains the source-specific runner, dependency lock and upstream entry point |
| Replay authority | `deterministic_per_record` or `observation_only` | Whether InvarLock can independently recompute and import ordered scores or only retain a bound summary |
| Signed OCI-journey maturity | Retained with a named corpus and record count, or `None retained` | Whether a model-running, signed `evaluate` → `verify` → `report` OCI transaction has completed and been retained as release evidence |

The stable qualification-result contract continues to emit
`outcome: qualified_for_import` with `authority: verdict_authority` for an
independently replayable result. It emits `observation_only` for both fields
when replay is unavailable. Those wire values do not claim that InvarLock
maintains the adapter or that a signed OCI journey has been demonstrated.

## Qualification matrix

The small conformance corpus contains one exact match and one mismatch.
It exercises the maintained entry points and both authority modes without
downloading a model or calling a hosted evaluator.

The independently replayable rows also execute against a retained 102-record
evaluation produced by the immutable `Qwen/Qwen3.5-0.8B` revision recorded in
the corpus. The model produced 61 exact matches and 41 mismatches. Each evaluator
scores all 102 model outputs through its real upstream entry point. InvarLock
then recomputes every score and replays all 102 normalized records through the
runtime-import authoring boundary.

Each row identifies a maintained evaluator entry point with retained upstream
execution. The file `matrix.json` records each source, version, authority and support
status.

LM Evaluation Harness and Inspect AI also have retained current-model OCI
journeys. Each ran Qwen3.5 9B over the same ordered 400-record MMLU-Pro
schedule. Harness also ran a Gemma 4 12B instruction-to-QAT comparison.
Inspect ran a separate Qwen3.5 0.8B deployment comparison on LAMBADA.
The other rows retain qualification and compatibility evidence without
claiming a native signed journey.

The compact evidence packs, signed verifier receipts, independent policies,
and builder-signed OCI attestations are retained under
`examples/evaluator-qualification/signed-transactions/` and replayed by
`make evaluator-qualification`.

The 400-item semantic suite is selected deterministically from a revision- and
hash-pinned
[TIGER-Lab MMLU-Pro dataset](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro).
It balances all 14 subject categories and answer labels A–J. Qwen and Gemma
prompts derive from those same semantic records using separately pinned
model-native no-thinking renderings. All three MMLU-Pro comparisons met
the maximum 10-percentage-point paired interval width declared in advance.
Their lower bounds nevertheless failed the −2 percentage point limit.

| Retained transaction | Baseline → subject | Paired 95% interval (pp) | Width (pp) | Required lower bound (pp) | Policy |
| --- | --- | --- | ---: | ---: | --- |
| Qwen3.5 9B, Harness | 55.5% → 53.0% | [−6.42, +1.43] | 7.85 | −2 | Reject |
| Qwen3.5 9B, Inspect | 55.5% → 53.0% | [−6.42, +1.43] | 7.85 | −2 | Reject |
| Gemma 4, Harness | 44.0% → 42.5% | [−3.84, +0.84] | 4.68 | −2 | Reject |
| Qwen3.5 0.8B, Inspect | 49.25% → 43.50% | [−8.99, −2.47] | 6.52 | −20 | Pass |

The [retained transactions](https://github.com/invarlock/invarlock/blob/main/examples/evaluator-qualification/signed-transactions/README.md)
use percentage points (pp) for the intervals. The deployment comparison
passed a different policy on a separate 400-case corpus. Its pass cannot
be compared directly with the MMLU-Pro rejections.

On the shared Qwen3.5 9B schedule, LM Evaluation Harness and Inspect AI
agree on every baseline and subject output and score across 800 side
records. That agreement adds no acceptance verdict. The shared-output
imports isolate scoring across the wider matrix. The signed transactions
also exercise the two frameworks' model execution paths.

The matrix represents the Microsoft PromptFlow lineage with Azure AI
Evaluation. The OpenAI Evals row uses an immutable source revision. A
[separate integration](https://github.com/invarlock/invarlock/blob/main/examples/integrations/openai-evals/README.md)
runs `basic.Match` from a versioned wheel derived from the pinned upstream
`evals==3.0.1.post1` wheel. It preserves upstream Python files and drops
the LangChain, NLTK and Snowflake connector requirements from the metadata.
That image has its own dependency identity and no retained signed OCI
transaction in the matrix.

The Harness and Inspect bridges retain native evaluator facts. Their build
attestations, worker protocol and adapters live in the examples. The core
checks evaluator-neutral runtime imports and signed transactions. Inspect's
pinned causal HF decoder uses authenticated boundary recovery. After checking
each evaluator's native events, InvarLock replays byte-exact equality for
the signed decision.

### Inspect literal-pair boundary

Fresh literal qualification uses the separate
`inspect-ai-literal-pairs-v1` profile in
`examples/evaluator-qualification/maintained/inspect-profile.json`.
Its pinned scorer is Inspect 0.3.254
`match(location="exact", ignore_case=False, numeric=False)` with one string
target. Inspect strips boundary whitespace and ASCII punctuation even with
these settings, so its native notion of exact matching can differ from literal
equality.

The supported domain is defined for each output/reference pair. Literal
equality must agree with equality after Inspect's boundary stripping. Equal
strings containing leading whitespace or punctuation remain supported, as do
distinct strings that remain distinct after stripping. Unequal strings that
collapse together, such as `" answer"` and `"answer"`, fail explicitly.
Array or multiple targets are outside this profile. Native score, answer and
explanation contradictions also fail before an export is written. The
independent qualification metric remains byte-exact equality.

Before scoring, the current runner checks the complete supplied public profile
against its local, source-bound definition. The package version, dependency
lock, runner bundle, upstream URL and authority must all agree. Even a matching
candidate package installation cannot reuse this profile identity. The runner
also freezes its inputs before scoring and publication.

Run the pinned 28-case differential corpus and a fresh qualification of the
retained 102 model outputs. The maintained Inspect environment pins
`agent-client-protocol==0.12.1` because this release imports `acp.helpers`.

```bash
uv run --isolated --no-project --with-requirements examples/evaluator-qualification/maintained/locks/inspect-ai.txt python examples/evaluator-qualification/maintained/inspect_differential.py --output /tmp/inspect-boundaries.json
PYTHONPATH=src python examples/evaluator-qualification/maintained/qualify_inspect.py --output /tmp/inspect-literal-qualification
```

Both output paths must be new. The differential covers boundary and internal
whitespace and punctuation, case, Unicode, empty outputs and multiple targets.
It reports semantic drift with exit 2 and always declares `authority: none`.
Running it with a candidate dependency version cannot promote that dependency
to a qualified profile. The fresh qualification command separately executes
the pinned upstream scorer and independently checks the resulting export.
This is scoring of existing outputs, without new model inference or a new
signed OCI transaction.

The separate artifacts under
`examples/evaluator-qualification/maintained/artifacts/inspect-ai-literal-pairs-v1/`
retain the 28-case observation, the fresh 102-record qualification and a source
hash manifest. All 102 scores and the normalized runtime-record digest agree
with the historical Inspect import, which had 61 matches and 41 mismatches.

The original `inspect-ai` profile, runner bytes, qualification artifacts and
signed transaction outcomes remain unchanged and replay under their original
identities. They are not relabeled as evidence for the new runner. The matrix
below continues to describe those retained identities.

### Current strict batch profiles

Fresh batch qualification uses the separately named `*-strict-batch-v1`
profiles in
`examples/evaluator-qualification/maintained/batch-profiles.json`.
These profiles preserve the original matrix's historical identities while
adding strict validation of the actual native rows.

| Evaluator | Pinned version | Current native path |
| --- | --- | --- |
| Promptfoo | 0.121.19 | Local echo provider with one string `equals` assertion |
| Evidently | 0.7.21 | `ExactMatch` descriptor over output and reference columns |
| Langfuse | 4.14.1 | Local experiment with one named Boolean equality callback |
| Azure AI Evaluation | 1.18.1 | Batch orchestration with explicitly mapped equality callback |
| Pydantic Evals | 2.18.0 | `EqualsExpected` with case identity and captured output in each input |

Each supported record has one string output and reference, and a unique ID in
the independent schedule order. Repeated prompts can carry different outputs
without overwriting one another. The runner rejects missing, duplicate,
extra or reordered native rows, changed references or outputs, wrong metric
configuration, score/detail contradictions, and aggregate substitution. Source
inputs are copied before execution so a later source edit cannot change which
records are exported. The complete supplied public profile must match its
local definition, including package identity, dependency and runner hashes,
upstream URL, and authority. Changing the installed package and supplied
profile together does not bypass this check.

Literal equality preserves case, whitespace, punctuation, Unicode and empty
strings. Promptfoo's echo path rejects an output ending in LF because the
pinned variable renderer removes one
final newline. Output or reference text containing template opening delimiters,
`file://` or `package:` is also rejected before execution. Leading whitespace
and internal whitespace remain supported. Multiple targets and non-string
outputs are outside all five profiles.

Run the Evidently boundary audit and separately qualify the retained model
outputs. Both use the maintained environment with pandas 3.0.6, which
provides the dtype helper this version of Evidently imports.

```bash
uv run --isolated --no-project --with-requirements examples/evaluator-qualification/maintained/locks/evidently.txt python examples/evaluator-qualification/maintained/batch_differential.py --provider evidently --output /tmp/evidently-boundaries.json
PYTHONPATH=src python examples/evaluator-qualification/maintained/qualify_batch.py --provider evidently --output /tmp/evidently-batch-qualification
```

Use the matching lock and provider name for the other Python evaluators.
Promptfoo runs the same commands with the repository Python environment and
requires Node.js with `npm` and `npx`. Its runner verifies the exact package
version and registry integrity in `locks/promptfoo.txt`. Every output path
must be new.

The CI capture test uses the same Promptfoo archive in a disposable
installation. It checks the archive against the registry integrity pin and
audits the production dependencies in `locks/promptfoo/package-lock.json`
for high and critical findings, excluding optional integrations. It then runs
`npm ci` with optional dependencies and install scripts disabled.
See `locks/promptfoo/package.json` for the dependency overrides. These apply
only to the SDK test environment. The differential and retained records still identify
Promptfoo 0.121.19.

The differential observation covers 34 boundary cases, including
explicitly unsupported inputs. It always has `authority: none` and returns
exit 2 for drift. A candidate Python environment can run this observation,
but the current qualification runner rejects a changed package/profile until
its definition and source bindings are deliberately reviewed.

The five separate directories under `maintained/artifacts/` retain actual
pinned executions, native row projections, source/artifact hash manifests,
and fresh 102-record qualifications. All five match the historical 102-score
vectors and runtime-record digests. These are new scorer executions over the
same captured outputs, without new model inference or signed transactions.
The historical matrix below is not evidence that arbitrary domains or newer
dependencies have been qualified.

### Current scalar profiles

For new scalar evaluations, use the `*-literal-scalar-v1` profiles in
`examples/evaluator-qualification/maintained/scalar-profiles.json` and the
`qualify_scalar.py` command. These profiles execute one native scalar call for
each immutable, scheduled input/output/reference pair. Their package version,
runner bundle, dependency declaration, scorer configuration and native module
content are checked before any score is exported. They validate the returned
numeric or Boolean type, metric name, success status and error fields where
the upstream API provides them. A scalar return value does not supply native
batch-row identity assurance.

| Provider name | Pinned version | Current literal domain |
| --- | --- | --- |
| `lm-evaluation-harness` | 0.4.12 | Explicit NumPy object arrays preserve trailing NUL characters |
| `deepeval` | 4.1.3 | Nonempty outputs with the same equality result before and after boundary-whitespace stripping |
| `ragas` | 0.4.3 | One string output and reference |
| `lighteval` | 0.13.0 | Full matching without normalization, excluding equal empty strings |
| `hugging-face-evaluate` | 0.4.6 | Content-bound metric file, excluding trailing-NUL equality collisions |
| `autoevals` | 0.3.0 | One string output and reference |
| `openevals` | 0.2.0 | One string output and reference, with a named Boolean result |
| `openai-evals` | 3.0.1.post1 | Literal match function and the locked source revision |
| `arize-phoenix-evals` | 3.3.0 | One string output and reference |
| `opik` | 2.2.7 | Explicit case-sensitive matching with tracking disabled |
| `trulens` | 2.9.0 | Named local literal-equality function through the upstream Metric wrapper |

The restrictions are defined per pair. Equal strings with leading whitespace
remain valid for DeepEval. An empty LightEval output with a different reference
remains a valid mismatch. Multiple references and non-string values are rejected
before native execution. Hugging Face Evaluate loads metric code separately
from its package, so the profile also binds that metric file's exact content
hash. OpenAI Evals additionally checks its installed source revision.

Run a boundary audit in a fresh working directory, then independently qualify
new outputs or the retained 102-record corpus.

```bash
repo_root="$PWD"
audit_dir="$(mktemp -d)"
cd "$audit_dir"
uv run --isolated --no-project --python python3.12 --with-requirements "$repo_root/examples/evaluator-qualification/locks/lm-evaluation-harness.txt" python "$repo_root/examples/evaluator-qualification/maintained/scalar_differential.py" --provider lm-evaluation-harness --output "$audit_dir/observation.json"
cd "$repo_root"
PYTHONPATH=src python examples/evaluator-qualification/maintained/qualify_scalar.py --provider lm-evaluation-harness --output /tmp/lm-literal-qualification
```

Choose the matching provider and lock for each row. The maintained Inspect,
batch and scalar commands use the invoking Python version and isolate the
Python evaluator dependencies from the calling environment. The upstream
output records the packages actually installed. A pinned evaluator version
alone does not fix every transitive dependency.
Use `make evaluator-scalar-semantics PYTHON=python3.12` to audit all eleven
providers in a temporary working directory with their matching dependency locks.
Pass `--cases cases.json --schedule schedule.json` to qualify a new evaluation.
Both inputs are frozen before execution, and the destination must be new.
Atomic publication refuses to replace even a directory created concurrently.

When changing an evaluator runner, rerun its boundary audit and qualification
in fresh directories. Compare the ordered native results, score vector and
record digest with the retained run. Keep the original inputs and the actual
environment of each execution. A new source digest on its own cannot establish
that a scorer ran.

The 39-case differential checks both historical and current native semantics,
including whitespace, case, Unicode, empty strings, multiple targets and NUL
characters. Its observations always have `authority: none`. The audit command
cannot qualify candidate package or module changes. Fresh
qualification separately enforces the complete current profile and returns
independently recomputed per-record results. All eleven retained current
profiles reproduce the historical 102-score vectors and runtime-record digest,
with 61 matches and 41 mismatches. Their source/artifact manifests and native
observations live in the corresponding `maintained/artifacts/` directories.
These executions reuse captured model outputs without new model inference or
new signed transactions.

<!-- evaluator-matrix:start -->
<!-- Generated by examples/evaluator-qualification/render_docs_matrix.py; do not edit by hand. -->

### Application evaluation SDKs

| Upstream evaluator | Pinned version | Executed upstream entry point | Adapter support | Replay authority | Retained signed OCI transactions |
| --- | --- | --- | --- | --- | --- |
| Promptfoo | `promptfoo@0.121.19` | `promptfoo eval` | Maintained | Independently replayable (102 shared outputs) | None retained |
| DeepEval | `deepeval==4.1.3` | `deepeval.metrics.ExactMatchMetric.measure` | Maintained | Independently replayable (102 shared outputs) | None retained |
| Ragas | `ragas==0.4.3` | `ragas.metrics.collections.ExactMatch.ascore` | Maintained | Independently replayable (102 shared outputs) | None retained |
| Pydantic Evals | `pydantic-evals==2.18.0` | `pydantic_evals.Dataset.evaluate_sync/EqualsExpected` | Maintained | Independently replayable (102 shared outputs) | None retained |
| Braintrust AutoEvals | `autoevals==0.3.0` | `autoevals.ExactMatch.__call__` | Maintained | Independently replayable (102 shared outputs) | None retained |
| OpenEvals | `openevals==0.2.0` | `openevals.exact.exact_match` | Maintained | Independently replayable (102 shared outputs) | None retained |
| Azure AI Evaluation | `azure-ai-evaluation==1.18.1` | `azure.ai.evaluation.evaluate` | Maintained | Independently replayable (102 shared outputs) | None retained |

### Benchmark harnesses

| Upstream evaluator | Pinned version | Executed upstream entry point | Adapter support | Replay authority | Retained signed OCI transactions |
| --- | --- | --- | --- | --- | --- |
| LM Evaluation Harness | `lm-eval==0.4.12` | `lm_eval.api.metrics.exact_match_hf_evaluate` | Maintained | Independently replayable (102 shared outputs) | Retained (2 signed transactions, 400 records each) |
| Inspect AI | `inspect-ai==0.3.254` | `inspect_ai.scorer.match` | Maintained | Independently replayable (102 shared outputs) | Retained (2 signed transactions, 400 records each) |
| LightEval | `lighteval==0.13.0` | `lighteval.metrics.metrics_sample.ExactMatches.compute` | Maintained | Independently replayable (102 shared outputs) | None retained |
| OpenAI Evals | source revision `8eac7a7` (`3.0.1.post1`) | `evals.elsuite.modelgraded.classify_utils.MATCH_FNS['exact']` | Maintained | Independently replayable (102 shared outputs) | None retained |

### Evaluation and observability platforms

| Upstream evaluator | Pinned version | Executed upstream entry point | Adapter support | Replay authority | Retained signed OCI transactions |
| --- | --- | --- | --- | --- | --- |
| MLflow Model Evaluation | `mlflow==3.14.0` | `mlflow.models.evaluate` | Maintained | Observation-only: aggregate only | None retained |
| Arize Phoenix Evals | `arize-phoenix-evals==3.3.0` | `phoenix.evals.metrics.exact_match` | Maintained | Independently replayable (102 shared outputs) | None retained |
| Langfuse | `langfuse==4.14.1` | `langfuse.Langfuse.run_experiment` | Maintained | Independently replayable (102 shared outputs) | None retained |
| Opik | `opik==2.2.7` | `opik.evaluation.metrics.Equals.score` | Maintained | Independently replayable (102 shared outputs) | None retained |
| Evidently | `evidently==0.7.21` | `evidently.Dataset.from_pandas/Evidently ExactMatch` | Maintained | Independently replayable (102 shared outputs) | None retained |
| TruLens | `trulens==2.9.0` | `trulens.core.Metric.__call__` | Maintained | Independently replayable (102 shared outputs) | None retained |

### General metric libraries

| Upstream evaluator | Pinned version | Executed upstream entry point | Adapter support | Replay authority | Retained signed OCI transactions |
| --- | --- | --- | --- | --- | --- |
| Hugging Face Evaluate | `evaluate==0.4.6` | `evaluate.load('exact_match').compute` | Maintained | Independently replayable (102 shared outputs) | None retained |

### Security and red-team evaluators

| Upstream evaluator | Pinned version | Executed upstream entry point | Adapter support | Replay authority | Retained signed OCI transactions |
| --- | --- | --- | --- | --- | --- |
| Garak | `garak==0.15.1` | `python -m garak` | Maintained | Observation-only: unsupported replay semantics | None retained |
<!-- evaluator-matrix:end -->

The [retained artifacts](https://github.com/invarlock/invarlock/tree/main/examples/evaluator-qualification/artifacts)
for each row include four files.

| File | What to inspect |
| --- | --- |
| `profile.json` | Upstream package, project, runner bundle, dependency declaration and authority |
| `upstream-output.json` | Normalized upstream output and resolved Python packages where applicable |
| `export.json` | SHA-256 bindings for the profile, independent schedule, raw output, runner and dependencies |
| `qualification-result.json` | Independently checked outcome, authority and any replayed scores |

Native outputs may contain timestamps, temporary paths, run IDs, or large
payloads. The example runner retains a deterministic projection of the native
result. It may omit those volatile fields. The reviewed runner bundle and
its digest define that projection.

Check retained evidence without network access.

```bash
make evaluator-qualification
```

This verifies the historical matrix profiles and signed transactions and
rechecks every retained independently replayable import. To reproduce the
two historical corpora with their original runner identities, work in a
separate checkout. The next command refreshes the retained artifacts.

```bash
make evaluator-upstream-qualification
```

Use the current Inspect, batch or scalar commands above for new evaluations.
The historical reproduction command requires `uv`, Node.js with `npx`, and network access on a
cold cache. The retained model outputs do not require a model during evaluator
execution.

To independently regenerate and compare the 102 model outputs, make the pinned
model snapshot available locally and run the repository's locked Hugging Face
environment.

```bash
make evaluator-replayable-corpus
```

The model corpus binds the immutable model revision, curated snapshot-tree
digest, exact generation settings, dataset digest, generation package versions,
and every output. Only this last command reruns the model.

## What qualification establishes<span id="claim-boundary"></span>

The independently replayable demonstrations prove full per-record exact-match
imports for one real, pinned model evaluation. They do not demonstrate every
metric, task type, hosted mode, or model-judge feature offered by those
evaluators. They also do not turn example runners into engine plugins.

Profiles marked `Retained` in the matrix separately carry model execution and
signed release-assurance evidence with an explicit record count. A replayable
row without a retained package begins with the pinned model-output corpus.
It demonstrates evaluator execution, normalization, qualification and strict
runtime-import replay.

## How the verifier checks scores<span id="authority-rules"></span>

`deterministic_per_record` recomputes the supported metric declared by the
profile. The export must cover the independent schedule in exact order, bind
each input and output, and carry successful record status. Exact match compares
`output_sha256 == reference_output_sha256` for every record after validating
the UTF-8 output digest. The other supported metrics (`normalized_match`,
`numeric_tolerance`, `json_fields`, `json_exact` and `token_f1`) require
independently supplied `reference_output` text whose digest agrees with
the schedule. Their metric configuration
also forms part of the qualified profile. InvarLock rejects aggregate substitution
and disagreement between an upstream-reported score and independent replay.
The retained evaluator demonstrations continue to use their declared exact-match
profiles. Additional metrics do not change those historical results.

For `observation_only`, bind the summary to the upstream output digest
and declare one of the following reasons.

- `aggregate_only`
- `human_judgment`
- `nondeterministic_judge`
- `unsupported_replay_semantics`

An observation-only result contains no import records and cannot be promoted
with a CLI flag. `--require-verdict-authority` instead rejects it.

## Integrating a proprietary evaluator<span id="proprietary-evaluator-path"></span>

Use the same contracts for a private SDK, CLI or HTTP-backed evaluator.
The profile, schedule and export must each be canonical JSON of at most
16 MiB. The schedule and export allow up to 10,000 records. The upstream
output may contain up to 64 MiB. Keep the result path new.

1. Execute the proprietary evaluator outside InvarLock.
2. Retain its response bytes or a reviewed deterministic projection as
   `upstream-output.json`.
3. Create a canonical profile with package ecosystem `private`, its immutable
   version, project URI, the runner-bundle digest, and dependency-declaration
   digest.
4. Normalize complete ordered records into
   `invarlock/evaluator-qualification-export-v1`, or declare the result
   observation-only when replay is unavailable.
5. Qualify the four inputs through the CLI or Python SDK.

```bash
invarlock-qualify-evaluator qualify \
  profile.json schedule.json export.json upstream-output.json \
  --output qualification-result.json \
  --require-verdict-authority --json
```

A valid observation-only export still produces a result. With
`--require-verdict-authority`, the command exits `3` for that result. In
JSON mode, stdout contains one JSON document and stderr explains the rejection.

The runner can call a Python SDK, spawn a proprietary CLI, or call an API. That
transport is outside the core contract. Do not put credentials, endpoint URLs
with secrets, request headers, or private paths in retained public artifacts.
The profile and export must bind the immutable evaluator identity and the exact
runner/dependency inputs used to produce the normalized evidence.

The JSON schemas are
`evaluator_qualification_profile.schema.json`,
`evaluator_qualification_schedule.schema.json`,
`evaluator_qualification_export.schema.json`, and
`evaluator_qualification_result.schema.json`. Package-owned copies ship with
InvarLock and are the validation authority.

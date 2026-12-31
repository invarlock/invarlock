# Review several workflows offline

> **User guide**
>
> **Outcome:** Hand a reviewer one signed directory with separate decisions
> for the workflows affected by a model change.
>
> **Audience:** Evaluation owners and reviewers with separate trust inputs.
>
> **Prerequisites:** An installed core wheel, an approved case inventory,
> a collector signing key and a persistent directory. The synthetic example
> creates disposable local inputs and needs no model or container runtime.

Use one plan when a change affects several kinds of work. Choose the workflows,
metrics, grouping and rules before collection. A subject can gain on intake
while losing an important action. Keep those findings separate.

## Compare changes over time

Keep a small set of unchanged cases alongside new challenges. Two deployments
can both complete an authorized action today. Repeating that case can catch a
later version that changes the right record but reports a stale receipt. Keep
the final state, the answer and the actual actions available for inspection.
Different permitted routes can reach the same result.

Before comparing reviews, match each starting case, its state and references,
the input template, required checks, scoring method and policy. Record which
deployment and runtime settings changed. Keep the old plan, evidence, trusted
expectations and compatible reader. A familiar case ID alone cannot establish
equivalence. Report fresh and repeated cases separately. Repeated observations
of the same scenario do not increase the number of independent scenarios.

Choose checks that can distinguish the claims you intend to make. For example,
test JSON validity separately from exact field values. Require the denominator
and currency if the analysis depends on them. A wrong total alone cannot
identify a denominator error. To assess a cited claim or a new commitment in
a draft, [require separate marks](#require-separate-marks) and retain the
review evidence. Keep missed defects, false alarms and failures of previously
working behavior visible. Compare elapsed time and tokens on comparable work
alongside coverage, including cases with no usable result.

Report gains, losses and ties within each workflow. A tie on a repeated case
supports a narrow statement about that observed behavior. It cannot establish
equivalence on harder inputs. A new question, grading rule or reference needs
its own identity and an explicit decision about what can be replayed.

## Try a small review

Use a source checkout or tagged archive matching the installed wheel for the
[example files](https://github.com/invarlock/invarlock/tree/main/examples/workflow_review).
Run these commands in a fresh workspace. Only the generator needs the example files.
The CLI can run anywhere.

```bash
python examples/workflow_review/generate.py demo --selection intake actions
invarlock evaluate demo/plan.json --workflow-trust demo/trust.json --preflight --json
invarlock evaluate demo/plan.json --workflow-trust demo/trust.json --signing-key demo/signing.pem
invarlock verify demo/evidence --trust-profile demo/trust.json --json
invarlock report demo/evidence --trust-profile demo/trust.json --html demo/review.html --insights demo/profile.json
```

This gives two workflows, four pairs and eight synthetic sessions. Both action
variants have the same opening and permissions but different state. The
subject makes an extra permitted read. Both sides reach the goal. Expand a
variant in the report to locate its signed observations. The fixture uses
a must-pass rule. A pass says nothing about a small population difference.

Repeat in a new directory with `--reject` or `--missing` on the generator.
A wrong critical answer fails policy. A missing answer leaves the outcome
unresolved. Verification succeeds for both intact packages. Removing an
observation shard makes verification fail. See the [CLI](../reference/cli.md)
for exit codes.

In the synthetic fixture, `baseline.json`, `subject.json` and `judge.json` map
each slot ID to an ordered list of replies. A string finishes normally,
even at the output limit. A JSON `null` simulates an infrastructure failure.
For a model with `output` set to 3, use this reply to simulate a length stop.

```json
{"finish":"length","text":"Only three words"}
```

The partial text stays in the signed turn. It cannot invoke a tool or serve
as a final answer. Preflight checks every scripted turn. A length reply
must have exactly these two fields and a positive count of whitespace-separated
tokens equal to the model's `output`. After editing a script, update its
artifact digest in the plan and approve the revised inputs before collection.

## Approve the inputs

The example generates a v2 plan. A v2 review cannot pass with a
missing critical subject grade, even if the workflow is descriptive.
An observed critical failure still takes precedence. Current reports
also flag pending critical grades on v1 reviews, which retain their
[original policy](../reference/compatibility.md#workflow-review-compatibility).

Review the ordered scenarios against a separately maintained list. Check every
workflow, variant, initial state, prompt, reference, permitted operation,
grading rule, runtime and policy. Pin the reviewed plan and inventory with
`workflows.expectations(plan, collector_fingerprint)`. Deliver that small
file to the recipient independently. Regenerating expectations from a
received directory would accept omissions shared by both sides. The example
creates its own expectations only for convenience.

Use `scenario.unit` to group scenarios sharing a document, history or
theme. Name the rationale in `grouping`. Set each workflow's metric,
meaning, unit and direction. The supported scale is zero to one. For
binary success every variant must pass, including across scenarios in one
unit. Average a model judge's trials only when every trial returns a
numeric mark. For a masked panel, use the [whole-answer decision](#assign-reviewers)
from agreement or adjudication. Never average reviewer ballots. Average
rated variants within each scenario and scenarios within each unit.
Give independent units equal weight. Additional attempts, turns, variants
and votes never enlarge that sample.

Choose `descriptive`, `must_pass` or `statistical`. A must-pass workflow
requires the best subject outcome on every variant. Critical subject failures
block independently, even on descriptive workflows. Statistical policies
check the paired margin, unit count and maximum interval width. Rated policies
can also require an absolute subject bound. The report checks the declared
coverage floor and requires complete pairs for inference. Unresolved required
work cannot pass. The overall rule requires every required decision to pass.
A gain elsewhere cannot cancel a failure.

## Check resolution and capacity first

Before loading a model, check the approved plan's byte budget.

```bash
invarlock evaluate demo/plan.json --workflow-trust demo/trust.json --workflow-stage storage --json
```

Compare `projected_bytes` with `package_limit` and
`projected_journal_bytes` with `journal_limit`. Keep space for both
directories and any copies. A warning calls for a new sizing decision.
These estimates cannot establish available disk space, GPU headroom or
token counts. Runtime metadata can exceed the estimated header. Collection
checks that extra space against the journal and page budgets before
admission. Expanded checkpoints can also grow when text requires JSON
escaping. Test representative answers before committing to a long run.

Run preflight on both deployments. Read the rendered opening
counts, output reserves, headroom, active token limit, storage warning and
session deadline. Each forecast lists the planned scenarios, independent
units, pairs, sessions and trial slots. Preflight checks the declared judge
and software artifacts. For isolated functions it also runs a known
example in each selected language. Synthetic counts use whitespace and message overhead.
Local vLLM preflight uses each pinned chat tokenizer in an offline worker.
For [hosted chat](#plan-a-hosted-deployment-offline), the count and digest
describe the encoded request instead.
For local tokenizers, preflight and collection each require identical
opening messages to have the same token count and digest. Collection
checks counts before dispatch and includes authenticated completions
when resuming, even after a gap in continuous scheduling. The same check
precedes grading, masking and assessment export from a journal. A failed count
check can leave an unresolved batch admission. Keep the original journal
and follow the declared retry policy. The two deployments may use different
tokenizers. Collection does not compare against an earlier preflight.
These checks cannot establish repeatable generation. Later turns require
a fresh admission check.
Frozen answers determine judge context.
Weight bytes alone cannot predict accelerator fit. Measure cache and workspace
memory on the exact runtime before scaling.

For a tool plan, add `--probe-tool-turn` to the workflow `--preflight`
command. Each native deployment renders three synthetic continuations
twice each. The plan system prompt and synthetic opening stay fixed.
One continuation changes only the assistant's requested key. Another
changes only the returned observation. Each count must fit context with
the output reserve. Repeated counts and token digests must agree, and
the three different histories must produce distinct token digests.
This catches some templates that drop a message and tokenizers that map
different text to the same IDs.

The option requires a native deployment, an enabled tool call and
at least one generated token beyond the next full output reserve on
each native side. That minimum rules out a guaranteed stop after the
first call. It cannot establish that a particular call will fit.
The `later_turns` field names the checked sides. Scripted sides are
skipped. The check uses no case state, operator handler or generation.
Opening statistics, planned sessions and signed evidence exclude it.
It tests only these examples. Check actual call sizes, longer histories
and task-specific tool support separately.

Each deployment's `max_generated_tokens` covers one attempt at every planned
position. A fixed input reserves one response. With tools, allow up to one
response per permitted call plus a final response, capped by the session
token limit. Actual context, byte and time limits can reduce output.
Budget retries and judging separately. Scheduled ballot slots contribute
to `trials` even when the plan has no model judge.

Preflight checks deployments in order by default. On a host with enough
RAM and storage bandwidth for both CPU workers, add `--parallel-preflight`
to the `--preflight` command. The two deployment checks overlap after
the software and judge checks. Each side still checks its configuration
and counts every opening. A failure aborts the forecast. A worker
already processing a page can take up to its normal timeout to drain.

For continuous deployments, token counts travel in ordered groups of up
to 64 inputs within the worker frame limit. Fast tokenizers can process
the preflight group together without padding or truncation. Each input
retains its own count and token digest. Generation concurrency, session
boundaries and the number of signed checkpoints stay independent of
these groups.

For bounded ratings, `fixed-benchmark-hoeffding-v1` uses the raw paired
half-width `sqrt(2 ln(2 family / alpha) / units)` before clipping and outward
rounding. Reserve two claims per rated workflow. With alpha 0.05 and family
two, 144 independent units give about 0.247 and 12 give 0.855. Raw half-widths
of 0.05 and 0.03 would need 3,506 and 9,738 units respectively. Seven rated
workflows in one family need at least 14 claims, giving about 0.296 at 144.
For ratings, preflight checks a hypothetical zero paired effect. Its
`zero_effect_interval` uses the same support limits and outward rounding
as replay. Read `precision_status` for the margin, width and unit count
after these adjustments. Preflight also gives `raw_precision_status`,
the unadjusted check retained as `precision_status` in signed profiles.
Neither forecast tests an absolute subject requirement, critical cases
or coverage. Leave an unresolved margin exploratory.
Do not add cases or widen margins after looking at results.

Binary outcomes use the paired Newcombe interval and the exact McNemar
diagnostic. Width depends on the observed pairs. These are per-workflow
95% intervals with no joint binary coverage claim. Under independent common-rate
sampling, zero breaks in 144 eligible draws gives a one-sided 95% exact
upper bound of about 2.06% from `1 - 0.05^(1/144)`. Reaching 1% would take
299 clean draws. This probability interpretation does not apply to a fixed
curated suite or dependent cases.

## Plan a hosted deployment offline

Use `hosted_chat` for the baseline, the subject or both. Each hosted side
requires a separate collection command. A judge must use a different
supported provider. Use a v2 plan with `checkpoint_encoding` set to
`replies-v1`. The entire plan requires `limits.attempts = 1` and
`limits.unresolved = "stop"`. Hosted collection uses ordinary checkpoint
pages with `batch_size` from 1 to 16. Reserve `output` below `context` and
set `batch_tokens` at least as large as `context`.

Run this Python example from the matching source archive. It replaces
the long example prompt with a short simulated task. The baseline stays
scripted. The subject uses fictional model IDs. This only runs local
preflight and prints a sample permit. It needs no service credentials
and deletes the disposable inputs on exit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.workflow_review.generate import generate
from invarlock import workflows
from invarlock.workflows.contracts import digest, encode, read

settings = {
    "profile": "chat-completions-v1", "service": "openai",
    "request_model": "example-chat", "response_model": "example-chat-1",
    "route": None, "response_provider": None, "reasoning": None,
    "input_overhead": 64, "max_request_bytes": 4096,
    "max_response_bytes": 8192, "timeout_seconds": 20,
}
with TemporaryDirectory() as tmp:
    path, trust, _ = generate(
        Path(tmp).resolve(), selection=["actions"], variants=1, batch_size=1, compact=True
    )
    plan = read(path)
    case = plan["workflows"][0]["scenarios"][0]["variants"][0]
    case["prompt"] = "Copy requested to confirmed with get and set. Reply done."
    plan["limits"].update(attempts=1, unresolved="stop", calls=2, turns=3)
    plan["subject"].update(
        provider="hosted_chat", model="example", revision="trial-1",
        settings=settings, artifact=digest(settings), seed=0,
        context=8192, batch_tokens=8192, output=128,
    )
    path.write_bytes(encode(plan))
    trust.write_bytes(encode(workflows.expectations(plan, read(trust)["signer"])))
    side = workflows.preflight(path, trust)["deployments"]["subject"]
    print(side["input_count_method"], side["max_calls"])
    print(side["opening_request_bytes"], side["input_tokens"])
    permit = {
        "format": "invarlock/workflow-service-permit-v1",
        "plan": digest(plan), "side": "subject", "max_calls": 3,
    }
    print(encode(permit).decode())
```

Expect `request_bytes_plus_overhead 3`, then `441 505` and the permit JSON.
The 441-byte request plus `input_overhead` of 64 gives an estimate of 505
input tokens. For multiple openings, `opening_request_bytes` sums the
encoded bodies and `largest_request_bytes` gives the largest. Preflight
adds the allowance once per request and reserves space for the output.
Each later turn repeats the check with the actual visible history.
This proxy cannot guarantee tokenization, context fit or service availability.
Local checks do not qualify either endpoint.

Keep every settings field shown above. For `openai`, keep `route` and
`response_provider` null. For `openrouter`, pin one provider slug in
`route` and the exact returned provider name in `response_provider`.
Use explicit model IDs without automatic routing or fallback. The response
model must match `response_model` exactly. The `chat-completions-v1` profile
accepts one non-streaming text completion with reported token usage.
It rejects
custom endpoints, redirects and provider-native tool calls. Set
`reasoning` to null to omit the parameter, or select
`none`, `low`, `medium` or `high` only where supported. The required zero
seed is never sent. Use 1–65,536 for the input allowance, 1,024–1,048,576
request bytes, 1,024–4,194,304 response bytes and a timeout of 1–600 seconds.

### Use native functions on OpenRouter

Select `openrouter-tools-v1` for a fixed prompt or for typed `tools.functions`
with a local simulator. Keep the byte limits, overhead and timeout above.
Update the other settings before computing `artifact` and freezing the
plan. The provider, prices and model IDs below are illustrative.

```python
settings.update(
    profile="openrouter-tools-v1", service="openrouter",
    request_model="example/chat", response_model="example/chat",
    route="example/fp8", response_provider="Example", reasoning="none",
    max_call_metadata_bytes=2048,
    routing={"quantization": "fp8", "max_price": {"prompt": 1.25, "completion": 3}},
)
```

Prices are ceilings in USD per million tokens. The per-request fee limit
is zero. Set `quantization` to null to omit the filter. The request pins
the same single route in `only` and `order`, requires parameter support,
disables fallback and requests the default tier. Check actual service
support and reconcile charges separately. A routing request cannot prove
the underlying precision.

Only function declarations travel with the original opening. Preflight
rejects parameter names that the service transport treats as credential
fields, including `authorization`. Each turn
allows one function call or a text answer. The local simulator checks
arguments and permissions before an effect. The next request carries
the exact call and its matching tool observation. A text answer that
looks like a call has no effect. A call may carry a short visible
explanation. Only a separate terminal answer is graded as the final
response. Parallel calls stop collection. Set `batch_size` to 1 for one
outstanding session.

The example allows 2,048 bytes of [encoded metadata](../reference/contracts.md#hosted-workflow-deployments)
per call within an 8,192-byte response limit. This accommodates a
1,200-byte metadata object that would exceed the default.
Storage preflight reserves 1,280 more bytes per possible tool turn than
the 768-byte default. The local limit leaves `limits.bytes`, reported
usage and grading unchanged. For a previously approved plan, follow the
[verifier and approval steps](../reference/compatibility.md#workflow-review-compatibility)
before collecting again.

### Authorize one hosted side

**Collection sends data off the host and can incur charges.** Before
opting in, approve the service, route, data rights and retention terms
for the system prompt, user inputs, tool declarations, assistant replies
and simulated observations. Native function messages include tool call IDs. Tools
run locally. Check current model support, rates and quotas. Set a spending
ceiling and independent billing controls, including for unsuccessful calls.
The owner is responsible for charges. A call limit cannot enforce a
currency budget.

After independent plan and signer approval, supply a separate operator JSON
file of up to 4,096 bytes with exactly the four permit fields above. Bind `plan` to
`digest(plan)` and `side` to the selected deployment. The integer
`max_calls` must cover at least the preflight maximum for that entire side,
even with a batch limit or a partial journal. Count one request per fixed
variant and `limits.calls + 1` per tool variant, allowing a final reply.
The example reserves two tool calls and a final reply. Prepare a new
permit and trust inputs for any changed plan.

Only for separately approved live collection, the process needs
`INVARLOCK_ALLOW_NETWORK=1`, a network policy allowing access and the
matching `OPENAI_API_KEY` or `OPENROUTER_API_KEY` in its environment.
Keep credentials outside the plan, permit and evidence. With the approved
plan, `--workflow-trust` and `--signing-key`, use one of these option pairs
per invocation of `invarlock evaluate`.

- `--workflow-stage baseline --workflow-service baseline-permit.json`
- `--workflow-stage subject --workflow-service subject-permit.json`

The corresponding Python call is
`workflows.collect(path, trust, key, journal, "subject", service=Path("subject-permit.json"))`.
Omit the permit for local stages, preflight, publication and recipient
commands. A clean pause can resume from authenticated completed pages.
There are no automatic retries or provider fallbacks. On a transport or
measurement fault, stop and preserve the journal. Outstanding requests
may have incurred charges. An unresolved signed start blocks retry.
Reconcile provider records and obtain fresh approval before starting a
separate run.

If a hosted page fails during collection, the collector drains requests
already in flight. When it can still write, it signs a private
`.interrupted` file beside the matching `.start`. This file ties attempted
turns to their request digests. It can include normalized replies and
reported usage from a completed sibling or an earlier turn. Keep it
private. Invalid responses and transport errors carry a status without
raw service diagnostics. A process or disk failure can leave the start
alone. Neither file can complete a page, supply a grade or justify another
request. The permit limits one collection against its journal. Reusing a
permit with a new journal can incur duplicate charges.

### Read hosted observations

The artifact digest identifies the declared settings. Model and revision
are owner labels. Offline replay rebuilds each request from the visible
history and checks its digest without service access. The signed record
includes answers, reported usage and digests of the response body and
completion ID. The raw body and ID are absent, so reviewers rely on the
collector for those observations. Verification cannot authenticate hidden
weights, establish independent service provenance or promise repeatability.

Read `service_reported_turns`, `service_withheld_turns` (local context
refusals) and `service_unknown_turns` (no usage observation) in the
hosted variant and workflow counts. Token totals include only reported
usage and are null when none was observed. A returned turn can consume
tokens without earning a grade. In `explanation.paired_usage`, hosted
entries use `token_basis` of `service_reported` and `clock` of `client_wall`.
Summed request time can overlap. Counts and timings may differ in meaning
across providers. `billed_cost` remains null.

## Collect and recover

For a larger review omit `--selection`. Use a new run directory.
Keep the journal and signing key on the host outside all worker mounts.

For local plans with no stage selected, `evaluate` binds the approved
plan and collector from preflight through publication. It rereads both
files before each stage. If their bytes are unchanged, the command reuses the completed
plan checks. Before checks and judging it rereads the signed deployment
pages and admissions under the journal lock. For unchanged files and
matching jobs it can reuse the previously validated answers in memory.
Pages with operator simulators or external assessments always replay
in full. Each stage still checks capacity. Publication independently
verifies the signed journal and exported evidence. With separate commands,
provide the same independently approved trust file each time. A standalone
preflight does not reserve the signer for a later command.

```bash
python examples/workflow_review/generate.py run --batch-size 4
invarlock evaluate run/plan.json --workflow-trust run/trust.json --preflight
invarlock evaluate run/plan.json --workflow-trust run/trust.json --signing-key run/signing.pem --workflow-stage baseline --max-batches 1
for stage in baseline subject checks judge publish
do
  invarlock evaluate run/plan.json --workflow-trust run/trust.json --signing-key run/signing.pem --workflow-stage "$stage" || exit 1
done
```

For a local plan that can finish unattended, you can replace the loop above
with a single `evaluate` command using `--workflow-stage all`, the same
inputs and the same journal. The [benchmark example](https://github.com/invarlock/invarlock/tree/main/examples/workflow_review#measure-the-local-path)
exercises this restart with `--native-all`. Keep separate stages when
you need individual deployment timings or a pause for outside review.

Reissue the same collection stage to resume. Before admitting work on
either side, the host also checks the other side's completed pages,
signed starts and pending attempts against its own schedule. Keep the
entire journal together. A paused batch stage reports its completed
prefix. Continuous stages report all verified completions, including
those beyond a gap. The `attempts` summary covers completed pages.
Check `complete` separately. A signed start can still be outstanding
when the summary shows zero unresolved attempts.
Once the journal contains a check or judge admission, a grading result or
review ballots, both deployments are frozen. You can still inspect intact
pages. If an answer is missing, restore the original journal from a verified
backup or start a separate run. The journal cannot detect an external review
or the loss of every trace of grading. Keep an independent copy before
handing answers to a reviewer.

On continuous restart the collector checks interrupted admissions and
retry allowances before starting the model. With no completed page for
that deployment, checking the original runtime binding requires a worker
receipt. The collector checks this binding before sending new requests.

Restore a journal as a unit. A fixed batch can have pending attempts only
on the first missing page. In continuous collection a session can finish
before an earlier one. Both paths require consecutive signed attempts for
each page. A surviving second attempt cannot replace a lost first attempt.
The collector checks restored token scheduling records together before
resuming or grading. It rejects conflicting worker records even when each
page individually authenticates. Assessment and masking also require the
complete checkpoint and attempt lists for both deployments.

These checks detect inconsistent surviving records. Deleting every trace
of a request could make a journal look like an earlier consistent backup.
Retain independent usage records and reconcile them before a paid restart.

Keep one plan per journal. Publication checks the signed admission for
every attempt and refuses unexpected files while holding the journal lock.
Use a persistent workspace that permits opening and syncing directories.
Collection syncs the parent of the deepest existing directory, then each
new directory entry before admitting work. A sync error stops the stage.

An abrupt exit can leave a private `.invarlock-write-*` entry, even after
the final file was renamed. Each stage checks for these entries under the
journal lock before it starts. If interrupted, stop all writers and keep
the original journal intact. Inspect a separate copy. Retain all named
files and signed starts in the recovery journal. Keep the staging entries
separately and never promote their contents. Resume with the original
plan and trust inputs. Publication still checks the exact inventory.

An admission without a completed page is uncertain.
Local plans can stop or retry the entire interrupted page with fresh
state up to their attempt limit. Hosted plans always stop. A completed
failure stays recorded. Simulated tools have no live effects and there
are no outcome-based exclusions. Interrupted work may
have consumed time or tokens that were never observed. Keep external usage
records. Never assume an interrupted attempt was free.

Set `--resources` to the directory containing the local `baseline`, `subject`
and optional `judge` snapshot directories for offline vLLM. Retain the
journal with `--journal` on persistent storage between deployments. Verify
that a stage is complete before releasing each model. The CPU checks and
later judge stage use frozen answers. Run publication once to a fresh
`--output` directory. A 64 MiB plan, 16 MiB individual signed shard and
384 MiB default package limit apply. When duplicated answers dominate the reserve,
select `"checkpoint_encoding": "replies-v1"` at the top of a new plan
before approval. The collector stores each reply once and binds the
complete trace. Verification reconstructs the answer, observations,
state and stop reason. The compact projection includes encoding overhead,
one page per slot, software observations, signed admissions and the index.
Exact byte checks still apply at collection, export and replay. If the
budget remains insufficient, plan multiple volumes before launch.

Expanded checkpoints can repeat a large value on each tool read, even
when the model's request is short. Quotation marks and control characters
also take extra bytes in JSON. Read `storage_warning` even if both numeric
estimates fit. The additional check allows for worst-case escaping and
repeated reads, so a small actual answer can still fit after a warning.
Try representative answers on the approved schedule. A smaller batch can
reduce page size for a fixed-batch worker. Continuous workers already
checkpoint one session per page. Silence does not guarantee a fit.

### Keep one decision across volumes

Add these fields to a new plan. This example uses 128 MiB volumes and a
2 GiB total limit. Choose a separate persistent journal allowance in
`limits.journal_bytes` and leave room for both the journal and export.

```json
{
  "checkpoint_encoding": "replies-v1",
  "packaging": {
    "format": "invarlock/workflow-volumes-v1",
    "volume_bytes": 134217728,
    "max_volumes": 24,
    "total_bytes": 2147483648
  }
}
```

Use `--workflow-stage storage --json` to check `projected_max_volumes`,
`storage_warning` and both byte projections. The reservation allows for
full replies and tool observations. For masked review it counts the
signed ballot page and a bounded scalar or abstention per trial. A model
judge retains its full response reserve. Plan and index bytes count toward
the total. Each volume holds up to 384 MiB of whole signed pages. A page
can use the smaller of 16 MiB and half the volume allowance.

Send the complete root directory with all numbered volumes. Keep the
independent trust file separate. The verifier computes each decision
once with all required variants, shared units, reviewers, critical checks
and interval claims. Never combine per-volume averages. Missing, extra,
duplicated or substituted pages fail verification.

## Control continuous collection

For an offline vLLM side or model judge, set `settings.scheduler` to
`continuous-v1` in the approved plan. Start with `strict` enabled, one
request and no cache. Any change to scheduling or caching needs a new
plan, trust input and repeat controls. With batching enabled, each
finished turn frees token credits for another request. Continuing
sessions keep their own histories. The scheduler checks the prompt plus
output reserve against context and the sum of active reserves against
`batch_tokens`. Preflight shows requested `concurrency` and the
`effective_concurrency` ceiling for a bounded response frame.

The collector refills slots as turns finish. Long inputs can leave slots
empty when their reservations exceed the remaining token budget. To size
a deployment, compare sustained completion rates, incomplete answers,
latency and peak memory on the same mix of short and long sessions.
Measure startup and queue drain separately. More cache capacity can help
under memory pressure, but peak memory alone cannot measure throughput.
Record the selected limits in the plan before collecting evidence.

The continuous worker can consume a pending tokenizer result once when
the SHA-256 hash of the complete chat history and freshly formatted text
matches the one recorded by that worker. It
still checks the token digest at admission. With up to 64 requested slots,
the worker keeps at most 128 pending encodings. Wider queues allow twice
the requested slot count, up to 1,024 encodings, to cover the scheduler's
lookahead. Keys and packed token IDs still share an 8 MiB cap. The worker expires
entries after two minutes at request boundaries and drops them on
shutdown. A miss triggers normal encoding. Handle the in-memory entries
as sensitive inputs, including earlier messages in a tool session. This
optimization never reuses model state or enables prefix caching.

### Reserve capacity for tool replies

An active session's deadline keeps running while its next turn waits.
Fresh openings can repeatedly take freed tokens. To reserve space for
waiting turns, set `"continuation_priority": "reserve-v1"` at the top of
the plan before approval. At least one deployment must use
`continuous-v1`. Preflight shows the choice for continuous deployments.

For example, suppose 600 tokens remain in use out of 2,048 and a tool
reply needs 1,600 tokens including the output allowance. A new request
needing 500 tokens would fit now, but admitting it could delay the reply.
The collector lets the live requests progress and holds space for the
waiting turn. If the worker message is full, other turns can use any
remaining token budget after this reservation. A large opening that has
yet to start can still be bypassed. Cancellation and deadlines still apply.

This can leave slots idle or reduce throughput. Measure timeouts, tail
latency and completed sessions under the same policy at each concurrency.
Keep the collector build separately pinned from the worker image. Use
the same builds for recovery. A change to this policy needs a fresh plan,
trust file, journal and qualification controls.

### Choose a request limit

Only non-strict vLLM workflows using `continuous-v1` can request a
`batch_size` from 65 through 512. Rebuild and pin the worker image with
the matching wheel. Preflight rejects older workers that lack the
wide response transport. Check `effective_concurrency` before
collection. For example, with `limits.bytes` set to 32,768 and a request
for 512 slots, the [response frame](../reference/contracts.md#workflow-plan-and-review)
allows at most 365. At every continuous width, check
`max_opening_concurrency` for the best case after applying the queue
size and token budget. This estimate
uses the shortest rendered inputs without reordering actual work.
It cannot establish GPU memory fit or predict later turns.

With `batch_tokens` set to 262,144, reserving 2,048 output tokens for
each of 128 requests consumes the entire budget before counting prompts.
Increasing `settings.memory_fraction` leaves `batch_tokens` unchanged.
Qualify each width on the intended device. Check the available cache
after warmup, peak live requests, preemptions, latency and completed
work before increasing the limit.

### Set a separate engine step limit

For continuous vLLM collection, use `settings.engine_step_tokens` to
limit the tokens scheduled in one engine step. The active reservations
still share `batch_tokens`. For example, merge this hypothetical fragment
into a deployment, keeping its other settings.

```json
{
  "context": 32768,
  "batch_size": 32,
  "batch_tokens": 131072,
  "settings": {
    "scheduler": "continuous-v1",
    "strict": false,
    "engine_step_tokens": 65536
  }
}
```

Here 32 slots share 131,072 tokens. Only four full-context reservations
fit at once, and the engine can schedule up to 65,536 tokens per step.

To process a long prompt across smaller steps, merge this alternative
into the same deployment's `settings` object.

```json
{
  "scheduler": "continuous-v1",
  "strict": false,
  "cache": false,
  "chunked_prefill": true,
  "engine_step_tokens": 8192
}
```

Keep the step at least as large as `batch_size` and below `context`.
The full prompt and output reserve must still fit. The worker does
not truncate the input or reduce the active reservation. Preflight
reports the request. At [generation startup](../reference/runtime-providers.md#offline-vllm-text)
the worker checks model support and confirms that the scheduler enabled
the option. Neither example guarantees faster execution or identical
outputs. Qualify each
[step limit](../reference/contracts.md#workflow-plan-and-review)
separately with a fresh plan, trust inputs and journal.

### Check FP8 warmup

For non-strict FP8 with `continuous-v1`, add `"deep_gemm_warmup": "skip"`
to `settings` to request [deferred compilation](../reference/runtime-providers.md#offline-vllm-text).
Strict FP8 already requests this behavior. Skipping DeepGEMM warmup can
move compilation into the first request for a new shape. Qualify the
change with a fresh plan, trust inputs and journal. Keep the image,
model, sampling, case order and limits fixed. Compare cold startup,
first-request and tail latency, total stage time, answers, tool traces
and grades. Verify each run independently.

### Drain and resume

Use a fresh `run/` directory with an approved `continuous-v1` subject.
The scripted example above cannot accept a control file. Create the file
**outside** the journal from the approved plan digest, then collect one
stage on authorized compute.

```bash
python -c 'import json; t=json.load(open("run/trust.json")); print(json.dumps(dict(plan=t["plan"], role="subject", drain=False, cancel=[])))' > run/control.json
invarlock evaluate run/plan.json --workflow-trust run/trust.json --signing-key run/signing.pem --workflow-stage subject --workflow-control run/control.json --json
```

Atomically replace this file to request a change. Keep all four fields
and keep the entire file within 64 KiB, including the cancellation list.
Set `drain` to true to stop admissions and finish active sessions. In
`cancel` list exact IDs such as `actions/t0-case0/v0` or a judge trial
`writing/t0-case0/v0/subject/0`. A slot that has yet to start is held. An active
cancellation ends that session ungraded. A completed slot stays frozen.
Requests take effect at scheduling boundaries. The worker fixes the list of
admissions and cancellations before it calls the backend. It rejects a
second scheduling or drain request while one is in progress. Cancellations
and timeouts in a single reply use the same receipt time, so saving one
session cannot add time to a peer in that reply. A result already returned
may finish before the next poll. An unresponsive exchange hits the worker
deadline. The collector stops the worker and leaves incomplete admissions
uncertain. Clear holds and reissue the stage with the same journal.
A retry starts from the original simulated state and retains the prior
attempt. Usage on aborted and interrupted work may be unknown.

The continuous scheduler measures time from admission and includes waits
between turns. A reply received exactly at the deadline times out. The
collector subtracts monotonic clock readings in nanoseconds before
recording whole milliseconds. A failed drain allows cleanup to retry
but blocks new work on that scheduler. Open a fresh worker to resume.
Replay uses the recorded durations and the original scheduler rules.
At the exact session limit a local batch reply remains eligible, while
hosted chat times out based on summed client request times, excluding waits
for other sessions and time spent in the simulator.

`--max-batches` counts new slots in this mode. A collector may finish
slots out of order. Publication still requires complete ordered evidence.
Use `complete` and `records` for coverage. The scheduler's `peak_requests`
and `peak_reserved_tokens` measure host reservations. A request awaiting
cancellation still occupies its slot and tokens until the worker replies.
The worker cancels before admitting replacements, so its peak can be lower.
These peaks, ticks, timeouts and cancellations describe this invocation
only. They cannot establish fresh-generation repeatability or billed cost.

### Test batch invariance

To request batch invariance for a deployment or model judge, merge
this fragment into its existing `settings` object.

```json
{
  "scheduler": "continuous-v1",
  "cache": false,
  "strict": false,
  "batch_invariant": true,
  "token_evidence": "sha256-v1"
}
```

`token_evidence` records digests and admissions even when you omit
`batch_invariant`. Enable it for each side you intend to qualify.
Schedule qualification covers `baseline`, `subject` or both. Model judge
trials fall outside that comparison.
Pin the deployment's actual `stop_ids`. If a normal stop has no known
terminal ID, the evidence cannot establish an exact stop match.

1. Start with `batch_size` set to one. Pin the model, tokenizer, device,
   image, backend and sampling parameters. Keep the same settings for
   the batched control. Change the run ID and concurrency limit. A change
   to `batch_tokens`, `engine_step_tokens` or `chunked_prefill` requires
   a separate qualification.
2. Run the same cases again in a different order. Mix short requests
   with the longest supported inputs and include multi-turn sessions.
   Repeat after a drain and restart. Peak live requests show overlap
   at admission. GPU kernel batch sizes can differ. Use fresh plans and
   journals for separate runs and resume a drained run with its own
   unchanged plan.
3. Match each deployment to itself by case and turn. Check rendered input
   digests and histories before comparing answers, stop reasons, tool
   effects and grades. Preserve missing turns and any differences, even
   if the aggregate scores agree. A changed reply can alter later inputs.

[Offline verification](../reference/contracts.md#workflow-plan-and-review)
checks the signed records and the requested mode. It cannot establish
whether future generations will match. Report which schedules, hardware
and cases you tested.

### Qualify recorded schedules

Before collecting, give the recipient an independently approved
[requirements file](../reference/contracts.md#workflow-schedule-qualification).
Choose the runs, deployments and minimum coverage in advance. Compare
each selected deployment with itself across schedules.

For example, consider six subject sessions per run and two planned
concurrent requests. These are illustrative `limits.subject` entries.

| Run kind | `against` | `cap` | `minimum_peak` | `worker_sessions` | `minimum_cohort_changes` |
| --- | --- | ---: | ---: | --- | ---: |
| `reference` named `serial` | `null` | 1 | 1 | `[6]` | 0 |
| `batch` named `batch` | `serial` | 2 | 2 | `[6]` | 1 |

The batched control must actually admit two live requests together.
The serial reference and at least one batch are required. Optionally
compare `repeat`, `reorder` and `restart` runs with a named earlier batch
at the same cap. Use a distinct run ID and fresh engines for each run.
To test recovery, add a `restart` run against `batch` with
`worker_sessions` set to `[3, 3]`. Set `--max-batches 3` on the first
subject collection and resume that journal without the limit in a new
engine for the other three sessions. A separate `reorder` run
can test whether changing a request's peers affects its answer.

To build the two-run file, start with independently approved
`approved/serial/trust.json` and `approved/batch/trust.json`. In
`approved/runtime.json`, supply the expected `torch` and `cuda` version
strings and total device `memory` in bytes. Keep these inputs outside
the review directories. This example requires one multi-turn session
and one opening of at least 4,096 tokens per run.

```python
import json
from pathlib import Path

approved = Path("approved")
runtime = json.loads((approved / "runtime.json").read_text(encoding="utf-8"))
runtime.update(minimum_sessions=6, minimum_multiturn=1, minimum_prompt_tokens=4096)
runs = []
for name, kind, against, cap in [
    ("serial", "reference", None, 1),
    ("batch", "batch", "serial", 2),
]:
    trust = json.loads((approved / name / "trust.json").read_text(encoding="utf-8"))
    limits = {
        "cap": cap,
        "minimum_peak": cap,
        "worker_sessions": [6],
        "minimum_cohort_changes": 1 if kind == "batch" else 0,
    }
    runs.append({
        "name": name, "kind": kind, "against": against,
        "trust": trust, "limits": {"subject": limits},
    })
requirements = {
    "format": "invarlock/workflow-qualification-v1",
    "roles": {"subject": runtime},
    "runs": runs,
}
with (approved / "requirements.json").open("x", encoding="utf-8") as stream:
    json.dump(requirements, stream, indent=2)
```

After publication, transfer the signed directories to the recipient.
For just the two runs in the table, the recipient can run this on CPU.

```bash
invarlock verify approved/requirements.json \
  --workflow-run serial=serial/evidence \
  --workflow-run batch=batch/evidence --json
```

Check [the exit code and result](../reference/cli.md#qualify-workflow-schedules).
A verified `changed` result records a difference in inputs, generations,
actions, outcomes or grades. Changes in admission width and cohort
alone are expected when testing batching. Inspect
`roles.subject.comparisons.batch.differences` for affected sessions
and the first differing turn, where available. With
`insufficient_evidence`, the records cannot establish the requested
comparison. Changes take precedence over gaps. Inspect each role's
`unmet` checks and missing counts even when the result is `changed`.
Even a `qualified` result applies only to the observed
controls. Two schedules can reproduce the same wrong answers.
Review each workflow's quality and policy separately.

## Review answers and observed behavior

Structured fields distinguish omissions, nulls, types and duplicate keys.
Unordered lists preserve multiplicity. Numeric rules recompute sums or means,
round half to even and check the stated unit and absolute tolerance.
Text constraints check required and forbidden strings, word counts and
allowed citation identifiers. Declare each source as an exact bracketed
label such as `[A]` in the reference. A valid identifier alone cannot establish
substantive support.

Both `required` and `forbidden` look for literal substrings with the
specified capitalization. A requirement for `day 1` also matches
`day 10`. Use typed fields for exact values, or have a reviewer check
the facts in prose. A nonempty explanation alone cannot establish its
accuracy.

For a requested range such as 120 to 155 words, set `min_words` to 120
and `max_words` to 155. Both endpoints count. Whitespace separates words,
including standalone markup. Use `forbidden` for unconditional literal
bans. A reviewer who needs a narrower mechanical rule for disclaimers
can declare the following text grade.

```json
{
  "kind": "text",
  "required": ["Thursday"],
  "forbidden": ["confirmed booking"],
  "negated_only": ["guarantee", "guarantees", "guaranteed", "guaranteeing"],
  "min_words": 10,
  "max_words": 40,
  "sources": []
}
```

The check normalizes Unicode with NFKC and folds case for the listed
words. Each occurrence requires an immediately preceding `cannot`, `no`,
`not a`, `not an`, or one of `do`, `does`, `did`, `can`, `will`, `would`,
`is`, `are`, `was`, `were` followed by `not`. Punctuation breaks a phrase.
An extra `not`, `no`, `never` or `cannot` immediately before that phrase
blocks the exception. “A request does not guarantee a seat” satisfies the
term check. Adding “we guarantee a refund” fails it. Indirect disclaimers
can still fail. A lexical check cannot determine every commitment in prose.
Keep the substantive rubric and inspect the individual `text_checks`
alongside ratings. A new deterministic rule can be applied in a
[separately signed rescore](../reference/api-guide.md) when the question,
rubric, observations and deployment identities remain unchanged.

### Check decimal boundaries

Use the existing `numeric` rule for comparison on decoded JSON numbers.
Fractional values and exponent forms pass through floating point before
the scorer uses their decimal spellings, with a 64-digit accumulator.
Small differences can disappear near a rounding or tolerance boundary.

When the exact digits matter, declare the following form in advance.

```json
{
  "kind": "numeric",
  "arithmetic": "decimal-v1",
  "operation": "sum",
  "values": ["1.245", "1e-90"],
  "places": 2,
  "unit": "kg",
  "tolerance": "0"
}
```

This sum is just above the tie. The required answer is
`{"value":1.25,"unit":"kg"}`. Without the second operand, half-even
rounding gives 1.24. Keep plan operands and tolerance in strings. The
answer still uses a JSON number. The scorer checks the exact unit, sums
or averages rational values, rounds once and applies inclusive absolute
tolerance. It never rounds the submitted answer to fit.
Use this method for new tasks that depend on exact decimal boundaries.
It compares numeric values, so `1.25` and `1.250` are equivalent.
An extra field fails the format check. An explained report can also flag
a wrong unit or a value outside tolerance in the requested unit. An incorrect
unit blocks a magnitude comparison. A value outside tolerance alone cannot
distinguish a rounding error from an arithmetic error.

For `decimal-v1`, the unit can be a single label or a ratio such as
`km/h`. Use up to 96 characters in total. Start each label with an ASCII
letter or digit and use only letters, digits, periods, hyphens and
underscores in the rest. Matching is case-sensitive. The scorer performs
no unit conversion.

Supply 1 to 10,000 operands of magnitude at most 10¹⁵, a tolerance from
zero to 10¹⁵ and 0 to 12 places. Each decimal literal, including the
answer value, uses JSON number syntax, up to 128 characters and a written
exponent of magnitude at most 128. Malformed or out-of-range answers fail.
If infrastructure fails before an answer arrives, the grade stays missing.
Changing the method changes the approved plan. For a linked rescore of
complete records, get the reference digits from an authorized source.
A previously rounded number cannot recover them.

### Run stateful functions

The basic simulator uses declared `get` and `set` operations. A compact
plan can use `tools.functions` and `tools.simulator` instead. Each request
is one JSON object, for example
`{"call":"confirm","arguments":{"number":42}}`. The collector shows only
the declarations and call instructions. It checks each call against that
variant's exact name, closed argument schema and permissions. The same
name can have different parameters in different cases.

With `table-v1`, rules match exact arguments and a disjoint `when` guard
on current state. A rule supplies the observation and the permitted
updates in `set`. No matching rule means no change and an invalid call.
Each session gets fresh state. Replay checks the transitions, including
extra authorized reads. The state grade checks the final answer,
complete goal and required writes. Reserve room for a final answer
after the last call and measure the entire history on every turn.

With `operator-v1`, a trusted local application supplies the
[simulator binding](../reference/api-guide.md#operator-supplied-simulators).
The plan pins the implementation, private fixture, starting state and
aggregate `observation_bytes` limit. Never attach a live service. Only
retain observations approved for the recipient. Without the separately
supplied simulator the reader can verify the signed history and reported
state commitments, but cannot establish the simulator's underlying behavior.

### Check projects and protected observations

The CPU runner supports a single integer function or a multi-file
`project` in Python, TypeScript or Go. The
[project example](https://github.com/invarlock/invarlock/tree/main/examples/workflow_review/projects)
shows the protected driver, test inputs, editable paths and reference
trees. The worker sees one tree and its inputs. The host keeps the
expected results and keys. The reader checks the signed observations
without running submissions. A repair must preserve working behavior.
A defect needs an input where both references agree on the claimed result
and the reviewed implementation differs. Mechanical success still needs
separate review of the explanation, cause or edit.

For a single integer function, keep both starting and replacement source
within 65,536 UTF-8 bytes for the isolated worker. A character can occupy
more than one byte. Preflight rejects an oversized starting function before
dispatch. For retained observations, earlier workers read up to 65,537 bytes
of starting source. Replay accepts that extra byte but rejects longer starting
functions because the worker could have read only a prefix. Scripted checks
use no worker pipe and retain the 65,536-character plan limit for starting
source. These limits do not apply to multi-file projects.

If the permitted inputs form a finite set, you can restrict defect
probes with `probe_domain: indexed-inputs-v1` in the `project` grade.
First verify the tests cover every permitted input. Tell the model
the domain and required JSON types in the prompt. Keep expected results
and reference implementations separate. For example, a string `"0"`
cannot stand in for an allowed integer `0`. An unlisted probe stops
after the starting check. A valid probe still needs both references.
Leave the field out when a model may propose a new input. A failed
driver invocation alone cannot establish that an input was invalid.

When a defect probe repeats an indexed test input, both references must
agree with its expected output. If the entire starting invocation is
identical, its observed result must also agree. A fresh probe still
runs separately from the batch. For protected suites the built-in
project checker compares the probe with the original test asset. A
recipient with only whole-vector digests can check an individual
expected value only for a matching one-input suite. Keep these limits
in the review when using an external checker.

For a private checker use an `assessment` grade. Approve the signer,
method and case material independently. Collect both deployments, then
export requests to a fresh private directory.

```bash
invarlock evaluate run/plan.json --workflow-trust run/trust.json --journal run/journal --workflow-stage assess --output run/requests --json
```

The checker uses the [assessment API](../reference/api-guide.md#separate-checkers)
to bind results to each exact session. After signed observations arrive,
run `checks`, any required review and `publish`. Keep requests private.
A referral for execution stays unresolved. Missing records cannot be
replaced with a failing model grade. Replay checks the signatures and
retained results. The recipient still relies on the approved environment
and the judgment of the designated reviewers.

### Assign reviewers

For masked review pin reviewer key fingerprints, repetition count and an
optional distinct adjudicator. Run `--workflow-stage mask` after both sides.
Use keys distinct from the collector's key. V2 checks this separation
before work begins. The same authorized reviewer can cover several workflows.

Each masked item contains the question, reference, frozen answer,
rubric and any required criteria. Check a sample before distribution.
Project files, checker results
and other reviewers' votes are absent unless the supplied text itself
reveals them. Two implementations can match on every input and use
different algorithms. If an explanation depends on a hidden fact, include
the minimum approved context in the reference before collection or
require reviewers to abstain. The reference is retained in the evidence.

Before collection, check `masked_tasks` in the storage or preflight result.
These private files take space outside the journal and evidence package.
The estimate counts one file per reviewer, including adjudicators, with
each question, reference, rubric and any criteria repeated for both sides.
It assumes every answer fills its byte allowance with maximally escaped
text. Check `projected_bytes` for total space and `largest_file_bytes` for
each reader's capacity. A warning flags a possible file over the default
64 MiB workflow reader limit. Masking streams the encoded bytes to disk
and ballot checks hash them incrementally. The full assignment object
still needs to fit in memory. Check available memory and reader limits
or split the plan before approval. Missing answers reduce the actual size.

Distribute each reviewer's `tasks-*.json` privately. For the default
panel without a `machine_panel` field, use `workflows.ballot`
to sign a decision for every assigned item. By default this is a score
or null. Put `ballot-*.json` with
the same suffix in the resources directory before the judge stage. A
missing answer stays out of assignments and retains ungraded trial slots.
When the primary ballots disagree or any primary abstains, the designated
adjudicator's numeric mark resolves the rating. Without one, it remains
unresolved. Agreement on numeric primary marks leaves the adjudicator's
mark unused, even if it differs. Signed marks do not establish that
reviewers judged correctly. A known failure of a required mechanical
check still blocks a critical case or must-pass rule.

Repeated model ratings measure variation within one judge. They do not
supply independent human reviews. A reference digest identifies evidence
without establishing calibration or resolution. See
[judge measurements](../reference/judge-measurements.md).

For v2, a response such as `{"rating":0.99999999999999999}` falls short
of a required perfect mark even when a floating-point display rounds it
to one. A quoted number or a value above one is ungraded. Check the
[numeric limits](../reference/contracts.md#workflow-plan-and-review)
and exact variant marks before interpreting a close comparison.

### Use an automatic panel

Choose this option when an external model will assess frozen answers.
Workflows with sufficient mechanical checks need no reviewer. For a
rated workflow, decide which claims require judgment and how to handle
disagreement before collecting answers.

1. Use a compact v2 plan. Set `judge` to null. Pin every reviewer and
   adjudicator in [`machine_panel`](../reference/contracts.md#workflow-plan-and-review).
   Record the model revision, runtime, settings and prompt template.
   Freeze the question, reference, rubric and any criteria in the plan.
2. Export the assignments with `--workflow-stage mask`. Check that the
   text itself discloses no deployment identity or protected material.
   Approve the exact assignments and member identities separately.
3. Collect every assigned trial outside the signing process. Retain the
   exact responses privately. Use [`workflows.machine_ballot`](../reference/api-guide.md#workflow-review-api)
   to sign the results and return the ballot files before the judge stage.
4. Verify the package with independent expectations. Inspect each rated
   side's `machine_statuses` and any criterion marks. Only a disagreement
   between completely graded primaries can use an adjudicator. A failed
   primary trial, an abstention or a required manual referral leaves a
   gap. A known mandatory failure still applies.

The signer makes no model calls. External judge usage is unknown in
the profile. Track time, tokens and charges separately. Repeating one
model under different keys still measures a single judge. Before making
quality claims, check its decisions on independently labeled examples
that include close calls and plausible mistakes.

### Require separate marks

Use this option when formatting, test results or the presence of a
citation can leave an important claim unchecked. For example, a summary
can name both sources and reverse the number of returns. A correct edit
can pass a finite suite while introducing a special case that violates
the stated contract.

Choose a compact v2 plan with a masked reviewer panel. Set
`rating.method` to `all-required-v1`. Give every variant of that workflow
an ordered `criteria` list. Write each obligation in terms of the original
question. Use `evidence` to identify decisive facts, allowable alternatives
and the limits of what the reviewer can infer. This example checks two
claims about a dispatch.

```json
[
  {
    "id": "shipments",
    "requirement": "Report how many parcels shipped.",
    "evidence": "[A] We shipped 14 parcels."
  },
  {
    "id": "returns",
    "requirement": "Preserve the number of returns and what was returned.",
    "evidence": "[B] Two of those parcels were returned."
  }
]
```

Each reviewer signs `pass`, `fail` or `abstain` for every ID. A failure
gives the answer zero on that ballot, including when a different criterion
is unresolved. With no failure, an abstention leaves the answer ungraded.
All passes give one. Apply adjudication to the entire ballot. Never take
passing parts from different ballots to construct a pass. Review
`criterion_review` for disagreements that left the overall marks unchanged.
The number of independent units stays the same.

Use `report --explain` to count responses that earned zero after
mechanical checks passed. A separate count shows zeros after an external
assessor reported a pass. Neither count includes manual referrals.
Open those variants to distinguish a wrong fact from a missing
justification, or to inspect reviewers who
agreed on a zero for different reasons. The totals count each affected
variant once on its side, even if it missed several requirements.

These criteria are withheld from the assistant. They are visible to the
reviewer and retained in the exported plan. Avoid including hidden tests,
unapproved text or deployment names. Keep each model session separate,
especially when one sibling could reveal a solution to another. A signer
can still recognize an author from the response or mishandle a reference.
Verify review quality separately. The [worked example](https://github.com/invarlock/invarlock/tree/main/examples/workflow_review/criteria.py)
uses scripted decisions on exact fixtures and leaves the owner decision open.

## Hand off the review

Publish to a fresh destination under an existing persistent directory.
If a sync fails after publication, a complete directory can remain at
the destination even though the command failed. Verify that directory
against your original trust profile before deciding whether to retry.
Never overwrite an existing review.

For multiple completed reviews, see the
[parallel receipt example](https://github.com/invarlock/invarlock/tree/main/examples/workflow_review#replay-independent-receipts).
Each review needs its own approved inputs. The example returns each
policy result separately, in manifest order.

For the separate `--workflow-stage checks` step, `--check-workers 4` lets
up to four independent software checks run concurrently within an admitted
batch. The default is one. Size the pool for CPU, memory and temporary
storage on the check host. Each active container can use one CPU and
768 MiB of memory. Each test keeps its own sandbox and deadline.
Results are stored in plan order. An interrupted batch without a signed
completion is subject to the same unresolved-attempt policy as a serial batch.

Copy only the complete evidence directory. The reviewer runs `verify` and
`report` with their own expectations. No model, SDK credentials, submitted
code execution or live judge is needed. Keep the HTML beside the directory
so its relative evidence links resolve. The signed plan includes references,
initial state and protected tests. Observations include answers and traces.
Review retention permissions before signing. Masked prompts and answers
can themselves disclose identity. Distribute only to authorized recipients.
A redacted extract cannot stand in for the signed directory.

To verify once and save both views of that result, run

```bash
invarlock verify run/evidence --trust-profile run/trust.json \
  --html run/review.html --insights run/profile.json --json
```

Use distinct, fresh destinations outside the evidence directory. Do
not use an output file as the parent directory for another output. The
optional verifier receipt can be requested in the same command. The
receipt attests to the verified profile. HTML is a presentation of that
profile. Check the exit status and expected outputs. If the HTML write
fails after the receipt was saved, the command exits 1. With `--json`,
`verified` stays true, `written_outputs` includes `receipt` and
`failed_output` is `html`. Keep the receipt. Inspect the failed destination
and retry the missing views with fresh filenames. A separate `report`
command verifies the evidence again. See the
[workflow output rules](../reference/cli.md#workflow-plan-commands).

If publication reports a directory sync error after the final rename,
the package may already exist. Keep it and verify it independently before
retrying. A failed publication command provides no verification result.

Read gains, losses, ties and critical examples alongside matched counts.
The signed delta is subject minus baseline. Missing scores are null.
The signed profile gives outer identification bounds. At the scenario
or unit level they allow an incomplete side to span the full scale.
Use `report --explain` for tighter bounds that retain known sibling
grades. For example, suppose the baseline passes both variants of a
binary scenario and the subject fails one with the other missing.
The scenario change can only be −1. The pair remains incomplete and
a critical failure still blocks. For mean ratings of one and one
against one and a missing grade, the change ranges from −1/2 to zero.

These ranges address missing grades separately from sampling uncertainty.
Never average different metrics or use chart area as a decision.
The owner records their decision outside the report.

A recipient can replay an intact package under its original rules or check
a separate [linked rescore](../reference/api-guide.md) on complete observations.
Look for unresolved pairs across the entire package, including descriptive
workflows. A dispute may have a valid adjudication, and a missing answer can
block a rescore without any dispute.
Changed inputs, tools, protected tests, judge settings or deployment identity
require new collection for this profile. Missing records remain unresolved.
An incompatible plan cannot be substituted. For compatible local factorial
diagnostics, `paired_settings` remains unsigned and provides no causal proof.

### Explain a result

Use `--explain` with `report` to inspect each deployment's observed
failures, ratings and conditional usage. Start with a fresh directory
and the same installed wheel as the [small review](#try-a-small-review).

```bash
python examples/workflow_review/generate.py contrast --selection intake writing --compact --reject
invarlock evaluate contrast/plan.json --workflow-trust contrast/trust.json --signing-key contrast/signing.pem
invarlock report contrast/evidence --trust-profile contrast/trust.json --explain \
  --html contrast/details.html --insights contrast/details.json
invarlock report contrast/evidence --trust-profile contrast/trust.json \
  --case-id intake/t0-case0/v0 --explain --html contrast/selected.html
```

The synthetic review verifies and reports a regression. Expand the first
intake variant. The subject omitted a field. Both sides succeeded on just
one of the two matched intake variants. The missed variant still counts
against the policy. The explanatory values are unsigned, and the owner
decision stays open.

Use the exact workflow, scenario and variant ID from the profile. Repeat
`--case-id` for up to 50 distinct pairs. Selected rows open in HTML and
the terminal narrows its variant details. All workflow summaries, critical
warnings and original decisions remain in scope. The HTML and JSON files
still include the complete review. An evidence link may lead to a shard
containing several cases. Keep these files within the authorized audience.

Plain text and HTML flag synthetic measurements and manual referrals.
For a manually referred answer with reviewer ballots, `mechanical: 1`
can mean eligibility for rating. The referral supplies no software test
result. A ballot signature identifies the key used to sign the record.
It cannot establish authorship or independence.

- In `explanation.variants`, an empty issue list means no listed
  mechanical failure. Inspect the grade and pending reviews separately.
  A wrong unit, refused action or incorrect field describes the record.
  Those labels cannot establish why a model failed. Checking source IDs
  cannot establish support for a claim.
  If `sources` lists `A` and `B`, either label satisfies the citation
  check by itself. To require both, include `[A]` and `[B]` as separate
  strings in `required`. An absent required marker then adds
  `required_citation_missing` alongside `missing_required`.
  Inspect the full issue list. A missing field can coexist with incorrect
  values in other fields. A denied call and a checker interruption can
  both appear even when the signed status names just one.
- For workflows with infrastructure failures, compare the primary count
  with the number of affected variants. A session can reach its length
  limit and its starting-behavior check can also fail to run. The length
  limit still determines the original grade. Deployment, checker and
  rating counts can overlap. Count each affected variant once per side
  and keep failed rating trials separate.
- For actions, inspect the last state, the required writes and the answer
  separately. An extra permitted read need not change the outcome. A final
  state can hide a temporary effect, so check the ordered trace when an
  intermediate action matters. If `report --explain` shows
  `terminal_call_trailing_text`, inspect the entire last reply. A reply
  such as `{"call":"lookup","arguments":{}} Done` is a final answer.
  The simulator requires one JSON object on a tool turn. It never sends
  the leading request or counts a denial for that reply.
- In a defect report, check whether the submitted example actually
  disagreed with the expected result. If the example was outside the test
  plan, its behavior is unknown. It cannot satisfy a rule requiring a
  demonstrated failing example, even if another test showed a real defect.
  For repairs, compare how many checks were fixed, still failed, stayed
  correct or regressed. Check the paired count first. An interrupted run
  can leave only a subset, and a whole-suite digest alone cannot show
  which tests changed. Behavior checks do not establish whether the reason
  for an edit or a no-change answer is correct. Review that claim separately.
- Trial states separate numeric marks, explicit abstentions, malformed
  responses, infrastructure failures and skipped ratings. Disagreement
  means unequal numeric marks. An incomplete group with no observed
  disagreement is inconclusive. Repeats of a judge do not add independent
  reviewers. An adjudicator can be consulted even after both reviewers
  abstain. Signed ballots alone cannot establish independent reading.
- For masked reviewers, `explanation.reviewer_coverage` separates the
  primary ballots from the adjudicator on each side. Missing answers
  have no assigned ballots. A variant with an abstention can be marked
  disputed without a numeric disagreement. The workflow's disputed
  list counts each affected variant once across both sides. Numeric
  trial counts and rating ranges include unused adjudicator marks.
  For example, primary marks of one and one with an unused mark of
  zero give a range of one and zero primary conflicts. A grade can
  also be present when only the adjudicator returned a number.
  A numeric ballot can coexist with an interrupted behavior check and
  an ungraded answer. None of these counts changes the policy or
  establishes reviewer quality.
- A very small change can round to zero. For v2 ratings,
  `explanation.rounded_unit_delta_sign` gives the sign of the mean change
  (subject minus baseline) by workflow when all units are graded, the
  displayed change is zero and every non-tied unit moved in the same
  direction. A positive change is worse on a lower-is-better metric.
  Mixed gains and losses can cancel. An absent sign does not prove equality.
- `explanation.paired_usage` selects variants where both sides attained
  the best score, one for higher or zero for lower. Compare the included
  IDs with `workflows[].counts` for all work. A model can use fewer tokens
  on this subset while using more across the run. Empty subsets report
  null usage. Check tokenizer identities before comparing token counts.
  The synthetic provider counts words and message allowances.
- Attempts count per-variant admissions. Token and time sums include
  retained deployment replies only. They exclude unobserved work and
  separate judge use. Batch replies can repeat the entire batch time.
  Continuous sessions can include waits between turns. Overlapping times
  cannot determine elapsed job time, throughput or a bill. Keep metered
  costs and the operator's wall clock separately.

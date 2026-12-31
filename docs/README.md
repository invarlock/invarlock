<div class="invarlock-hero" markdown>

<span id="what-will-you-check" class="invarlock-hero__kicker">Model change review</span>

# Check a model change

Compare a candidate with a baseline on the same cases. Test your release
criteria, then share signed evidence that another reviewer can check offline.

<div class="invarlock-hero__actions" markdown>

[Run the CPU quickstart](https://github.com/invarlock/invarlock/tree/main/examples/quickstart) ·
[Preview the report](assets/quickstart-report.png)

</div>

The quickstart verifies 50 saved pairs and writes an HTML report and a
signed receipt. It needs no model, GPU or API key.

</div>

## Try the installed CLI

[Install the core CLI](user-guide/getting-started.md#1-install-the-host-cli).
In a fresh directory, compare 80 pairs of synthetic results. You can run
this example offline without a model.

```bash
invarlock evaluate --init demo
invarlock evaluate demo/request.yaml --unsigned
invarlock report demo/artifacts/evidence --html review.html
```

Open `review.html`. Seven answers improved, but three went from correct
to wrong. All three changed to the same answer. Inspect `case-0` to see
whether a fallback response could explain the pattern.

The demo uses unsigned evidence for local review. Follow the
[captured results guide](user-guide/captured-results.md) to retest a case
or produce a signed handoff.

## Start with your task

Use [matching package and example versions](user-guide/getting-started.md#matching-wheels-and-examples)
when running an example from a checkout or release archive.

<div class="invarlock-path-grid" markdown>

<div class="invarlock-path" markdown>

### I have results

[Import paired records](user-guide/captured-results.md) from your evaluator.
Keep the output for each case so you can see where the two versions differ.

Have answers and a rubric? [Choose a judge](reference/judge-measurements.md)
or import saved ratings.

</div>

<div class="invarlock-path" markdown>

### I need to run a comparison

[Compare two local models](user-guide/getting-started.md) or
[capture fresh responses](user-guide/hosted-service-requalification.md)
from a hosted service. Live requests may incur charges.

For a new checkpoint, prompt or runtime, [choose a workflow](user-guide/change-scenarios.md).
If several tasks depend on the change, [review them together](user-guide/workflow-review.md#try-a-small-review)
and check each result separately.

</div>

<div class="invarlock-path" markdown>

### I received evidence

[Verify the comparison](user-guide/evidence-and-verification.md) against the
policy, signer and identities you approved independently.

If a check fails, [identify the cause](user-guide/verification-failure-lab.md)
before relying on the result.

</div>

<div class="invarlock-path" markdown>

### I need a release decision

[Prepare a decision brief](user-guide/client-handoff.md) that separates
the policy result, the reviewer's checks and the owner's decision.

Use the [acceptance checklist](assurance/acceptance-checklist.md) to identify
what still needs review.

</div>

</div>

## Evaluate, verify, report

<div class="invarlock-transaction" markdown>

<div class="invarlock-transaction__step" markdown>

<span class="invarlock-transaction__number">01 · Evaluator</span>

### `evaluate`

Run or import a comparison, apply your policy and sign the canonical evidence.
Use `--preflight` to check the setup before running models.

</div>

<div class="invarlock-transaction__step" markdown>

<span class="invarlock-transaction__number">02 · Reviewer</span>

### `verify`

Check the evidence and replay the analysis without new model calls.
The reviewer can issue a separate signed verification receipt.

</div>

<div class="invarlock-transaction__step" markdown>

<span class="invarlock-transaction__number">03 · Reader</span>

### `report`

Inspect the measured change, uncertainty and policy checks.
Generating a report does not perform recipient verification.

</div>

</div>

Check the options in your installed version.

```bash
invarlock evaluate --help
invarlock verify --help
invarlock report --help
```

Follow the [signed handoff example](user-guide/captured-results.md#signed-handoff)
for commands and keys. For automation, check the [CLI exit codes](reference/cli.md#exit-and-write-behavior)
and [report formats](reference/reports.md).

## Understand the result

**A verified result can show a regression.** Verification checks the submitted
evidence. The policy determines whether the measured change is acceptable for
the tested cases. The release owner decides whether those cases and thresholds
are enough to ship.

<span id="would-you-ship-this-change"></span>

### When a passing result is insufficient

In a separate [Mistral service comparison](https://github.com/invarlock/invarlock/blob/main/examples/hosted-service/references/mistral-7b-http/README.md),
the number of exact matches rose from 20 to 24.

<div class="invarlock-example">

<dl>
<div><dt>Baseline</dt><dd>5%</dd></div>
<div><dt>Candidate</dt><dd>6%</dd></div>
<div><dt>Net gain</dt><dd>+4</dd></div>
</dl>

<p>13 gained · 9 lost · 400 paired cases</p>

</div>

The policy limited regressions but set no minimum accuracy. The candidate
passed with just 6% of answers correct under the agreed scoring rule.

In 11 of the 13 gains, only trailing punctuation separated the old answer
from the reference. Ignoring trailing punctuation across all 400 pairs
turns the gain of four into a loss of 14. This exploratory check leaves
the recorded decision unchanged.

In the [worked review](https://github.com/invarlock/invarlock/blob/main/examples/client-review/README.md),
the release manager accepted a rehearsal and declined deployment. Decide
which differences matter and [set a minimum score](user-guide/schedule-and-policy.md)
before running your comparison.

## Find the right documentation<span id="find-the-detailed-contract"></span>

| Question | Read |
| --- | --- |
| What does a pass establish? | [Assurance case](assurance/assurance-case.md) · [Decision rules and calculations](assurance/decision-semantics.md) |
| What must I trust independently? | [Trust model](security/trust-model.md) · [Security practices](security/best-practices.md) |
| How do I integrate InvarLock? | [Python API](reference/api-guide.md) · [Supported evaluators](reference/evaluator-qualification.md) · [Configure runtime providers](user-guide/runtime-providers.md) · [Examples](https://github.com/invarlock/invarlock/tree/main/examples) |
| Where can I inspect published comparisons? | [Public evidence](user-guide/public-evidence.md#published-evidence) |

Check the [supported formats](reference/compatibility.md) before sharing
native evidence. Acceptance follows the recipient's current policy. The
pre-1.0 Python API may change between minor releases.

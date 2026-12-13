<div class="invarlock-hero" markdown>

<span id="what-will-you-check" class="invarlock-hero__kicker">Model change review</span>

# Would you ship this change?

<div class="invarlock-example">

<dl>
<div><dt>Baseline</dt><dd>5%</dd></div>
<div><dt>Candidate</dt><dd>6%</dd></div>
<div><dt>Exact matches</dt><dd>+4</dd></div>
</dl>

<p>13 gained · 9 lost · 400 paired cases</p>

</div>

The candidate passed the policy at 6% accuracy. The policy limited the drop
from baseline but set no minimum score. The fictional release owner declined
to ship it.

<div class="invarlock-hero__actions" markdown>

[Read the worked review](https://github.com/invarlock/invarlock/blob/main/examples/client-review/README.md) ·
[Try the CPU quickstart](https://github.com/invarlock/invarlock/tree/main/examples/quickstart)

</div>

</div>

## Start with your task

Both examples above use saved results. After setup, you can run them offline
without a model or API key. Use [matching package and example versions](user-guide/getting-started.md#matching-wheels-and-examples).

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

For example, a policy that limits regressions can still pass a model with low
accuracy. If the application needs a minimum score, include it when you
[set the policy](user-guide/schedule-and-policy.md).

## Find the detailed contract

| Question | Read |
| --- | --- |
| What does a pass establish? | [Assurance case](assurance/assurance-case.md) · [Decision semantics](assurance/decision-semantics.md) |
| What must I trust independently? | [Trust model](security/trust-model.md) · [Security practices](security/best-practices.md) |
| How do I integrate InvarLock? | [Python API](reference/api-guide.md) · [Supported evaluators](reference/evaluator-qualification.md) · [Runtime providers](user-guide/runtime-providers.md) · [Examples](https://github.com/invarlock/invarlock/tree/main/examples) |
| Where can I inspect published comparisons? | [Public evidence](user-guide/public-evidence.md#published-evidence) |

The [compatibility covenant](reference/compatibility.md) preserves verification
and ingestion of v0.13 evidence and receipts. Acceptance follows the recipient's
current policy. The pre-1.0 Python API may change between minor releases.

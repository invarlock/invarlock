<p align="center">
  <img
      src="https://raw.githubusercontent.com/invarlock/invarlock/v0.19.0/docs/assets/invarlock-logo.svg"
      alt="InvarLock"
      width="320"
    />
</p>

<p align="center"><strong>Test model changes. Verify results offline.</strong></p>

<p align="center">
  <a href="https://github.com/invarlock/invarlock/actions/workflows/ci.yml?query=branch%3Amain+event%3Apush"><img alt="CI" src="https://github.com/invarlock/invarlock/actions/workflows/ci.yml/badge.svg?branch=main&amp;event=push" /></a>
  <a href="https://pypi.org/project/invarlock/"><img alt="PyPI" src="https://img.shields.io/pypi/v/invarlock?label=PyPI&logo=pypi&labelColor=18150f&color=1f3a7a" /></a>
  <a href="https://www.python.org/downloads/release/python-3120/"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-1f3a7a?logo=python&logoColor=f4efe3&labelColor=18150f" /></a>
</p>

Compare a model, prompt or runtime change with a baseline on the same cases.
Share signed results so reviewers can check for regressions without API keys or another model run.

[Report preview](#read-the-report) · [12-second demo](#compare-workflows) · [Docs](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/README.md)

## Quickstart

Verify 50 saved pairs. This CPU example makes no new model calls.
Use Git, Python 3.12+ and a POSIX shell.

```bash
repo=invarlock/invarlock
git clone --depth 1 \
  "https://github.com/$repo"
cd invarlock
python -m venv .venv
. .venv/bin/activate
python -m pip install .
cd examples
python quickstart/run.py \
  --fixture \
  acceptance-handoff/golden
```

```text
PASS signed evidence verified
Decision: pass
```

`PASS` confirms the signature and replay. `Decision: pass` means the comparison
met its policy. **Verified evidence can also show a regression.**

These commands clone the default branch. For a published wheel, use the
[matching examples](https://github.com/invarlock/invarlock/blob/v0.19.0/examples/quickstart/README.md).

## Read the report

Open `invarlock-quickstart-output/evidence.html` from `examples/`. Both versions matched all
50 answers. The lower bound of the 95% confidence interval stayed above the
regression limit of −10 percentage points.

<p align="center">
  <img
    src="https://raw.githubusercontent.com/invarlock/invarlock/v0.19.0/docs/assets/quickstart-report.png"
    alt="Quickstart report. Both versions scored 50 out of 50. The 95% interval spans −7.135 to +7.135 percentage points, within the regression limit."
    width="536"
  />
</p>

Keep `verification.receipt.json` as the signed record. The HTML report does
not read the receipt. The demo uses a one-time verifier key. To repeat the
check, add `--output another-check` with a fresh directory name.

## Compare workflows

**Tool actions passed. Ticket intake regressed.** In this synthetic review,
the candidate made an extra permitted read and still wrote the right value
in both tool variants. For ticket `1001`, it returned `{}` instead of the
three required fields.

<details>
<summary>Watch the review · 12 seconds</summary>

<p align="center">
  <img
      src="https://raw.githubusercontent.com/invarlock/invarlock/v0.19.0/docs/assets/workflow-review.gif"
      alt="Synthetic review. Each version passed two of two tool variants. Intake fell from two passes to one. The evidence verified, the policy flagged a regression and the owner's decision is pending."
      width="520"
    />
</p>

</details>

[Workflow video (MP4)](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/assets/workflow-review.mp4?raw=true) · [Run offline](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/workflow-review.md#try-a-small-review)

Add `--reject` to the generator command to reproduce the empty ticket.
The signed evidence verifies even though the candidate failed a required
check. The owner still decides whether to release.

<a id="inspect-real-retained-examples"></a>
<a id="worked-example"></a>

## Mistral example

**Four extra matches hid nine losses.** In a separate [Mistral comparison](https://github.com/invarlock/invarlock/blob/v0.19.0/examples/hosted-service/references/mistral-7b-http/README.md),
exact matches rose from 20 to 24 across 400 cases. The scorer compared the
first field of each answer literally. In 11 of the 13 gains, only trailing
punctuation changed.

<details>
<summary>Mistral review · 12 seconds</summary>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/invarlock/invarlock/v0.19.0/docs/assets/mistral-review.gif"
    alt="The reviewer inspects 11 punctuation-only gains, including a dropped period after ultrasound, then seven losses where the word changed, including bird to window."
    width="520"
  />
</p>

</details>

[Mistral video (MP4)](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/assets/mistral-review.mp4?raw=true) · [Inspect cases](https://github.com/invarlock/invarlock/blob/v0.19.0/examples/client-review/README.md#look-past-the-average)

The comparison met its regression limit, but the policy set no minimum accuracy.
In the worked review, the release manager accepted the rehearsal and declined
deployment.

<details>
<summary>Rebuild the review offline</summary>

Use the checkout that contains this example. Start in `examples/`.

```bash
cd client-review
python build.py \
  --output ../../output/demo
```

Open `output/demo/index.html` from the repository root.
Under **Service handover**, choose
**Changed answers** to inspect the cases or **Release decision** for the rationale.

</details>

<a id="what-can-you-use-it-for"></a>
<a id="keep-your-evaluator-or-run-the-comparison-here"></a>

## Choose a workflow

- **I have results.** [Import paired records](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/captured-results.md)
  from [Promptfoo, Inspect AI or another supported evaluator](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/reference/evaluator-qualification.md).
  An aggregate score cannot substitute for per-case results.
- **I need a comparison.** [Test two versions](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/change-scenarios.md)
  or [capture fresh hosted responses](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/hosted-service-requalification.md).
  Verifying old evidence does not measure the service again.
- **I need to compare several workflows.** [Try a small offline review](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/workflow-review.md#try-a-small-review).
  Check structured answers and tool actions in one signed handoff, with a
  separate result for each workflow.
- **I need a release decision.** [Prepare a handoff](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/client-handoff.md)
  or [verify one you received](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/evidence-and-verification.md)
  with your own trusted inputs.

<a id="one-workflow-evaluate-verify-report"></a>

## How it works

In a [signed handoff](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/captured-results.md#signed-handoff),
the evaluator and reviewer use separate keys.

1. `invarlock evaluate` checks the comparison against your
   [policy](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/schedule-and-policy.md) and signs the evidence.
2. `invarlock verify` replays the checks using the reviewer's independently
   approved inputs and can issue a signed receipt.
3. `invarlock report` shows what changed, the uncertainty and which checks passed.

<details>
<summary>See the workflow and input requirements</summary>

<p align="center">
  <img
    src="https://raw.githubusercontent.com/invarlock/invarlock/v0.19.0/docs/assets/evaluation-verification-flow.svg"
    alt="Evaluate native comparisons, captured records, frozen answers or a workflow plan. Reviewers verify the evidence independently. Workflow reports also require a trust profile."
    width="472"
  />
</p>

[Open the full-size diagram](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/assets/evaluation-verification-flow.svg)

<a id="choose-a-scorer"></a>

[Choose a scorer](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/captured-results.md#use-the-three-built-in-scorers)
for expected answers, reference log probabilities or saved answers with a rubric.
For complete provider sidecars, [try an offline import](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/getting-started.md#secondary-offline-import-smoke)
with the [import request](https://github.com/invarlock/invarlock/blob/v0.19.0/examples/request.yaml).

</details>

## What verification establishes

Reviewers can check the signer, expected inputs and policy without rerunning the original model.
A pass covers only the tested cases and thresholds. The release owner decides
whether that is enough to ship.

For hosted models, reviewers can inspect saved requests and responses and
replay the scoring. Those records cannot establish the provider's hidden
weights, internal instructions or overall model safety.

Native verification requires `invarlock/comparison-report-v3`. See
[supported formats and how to regenerate evidence](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/reference/compatibility.md).
Acceptance follows the recipient's current policy. Keep earlier signed packs
intact. To rebuild a comparison, import the original paired records and
provider observations or run a new evaluation. Verify the new pack using
independently approved inputs.

## Documentation and contributing

[Getting started](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/user-guide/getting-started.md) · [Examples](https://github.com/invarlock/invarlock/blob/v0.19.0/examples/README.md) ·
[CLI and exit codes](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/reference/cli.md#exit-and-write-behavior) · [Python API](https://github.com/invarlock/invarlock/blob/v0.19.0/docs/reference/api-guide.md) ·
[Changelog](https://github.com/invarlock/invarlock/blob/v0.19.0/CHANGELOG.md) · [Contributing](https://github.com/invarlock/invarlock/blob/v0.19.0/CONTRIBUTING.md) ·
[Security](https://github.com/invarlock/invarlock/blob/v0.19.0/SECURITY.md) · [Apache-2.0](https://github.com/invarlock/invarlock/blob/v0.19.0/LICENSE) · [Third-party notices](https://github.com/invarlock/invarlock/blob/v0.19.0/THIRD_PARTY_NOTICES.md)

[Native model and runtime comparisons](https://github.com/invarlock/invarlock/tree/v0.19.0/public_evidence) ·
[Evaluator handoffs](https://github.com/invarlock/invarlock/blob/v0.19.0/examples/evaluator-qualification/signed-transactions/README.md) ·
[10,260 saved judge ratings](https://github.com/invarlock/invarlock/blob/v0.19.0/examples/judge-measurements/references/k2-32b-luna-xhigh-heldout/README.md)

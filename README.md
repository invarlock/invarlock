<p align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="docs/assets/invarlock-logo-dark.svg"
    />
    <img
      src="docs/assets/invarlock-logo.svg"
      alt="InvarLock"
      width="420"
    />
  </picture>
</p>

<p align="center"><strong>A model passed at 6% accuracy. Would you ship it?</strong></p>

<p align="center">
  <a href="https://github.com/invarlock/invarlock/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/invarlock/invarlock/ci.yml?branch=main&label=CI&logo=github&labelColor=18150f" /></a>
  <a href="https://pypi.org/project/invarlock/"><img alt="PyPI" src="https://img.shields.io/pypi/v/invarlock?label=PyPI&logo=pypi&labelColor=18150f&color=1f3a7a" /></a>
  <a href="https://invarlock.github.io/invarlock/"><img alt="Docs" src="https://img.shields.io/badge/docs-quickstart-1f3a7a?labelColor=18150f" /></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1f3a7a?labelColor=18150f" /></a>
  <a href="https://www.python.org/downloads/release/python-3120/"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-1f3a7a?logo=python&logoColor=f4efe3&labelColor=18150f" /></a>
</p>

**InvarLock compares a model, prompt or runtime change against your release
criteria.** Reviewers can check the signed evidence offline without your API
keys or another model run.

| [Mistral comparison](examples/hosted-service/references/mistral-7b-http/README.md) | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| Exact matches | 20 / 400 | 24 / 400 | 13 gained, 9 lost |
| Accuracy | 5% | 6% | +1 percentage point |

The policy limited regressions but set no minimum accuracy. The change passed.
In the [worked review](examples/client-review/README.md), the release manager
accepted a rehearsal and declined deployment.

## Quickstart

Verify a sample comparison on your CPU. This example makes no new model calls
and needs no GPU or API key. Start in the repository root with Python 3.12+
and a POSIX shell.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/quickstart/run.py \
  --fixture examples/acceptance-handoff/golden
```

```text
PASS signed evidence verified
Decision: pass
```

Open `invarlock-quickstart-output/evidence.html` to review the comparison.
Keep `verification.receipt.json` in the same folder as the signed record of
this check. The report does not read the receipt. The demo uses a one-time
verifier key. To repeat it, add `--output another-check` with a fresh directory name.

<details>
<summary>Using a published wheel?</summary>

Start in an empty directory with `curl` and `tar`. If the
[matching archive](docs/user-guide/getting-started.md#matching-wheels-and-examples)
is unavailable, stop. For a local build, use the exact checkout that built it.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install invarlock
INVARLOCK_VERSION="$(python -c 'from importlib.metadata import version; print(version("invarlock"))')"

curl -fsSLO \
  "https://github.com/invarlock/invarlock/archive/refs/tags/v${INVARLOCK_VERSION}.tar.gz" &&
tar -xzf "v${INVARLOCK_VERSION}.tar.gz" --strip-components=3 \
  "invarlock-${INVARLOCK_VERSION}/examples/quickstart" \
  "invarlock-${INVARLOCK_VERSION}/examples/acceptance-handoff/golden" &&

python run.py --fixture golden
```

</details>

## What can you use it for?

| Your goal | Start here |
| --- | --- |
| Test a fine-tune, quantization or runtime change | [Compare two versions](docs/user-guide/change-scenarios.md) |
| Check a change using results you already have | [Import per-case records](docs/user-guide/captured-results.md) |
| Recheck a hosted model after an update | [Capture fresh responses](docs/user-guide/hosted-service-requalification.md) |
| Give a release owner a decision brief | [Prepare a handoff](docs/user-guide/client-handoff.md) |
| Verify evidence someone sent you | [Set your own trust inputs](docs/user-guide/evidence-and-verification.md) |

## One workflow: evaluate, verify, report

<p align="center">
  <img
    src="docs/assets/evaluation-verification-flow.svg"
    alt="Native comparisons, captured records and frozen answers feed evaluation, followed by independent verification and reporting"
    width="100%"
  />
</p>

In a [signed handoff](docs/user-guide/captured-results.md#signed-handoff),
the evaluator and reviewer use separate keys.

1. `invarlock evaluate` checks the comparison against your
   [policy](docs/user-guide/schedule-and-policy.md), accounts for uncertainty
   and signs the evidence.
2. `invarlock verify` checks the evidence against the reviewer's independently
   approved inputs and can issue a signed receipt.
3. `invarlock report` shows the measured change, uncertainty and checks
   that passed or failed.

For CI, check the [exit codes](docs/reference/cli.md#exit-and-write-behavior).

## Choose a scorer

| If you have… | Use |
| --- | --- |
| An expected answer for each case | Exact match (`exact_match`) |
| Reference log probabilities, UTF-8 byte counts and tokenizer metadata | Normalized log loss (`normalized_nll_per_utf8_byte`) |
| Saved answers and a rubric | [Bounded judge ratings](docs/reference/judge-measurements.md) (`judge`) |

## Keep your evaluator or run the comparison here

- **Import results** from [supported evaluators](docs/reference/evaluator-qualification.md).
  An aggregate score cannot substitute for paired records.
- **Run models locally** with a [pinned runtime image](docs/user-guide/getting-started.md).
  With complete provider sidecars, the [import request](examples/request.yaml)
  omits `--runtime-image` and `--runtime-image-digest`.
- **Check a hosted service** using saved requests, responses, identities and
  timestamps. Reviewers can inspect each exchange and replay the scoring.
  Verifying old evidence does not measure the service again. The records
  cannot establish hidden weights, internal instructions or overall model safety.

## Inspect real retained examples

To see which matches changed in the Mistral example, build the decision briefs
offline from the same checkout.

```bash
python examples/client-review/build.py --output output/client-review-worked
```

Open `output/client-review-worked/index.html`. Under **Service handover**,
choose **Decision brief** to see the policy result, verification status and
owner's decision.

- [Native model and runtime comparisons](public_evidence)
- [Evaluator handoffs](examples/evaluator-qualification/signed-transactions/README.md)
- [10,260 saved judge ratings](examples/judge-measurements/references/k2-32b-luna-xhigh-heldout/README.md)

## What verification establishes

The reviewer checks the signer, expected inputs and policy, then replays the
supported analysis without rerunning the original model. **A verified result
can still show a regression.** A pass covers only the tested cases and thresholds.
The release owner decides whether that is enough to ship.

Under the [compatibility policy](docs/reference/compatibility.md),
v0.13 evidence and receipts remain verifiable and ingestible.
Acceptance uses the recipient's current policy.

## Documentation and contributing

[Getting started](docs/user-guide/getting-started.md) · [Examples](examples) ·
[CLI](docs/reference/cli.md) · [Python API](docs/reference/api-guide.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
[Security](SECURITY.md) · [Apache-2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

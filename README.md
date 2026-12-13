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

<p align="center"><strong>Regression testing and independent verification for model changes.</strong></p>

<p align="center">
  <a href="https://github.com/invarlock/invarlock/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/invarlock/invarlock/ci.yml?branch=main&label=CI&logo=github&labelColor=18150f" /></a>
  <a href="https://pypi.org/project/invarlock/"><img alt="PyPI" src="https://img.shields.io/pypi/v/invarlock?label=PyPI&logo=pypi&labelColor=18150f&color=1f3a7a" /></a>
  <a href="https://invarlock.github.io/invarlock/"><img alt="Docs" src="https://img.shields.io/badge/docs-quickstart-1f3a7a?labelColor=18150f" /></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1f3a7a?labelColor=18150f" /></a>
  <a href="https://www.python.org/downloads/release/python-3120/"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-1f3a7a?logo=python&logoColor=f4efe3&labelColor=18150f" /></a>
</p>

Compare a model, prompt or runtime change with a baseline on the same cases.
InvarLock checks your release criteria. Reviewers can verify signed results
offline without your API keys or another model run.

[Report preview](#read-the-report) · [Docs](docs/README.md) · [Examples](examples/README.md)

## Quickstart

Run from the repository root with Python 3.12+ and a POSIX shell.
This CPU example makes no new model calls and needs no API key.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/quickstart/run.py \
  --fixture \
  examples/acceptance-handoff/golden
```

```text
PASS signed evidence verified
Decision: pass
```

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

## Read the report

Open `invarlock-quickstart-output/evidence.html`. Both versions matched all
50 answers. The lower bound of the 95% confidence interval stayed above the
policy limit of −10 percentage points.

<p align="center">
  <img
    src="docs/assets/quickstart-report.png"
    alt="Quickstart report. Both versions scored 50 out of 50. The 95% interval spans −7.135 to +7.135 percentage points, within the regression limit."
    width="536"
  />
</p>

Keep `verification.receipt.json` as the signed record of this check.
The report does not read the receipt. The demo uses a one-time verifier
key. To repeat it, add `--output another-check` with a fresh directory name.

<a id="one-workflow-evaluate-verify-report"></a>

## How it works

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

<a id="what-can-you-use-it-for"></a>
<a id="keep-your-evaluator-or-run-the-comparison-here"></a>

## Choose a workflow

- **Compare two versions.** [Test a fine-tune, quantization or runtime change](docs/user-guide/change-scenarios.md)
  with a [pinned runtime image](docs/user-guide/getting-started.md).
- **Use your evaluator.** [Import paired records](docs/user-guide/captured-results.md)
  from a [supported evaluator](docs/reference/evaluator-qualification.md).
  An aggregate score cannot substitute for per-case results.
  With complete provider sidecars, the [import request](examples/request.yaml)
  omits `--runtime-image` and `--runtime-image-digest`.
- **Recheck a hosted model.** [Capture fresh responses](docs/user-guide/hosted-service-requalification.md)
  after an update. Verifying old evidence does not measure the service again.
- **Share a decision.** [Prepare a handoff](docs/user-guide/client-handoff.md)
  for a release owner or [verify one you received](docs/user-guide/evidence-and-verification.md)
  with your own trust inputs.

## Choose a scorer

- **Expected answers** use exact match (`exact_match`).
- **Reference log probabilities** use normalized log loss
  (`normalized_nll_per_utf8_byte`). Supply UTF-8 byte counts and tokenizer metadata.
- **Saved answers and a rubric** support
  [bounded judge ratings](docs/reference/judge-measurements.md) (`judge`).

<a id="inspect-real-retained-examples"></a>

## Worked example

A [Mistral service comparison](examples/hosted-service/references/mistral-7b-http/README.md)
used 400 paired cases. It scored the first field of each answer literally,
including punctuation.

| Exact matches | Count |
| --- | ---: |
| Baseline | 20 of 400 (5%) |
| Candidate | 24 of 400 (6%) |
| Gained | 13 |
| Lost | 9 |

The comparison passed because the policy limited regressions and set no
minimum accuracy. In the [worked review](examples/client-review/README.md),
the release manager accepted the rehearsal and declined deployment.

Build the reviews offline from the repository root.

```bash
python examples/client-review/build.py \
  --output output/client-review-worked
```

Open `output/client-review-worked/index.html`. Under **Service handover**,
choose **Release decision** for the owner's rationale or **Changed answers**
to inspect the gains and losses.

- [Native model and runtime comparisons](public_evidence)
- [Evaluator handoffs](examples/evaluator-qualification/signed-transactions/README.md)
- [10,260 saved judge ratings](examples/judge-measurements/references/k2-32b-luna-xhigh-heldout/README.md)

## What verification establishes

The reviewer checks the signer, expected inputs and policy, then replays the
supported analysis without rerunning the original model. **A verified result
can still show a regression.** A pass covers only the tested cases and thresholds.
The release owner decides whether that is enough to ship.

For hosted models, reviewers can inspect saved requests and responses and
replay the scoring. Those records cannot establish the provider's hidden
weights, internal instructions or overall model safety.

Under the [compatibility policy](docs/reference/compatibility.md),
v0.13 evidence and receipts remain verifiable and ingestible.
Acceptance uses the recipient's current policy.

## Documentation and contributing

[Getting started](docs/user-guide/getting-started.md) · [Examples](examples) ·
[CLI](docs/reference/cli.md) · [Python API](docs/reference/api-guide.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
[Security](SECURITY.md) · [Apache-2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

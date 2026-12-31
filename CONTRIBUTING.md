# Contributing to InvarLock

Start with the [CPU quickstart](examples/quickstart/README.md) to verify a
retained comparison and render a report without running a model. For existing
evaluator exports, follow the [captured-results guide](docs/user-guide/captured-results.md).

Keep the responsibilities of the three commands distinct. `invarlock evaluate`
produces evidence, `invarlock verify` checks it against independent inputs and
`invarlock report` presents the result. Preserve the assurance limits of each
evidence format.

## Branches and release promotion

Open implementation and release-preparation PRs from `work/` branches to
`staging/next`. Promote reviewed staging changes through `release/vX.Y.Z` to
`main`. The required `release-branch` check rejects other main PR heads,
including direct staging, work and Dependabot branches, and release-named
branches from forks. It does not replace code-owner approval or release checks.
See the [workflow guide](.github/WORKFLOWS.md#security-and-release) for the
matching main ruleset requirement.

## Development setup

InvarLock requires Python 3.12 or newer. Use Python 3.13 to match the main CI
jobs; Python 3.12 has a separate minimum-version gate. Hosted Linux CI and release
workflows select Ubuntu 26.04 explicitly. The OS label fixes the Ubuntu release.
Runner images and preinstalled tools can still change.

Hosted jobs use the runner's temporary directory on disk because Ubuntu 26.04 can
mount `/tmp` as a quota-limited RAM disk; see the
[runner-image report](https://github.com/actions/runner-images/issues/14777).
Keep the temporary-storage setup when adding hosted jobs. Docker actions use a
temporary path inside their own filesystem instead of inheriting the host path.

All automatic and manual CI, evaluator SDK capture, container smoke and
documentation workflows use Ubuntu 26.04. Manual CI retains `full=false`
for standard checks, including minimum-Python and coverage shards, and
`full=true` for complete repository and distribution checks. Standard and full
runs use separate concurrency groups. To qualify a future runner change, exercise both CI modes,
SDK capture, Docker/Podman and documentation, plus the release workflow's
non-publishing branch validation. These checks do not exercise production
publication credentials, tagged attestations or GPU hosts.

Documentation tooling requires Node.js 22.18 or newer and npm. Clone the repository, create a virtual
environment, and install the development dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements/workflows/pip-bootstrap.txt
python -m pip install uv==0.13.4
python scripts/security/build_hardened_accelerate_wheel.py bootstrap
python scripts/security/build_restricted_pillow_wheel.py
uv sync --locked --group dev --group runtime-test
npm ci
```

The builders verify the hardened Accelerate wheel and the restricted Pillow
wheel for your platform in [`runtime/wheels`](runtime/wheels/README.md). Keep `uv` on
`PATH` for lock, distribution and dependency checks. Maintainer tools use
dependency groups. Published extras contain only optional product features.

The offline documentation tests run `openssl genpkey` for Ed25519 keys.
On macOS, check `openssl version` in the test shell. If it selects a
LibreSSL build without Ed25519 support, put OpenSSL 3 first on `PATH`.

For workflow changes, install ShellCheck and the same `actionlint` version as
CI. With Go installed, run the following command and add Go's binary directory
to `PATH`.

```bash
go install github.com/rhysd/actionlint/cmd/actionlint@v1.7.7
```

The label entry in `.github/actionlint.yaml` lets the linter recognize Ubuntu
26.04. The workflow's `runs-on` setting selects the hosted image.

For the Linux x86_64 CI dependency setup on Ubuntu 26.04, create a separate Python 3.13
environment and run:

```bash
python scripts/security/build_hardened_accelerate_wheel.py bootstrap
python scripts/security/build_restricted_pillow_wheel.py
python -m pip install --require-hashes --find-links runtime/wheels \
  -r requirements/workflows/ci-hf-py313.txt
python -m build --wheel --no-isolation
python -m pip install --no-deps --force-reinstall dist/*.whl
```

Use the matching `py312` lock for Python 3.12. These locks include the build
requirements needed by `--no-isolation`. Do not use an editable install as
evidence that the wheel contains every module, entry point, and schema.

Run the local gate before opening a pull request:

```bash
make verify-fast
```

`make verify` and `make verify-fast` run disjoint general and runtime suites concurrently with
bounded pytest-xdist workers. Examples run once, separately from the other tests.
`make coverage-enforce` runs up to three disjoint groups concurrently, with
two workers per group by default. Pass overrides as Make command-line arguments
when diagnosing a failure sequentially:

```bash
make verify-fast VERIFY_TARGET_JOBS=1 PYTEST_WORKERS=0
make coverage-enforce COVERAGE_TARGET_JOBS=1 PYTEST_WORKERS=0
```

`make verify` adds the complete test suite and strict documentation build.
Some integration tests download pinned model artifacts. It does not include
the separate coverage, distribution, workflow, lock, or dependency-audit gates
listed below. Run them for the affected surface before requesting review.

## Repository shape

- `src/invarlock/` contains the request transaction, provider ABI, canonical
  evidence bundle, independent verifier, and report renderer. Captured records,
  comparison, and record contracts have evaluator-neutral implementation owners
  behind the same `invarlock.engine` facade. The same package contains the
  built-in GGUF, TensorRT-LLM, Hugging Face vision-text, diagnostics and
  judge-measurement implementations.
- `contracts/` contains the shipped JSON contracts.
- `tests/` mirrors the maintained runtime, contract, evidence, CLI, and release
  surfaces.
- `scripts/` contains repository checks, release validation, and security
  utilities used by maintainers; user-facing operations remain in the installed
  CLI.

Hugging Face Transformers is the built-in reference provider. Maintained
first-party adapters are shipped in the same wheel and implement the provider
ABI without importing their optional execution backends during discovery or
CLI help. Source runtime preparation uses dependency groups such as `hf` and
`runtime-test`; maintained runtime images include their execution dependencies.
The public `diagnostics`, `vision-text` and `judge` extras install optional
feature dependencies.

## Contract changes

The request, runtime manifest, provider evidence, evidence pack, signed
verification receipt, and captured run, policy, and evidence formats are
security boundaries. Contract changes must:

1. start with adversarial tests that demonstrate the intended failure mode;
2. keep schemas closed with `additionalProperties: false` where applicable;
3. authenticate every interpreted path, digest, identity, and policy input;
4. preserve independent verifier-owned trust anchors;
5. fail closed on missing, ambiguous, or unsupported inputs; and
6. update the root and packaged contract copies together with
   `make contracts-sync`.

The project is pre-1.0 and currently uses one canonical version of each public
contract. Do not add compatibility readers or parallel contract generations
without a concrete interoperability requirement.

## Provider changes

A provider owns artifact identification, deterministic paired scoring, runtime
facts, and its authenticated evidence sidecars. The core owns pairing, canonical
publication, policy evaluation, verification, and reporting. Providers must not
select acceptance thresholds or mutate the evidence contract.

Provider tests should cover:

- exact artifact identity and immutable runtime bindings;
- offline and no-remote-code behavior;
- pairing and record-order preservation;
- deterministic settings and timeout behavior;
- receipt and scoring-observation cross-binding; and
- rejection of unsupported settings and missing dependencies.

## Tests and quality

Use pytest for behavior and adversarial tests, Ruff for lint and formatting,
mypy for the Python package, MkDocs plus markdownlint/cspell for docs, and
actionlint for workflows. Annotate function parameters and return types
throughout `src/invarlock`, including private helpers. Run `make typecheck` to
check the package. Avoid repository-specific meta-frameworks when an
established tool expresses the same check.

Useful targets:

```bash
make test-fast
make trust-smoke
make lint
make docs-check
make workflow-lint
make coverage-enforce
make dist-check
```

To compare local changes, run
`python scripts/checks/benchmarks.py help version report constant varied judge`
on Linux or macOS. The command measures CLI startup, a default report for
400 recorded pairs, two large comparisons and the judge policy tests in
fresh processes. Compare repeated runs on the same host and interpreter.
Check that every case passed before using the reported wall time and peak
memory.

Choose additional gates from the change, rather than treating `verify-fast`
as the complete pull-request check:

| Changed surface | Additional validation |
| --- | --- |
| Python behavior or example launcher | Focused failing test first, then `make verify` and the applicable coverage target |
| Coverage across the repository | `make coverage-enforce` on Linux; CI enforces 95% combined and branch coverage, including per-file checks |
| Documentation or public command examples | `make docs-check` and `python -m pytest tests/docs -q`; exercise the documented commands |
| Entry points, imports, packaged schemas, or dependencies | `make install-smoke`; this includes `dist-check` and isolated wheel consumers |
| Captured evaluation behavior | Build and install the candidate wheel, then run `python examples/captured-results/wheel_smoke.py` and `python examples/captured-results/scorer_wheel_smoke.py --fixture examples/judge-measurements` |
| Native evaluator capture or mapping | `make evaluator-sdk-test EVALUATOR=<name>` for the changed native profile, then `make evaluator-parity-test` for all three scorers and SDK-free installed recipients; retain original source identities and observations |
| Evidence interpretation or verification | `make release-retained-evidence-compatibility`; retain the declared outcomes of historical evidence |
| Inspect qualification semantics | `make evaluator-inspect-semantics`; run a fresh source-bound qualification and preserve historical profiles and evidence |
| Batch evaluator qualification semantics | `make evaluator-batch-semantics`; replay the current profile's native rows and retain separate source-bound qualification artifacts |
| Scalar evaluator qualification semantics | `make evaluator-scalar-semantics`; qualify fresh outputs under the current literal profile and preserve historical runner identities |
| ModelKit package handoff | Run `tests/examples/test_modelkit_handoff.py` and the pinned real-CLI test described in the [handoff guide](docs/user-guide/modelkit-handoff.md) |
| K2 replay and retained results | Run `tests/examples/test_k2_*.py` and `tests/examples/test_captured_reference.py`. Follow the [offline replay instructions](examples/qualification/k2-horizon/README.md) and preserve original evidence. |
| Dependency declarations or locks | `make lock-sync` and `make security`, plus affected installed-package checks |
| GitHub Actions | `make workflow-lint` |

For new documentation pages, follow the
[page-type contracts](docs/reference/documentation.md#page-type-contracts), add
the path under its section in `mkdocs.yml` and update `EXPECTED_DOC_PAGES` in
`tests/docs/test_documentation.py`. The documentation build alone does not run
these page inventory and reader-contract tests.

Run `make pre-commit` for the repository hooks. Some hooks rewrite files;
review their changes and repeat affected validation before committing.

An evaluator integration is complete when its supported native result can use
the shared capture/import paths, preserve cases and task failures, expose relevant
scorer inputs and metadata, and pass installed preflight, evaluation, verification, reporting and
tamper rejection. Test missing inputs, conflicting identities and source grading
failures separately. Do not require an upstream grading step when InvarLock can
score the retained answers. Back advertised SDK shapes with actual SDK exports
passed through an independently installed core recipient for the supported scorer
combinations, and distinguish those serializer tests from new model-running
qualification.
The [capture recipes](examples/evaluator-qualification/maintained/CAPTURE.md)
describe the common boundary and the source-specific input requirements.

For full coverage, install the pinned judge SDK closure into the same test
interpreter and require its offline SDK tests instead of allowing skips:

```bash
python -m pip install --require-hashes \
  -r requirements/workflows/inspect-judge-tests-py313.txt
python -m pip install --require-hashes \
  -r requirements/workflows/langfuse-sdk-tests-py313.txt
python -m pip check
INVARLOCK_REQUIRE_INSPECT_SDK=1 \
INVARLOCK_REQUIRE_LANGFUSE_SDK=1 \
  make coverage-enforce
```

The SDK locks intentionally replace shared dependency versions with their pinned
closures; `pip check` verifies compatibility with the other test dependencies.
Use the matching `py312` lock for Python 3.12. The installed-SDK smoke gate
uses a separate environment, so its execution does not contribute coverage.

### Reading CI results

The complete coverage gate needs Linux descriptor execution. On other systems,
run a portable target such as `make coverage-examples` and report the Linux CI
result separately. Local `make verify-fast` includes behavioral tests. In
[standard CI](.github/workflows/ci.yml), check the jobs behind each result.

| Required result | What must pass |
| --- | --- |
| `verify-fast` | Installed wheel smoke for captured workflows, `verify-checks` for repository and capacity checks, `verify-packages` for distributions and SDKs, and all `evaluator-parity` groups |
| `minimum-python` | Python 3.12 test groups, installed packages and evaluator parity |
| `coverage` | `verify-fast`, all Python 3.13 coverage groups and the combined domain, file and branch thresholds |

A failed, cancelled or skipped prerequisite cannot satisfy its aggregate check.
Coverage groups run disjoint tests and retain timings with the measurements.
The minimum-Python suite filters out integration tests, while coverage runs the
integration parity cases in their own group. Each interpreter also runs
120 installed recipient checks in four groups of 30. These cover 114
profile, scorer and import route combinations plus six supplied Langfuse
capture cases. Run `make evaluator-parity-test` to check all 120 cases and
replay the retained campaigns.

The installed wheel smoke check gives early feedback on signed comparisons,
reports and rejection. The [workflow guide](.github/WORKFLOWS.md#feedback-time)
explains how to read complete PR timing and identify the last workflow.

The 12,000-record case runs under subprocess branch coverage. The 50,000-record
signed-recipient case runs without tracing in `verify-checks` and is marked
slow for `make verify`. Release validation runs the measured tests once and adds
slow and integration cases outside routine coverage.

Standard CI installs the hash-pinned Python dependencies directly, with the
cross-run uv cache disabled. Pre-commit caches its hook environments separately.

Coverage includes newly added example launchers: successful execution in a
separate smoke job does not collect their branch coverage. Add meaningful
tests under `tests/examples/`; do not weaken thresholds to make a change pass.

Changes to command output or reports must preserve policy outcomes, signed bytes,
recipient-owned trust inputs and documented exit codes. Test text and JSON
modes separately, including policy rejection, missing evidence and malformed
input. A rendered report must not inherit independent verification status from
a signature's presence. Retain the distinction between transaction publication,
recorded comparison decisions, and independent verification.

Tests must exercise production code and assert meaningful outcomes. A passing
test that only restates fixture data is not evidence that a user journey works.
`make dist-check` builds and validates the single `invarlock` wheel and source
distribution, including the built-in runtime and optional-feature modules.

For runtime launcher changes, run the opt-in real-container journey with a
working Docker or Podman engine. Commit the source being tested, create its
archive with `scripts/qualification_source.py create`, and supply
`RUNTIME_SOURCE_COMMIT`, `RUNTIME_SOURCE_BUNDLE`, and
`RUNTIME_SOURCE_BUNDLE_SHA256` to `make container-front-door-smoke`. The
[Container Front Door workflow](.github/workflows/container-front-door-smoke.yml)
shows the complete source authentication and installed-wheel procedure.
A skipped container test does not establish isolation or cleanup behavior.
The container gate includes network positive controls, resource limits,
interruption, exact-container cleanup, and failed-transaction publication checks.

Optional local workflow checks with `act` use the `.actrc` mapping for the
repository's `ubuntu-26.04` label. The pinned local image runs Ubuntu 24.04;
it provides workflow feedback but does not qualify the hosted Ubuntu 26.04
environment. Run `act --list --workflows .github/workflows/ci.yml` to inspect jobs,
or add `--dryrun --job verify-checks` instead of `--list` to preview one job.
Hosted CI remains required for runner, container and security validation.

Investigate dependency-audit failures even when the affected lock predates the
pull request. Follow the [dependency-audit policy](docs/security/dependency-audit.md)
for remediation and any explicitly approved, time-bounded exception.

## Documentation and public text

Document what the current repository does. Keep local paths, hosts, private
artifact locations, credentials, execution notes intended only for maintainers,
and unrelated product planning out of public files and pull requests. Examples
should use portable request-relative paths and placeholder digests.

Keep calendar dates and dated status updates out of maintained documentation.
Describe current behavior; use Git history and the changelog for the sequence
of changes. Public reference pages explain supported interfaces and failure
behavior, rather than narrating development experiments or internal reviews.

Describe the current revision without temporary publication-availability notices.
Keep the installation convention in getting-started: released wheels use the tag
archive matching `importlib.metadata.version("invarlock")`; local builds use the
same checkout as the wheel. Missing matching archives fail closed without a
mutable-branch fallback. Document changes to [supported formats](docs/reference/compatibility.md).
Keep original evidence and its provenance separate from regenerated examples.
Check that retired formats fail clearly and that current examples verify.

Formatting and spelling lint discover every tracked Markdown file through Git.
The public-text check also includes new Markdown files that Git does not ignore
and excludes Git-reported deletions. It rejects machine-specific paths, credential-like
values, and review-process wording. Update affected public surfaces together when
a product or release boundary changes. Stage intended new source and documentation files
before the final gates so checks that enumerate Git's file inventory include
them. Inspect the staged diff to keep generated artifacts, local evidence, and
secrets out of the change.

### Example guides

Write examples for a developer who knows Python and a terminal but has not read
InvarLock's contracts. Start with the task the example solves, who it is for and
what it produces. State setup requirements before commands, distinguish offline
fixtures from model execution or billed calls, and explain the expected result,
including intentional rejections. Define unfamiliar terms when first needed.
Put schema details and advanced reproduction steps after the shortest useful
path, or link to the relevant reference. Keep hardware and key requirements
beside the commands that need them. Historical evidence and attribution files
retain their original facts and identities.

The native-judge starter is also shipped as package data. When editing
`examples/native-judge/`, update the matching files in
`src/invarlock/_data/examples/native-judge/` and run
`python -m pytest tests/cli/test_native_evaluation_setup.py`. The consistency
check ensures `evaluate --init --example native-judge` delivers the same
instructions and inputs as the maintained example.

### Documentation type contracts

Choose the page type by the reader's task. Start with the page title, a
blank line and the matching blockquote from the
[page-type examples](docs/reference/documentation.md#page-type-contracts).
Keep the exact fields in order, with one paragraph per field. Put
introductions and diagrams after the block. The documentation landing
page has its own layout.

| The reader needs to… | Use | Include |
| --- | --- | --- |
| Complete a task | [User guide](docs/reference/documentation.md#user-guide) | Setup, steps, expected result, validation and recovery |
| Interpret a claim | [Assurance note](docs/reference/documentation.md#assurance-note) | Decision rule, enforcement, evidence, assumptions and limits |
| Look up an interface | [Reference](docs/reference/documentation.md#reference) | Inputs, defaults, outputs, failures and an example |
| Manage a risk | [Security guidance](docs/reference/documentation.md#security-guidance) | Adversaries, trust boundaries, controls, residual risk and response |

For assurance and security, use `In plain language` to explain the practical
consequence before introducing technical terms. Keep the scope of the claim
intact. In the body, choose headings that fit the subject and link to related
pages where the reader needs them.

Update `CHANGELOG.md` under `Unreleased` by logical user-facing change, not by
enumerating commits.

## Pull requests

Create branches with the `work/` prefix. Keep commits small enough to review,
but group implementation, tests, and documentation for one logical change.
Target `staging/next` for normal integration work. Run the relevant checks on
the final changes, inspect `git diff --check` and `git status`, and include
their outcomes in the pull request. Distinguish passed, failed, and skipped
checks; an earlier commit's result does not validate a later behavior change.
Pull requests should explain:

- the user or verifier problem being solved;
- the contract and trust-boundary impact;
- the validation performed; and
- any intentionally unsupported scope.

Do not include generated build output, local evidence, model weights, signing
keys, or caches. Report security issues through [SECURITY.md](SECURITY.md), not
a public issue.

By contributing, you agree that your work is licensed under Apache-2.0.

### Package descriptions

Edit each package's `README.md`; `packaging/README.md` is generated from it.
Repository links stay relative for branch and tag browsing. Package descriptions
use absolute links to the package version's release tag, including image URLs.
After README or version changes, run `make package-readmes-sync`, then
`make package-readmes-check`. Commit the generated descriptions with the source
change. They are included in source distributions for standalone rebuilds.
A pre-release build targets its future release tag; publish only after that tag
contains the linked files. The CI badge continues to describe the main branch.

Validate built wheel and source-distribution descriptions as well as rendering
with `readme-renderer[md]`. Check the logo, quickstart report, workflow demo
and workflow diagram at desktop and phone widths. Open both MP4 links and
follow the links to the Mistral case breakdown and retained evidence.
For the synthetic demo, add `--reject` to the generator command in the
[small review](docs/user-guide/workflow-review.md#try-a-small-review).
Compare the ticket and tool results with the signed observations.
When the quickstart report changes, rerun the root quickstart
and capture the opening of `evidence.html` for
`docs/assets/quickstart-report.png`. Keep the sample results and alt text in
sync. See [release verification](docs/reference/release-verification.md) for
the checks on the published descriptions.

# GitHub workflows

GitHub Actions validates the same maintained surfaces exposed by the Makefile.
Run `make workflow-lint` to check workflow YAML with actionlint and the shell
helpers in `scripts/ci` with ShellCheck.

## Continuous integration

- `ci.yml` runs repository checks, the Python 3.12 suite, Python 3.13 coverage,
  manual full verification, distribution checks, and the tag supply-chain
  backstop. Its `verify-checks` job verifies the checksum-pinned KitOps
  executable and runs `make verify-ci-checks`. After the repository scan,
  Make runs the installed Accelerate checks and full-capacity signed
  verification alongside the remaining repository checks.
  The installed wheel smoke job exercises evaluation, verification,
  reports and rejection independently while coverage jobs run disjoint test
  groups. `verify-fast` requires the smoke, repository, package and evaluator
  checks to pass. The required `coverage` job accepts only complete,
  successful measurements from the same source and enforces every coverage
  threshold. Each domain loads the combined data once for its individual file
  checks. The six reports can run concurrently when Make supports grouped
  output. Use `make coverage-report COVERAGE_TARGET_JOBS=1` on Linux to run
  them in sequence against already collected measurements. The branch check
  runs after all six reports succeed. Per-test timings are retained to
  diagnose slow runs. The `core-reporting` and `core-evidence` groups run
  report and evidence tests with their related CLI and guide checks. The two
  50,000-case budget checks exercise the complete signed schedule and the
  refusal one draw below the required budget independently.
- Pushes to `staging/next` run at most six coverage groups, four Python
  3.12 test groups and two groups per installed parity matrix at once. This
  leaves more runners available for concurrent PRs. Both test matrices
  list core, runtime, support and examples first so these longer jobs can
  start in the first batch. Staging can take longer to finish. The same
  checks run on every push and other events keep full matrix parallelism.
- Both Python versions run offline judge tests in `judge-offline`. Coverage
  runs the pinned Inspect SDK, configured judge and offline judge tutorial
  tests in `examples-judge-review`. Python 3.12 runs those tests in `runtime`.
  The client and runtime diagnostic tests stay in `runtime` on both versions.
  PR and release coverage use `evidence-replay` for longer judge and CLI
  replays. Python 3.12 keeps them in `judge-offline` and `support`.
- Standard CI installs the locked wheel dependencies, test tools, Pillow and
  AnyIO for core, offline comparison, reporting, reference and support tests.
  `scripts/ci/install_dependencies.sh` selects the lock files for each job
  from its Python version and shard. The full environment builds the hardened
  Accelerate wheel before resolving the locked dependencies.
  The offline judge exercises real deadlines with simulated providers.
  The installed parity checks use only the wheel dependencies and test tools.
  The runtime group runs link, wheel and rendering checks and the offline
  Python tutorial. Coverage also runs the Harness example and integration
  entry points there. Python 3.12 keeps those two files in the examples group
  under its normal marker filter. Each group installs the SDKs it exercises.
  The distribution checks build once, then test the wheel, Inspect and
  Langfuse concurrently in separate environments. The installed wheel
  smoke and combined coverage jobs use the same pinned uv version and
  hash-locked reporting dependencies. Both run `pip check` after installing
  the wheel.
- The maintenance suite covers the dependency installer, combined reports,
  composite action and OCI workflow. The offline example group also runs
  the wheel, ModelKit, answer capture and top-level script tests. The
  held-out judge archive runs with the other judge reference tests. Live
  evaluator helpers stay in the examples group with the SDKs enabled.
- The 24-pack judge and 32-pack comparison tests reconstruct the original
  captures in four offline processes before replaying receipts in catalog
  order. Each worker generates its own temporary verification keys for the
  comparisons. Command-line replay remains sequential. The 52-pack judge
  tests run on one worker so they can reuse the same verified archive.
- `container-front-door-smoke.yml` builds the final runtime image and exercises
  `evaluate`, `verify`, and `report` through the installed command surface.
  Each engine builds from the authenticated source while the host installs
  the pinned CPU runtime and test tools. Docker skips layer compression for
  its local smoke image. Four workers run the journeys against the finished
  image.
  They also check network isolation with positive controls, resource limits,
  interruption, exact-container cleanup, and failed evidence publication.
  Docker and Podman must each report every required test exactly once and
  pass it. The workflow matches the module and full test name, including
  each parameter value. When adding or renaming a case, update the required
  list in the workflow. The workflow tests compare it with pytest collection.
- `pre-commit.yml` runs the repository hooks for every pull request, including
  changes to shell scripts, TOML files and dependency locks.
- `repo-hygiene.yml` rejects generated artifacts and oversized files. Obsolete
  runs are cancelled; only the checks that inspect a change's history fetch it.
- `evaluator-sdk.yml` passes actual exports from 19 pinned evaluator SDKs through
  separate SDK-free installed recipients, exercising all three scorers and both
  import routes without model or service calls. Its jobs run for capture and
  recipe changes and for shared scorer, report, contract or recipient-dependency
  changes that can affect these journeys, or by explicit dispatch.
- The Python 3.12 and 3.13 parity jobs in [CI](workflows/ci.yml) check 114
  combinations of evaluator, scorer and import route against installed wheels.
  Six additional cases use supplied Langfuse fixtures to check that the recipient
  preserves the original files. Each interpreter runs four disjoint groups of
  30 cases with a fresh recipient for each group. The gate
  matches each group's JUnit output against the expected cases and rejects
  skips, duplicates and missing results. Full verification and release
  validation run the entire grid and replay the retained campaigns.

If a job caches Python dependencies, include every workflow lockfile it
installs in `cache-dependency-path`. Update that list when adding an
installation step or locked environment.

## Interpreting conditional test results

A skipped coverage case is not a successful check. Look for the matching
result on the same revision, including the parameters and interpreter.
Some checks are deliberately conditional on the host or the installed wheel.

| Prerequisite missing from the coverage job | Where to check the result |
| --- | --- |
| Installed evaluator recipient | Both Python parity matrices check generated and supplied captures. |
| Evaluator SDK or its native runner | The matching job in `evaluator-sdk.yml` exercises SDK capture and installed handoff. Check the selected SDK and test results because the workflow uses path filters. |
| Accelerate installed from the hardened wheel | `verify-checks` runs the isolated `hardened_accelerate_checks.py` suite. Its default invocation excludes the optional Harness check. |
| OPA and CUE | `policy-engine-interop` checks the fixture matrix and attempts to expand the recipient's supported contracts. |
| Gitleaks | `supply-chain-pr.yml` checks the scanner and verifies that broader exclusions break the boundary probe. |
| Docker or Podman | Both engine jobs require the authenticated tar build and the installed runtime journeys. |

Three host-specific probes need separate evidence. Run the llama.cpp refusal
test on a non-Linux host, and the MPS log-probability test on a Metal-capable
Mac. For the optional CPU likelihood check, point
`INVARLOCK_HARDENED_HARNESS_PYTHON` at an isolated interpreter with the
hardened Accelerate and cache-free LM Evaluation Harness wheels and run
`tests/scripts/test_hardened_accelerate_installed.py::test_installed_hardened_accelerate_harness`
with pytest. A passing SDK capture or standard Accelerate suite does not
establish this result.

## Feedback time

Standard CI starts coverage and wheel smoke together. The installed parity
checks and Python 3.12 jobs start once smoke finishes, even when it fails.
This leaves more runners available for long coverage groups when a PR
overlaps a staging push. A failed smoke still blocks `verify-fast` and the
coverage gate.

[Pull request timings](workflows/ci-timings.yml) runs after a push to
`staging/next` or on manual dispatch. The job summary covers up to 100 recent
successful PR heads from the latest 1,000 PR workflow runs. It measures elapsed time
from first creation to last update, including retries and optional workflows
that ran. The median, nearest-rank p95 and maximum use complete successes.
The summary counts other outcomes and main-branch heads separately. The
main branch guard also runs on PR edits, which can occur after testing ends.
Once 20 successes are available, a second table shows recent feedback time.
At 40 successes it compares the latest 20 with the previous 20. For delays
over three minutes in the latest group, it counts the workflows that
finished last. A tie counts once. These counts include queueing and may
reflect runner availability or dependencies between jobs.
Warnings flag p95 above three minutes and any success over five minutes.
The summary links to each overrun's last workflow. These warnings leave all
checks running. An early smoke result cannot satisfy the other gates.

If a merge queue is enabled, CI, documentation, repository hygiene and
CodeQL also run on the proposed merge group. The hygiene checks compare
the group's base with its integration revision. Queue configuration is a
separate repository setting.

## Documentation

- `docs-ci.yml` lints and builds the current documentation once and smoke-checks
  the documented CLI command surface through `make docs-live-fast`.
  Its weekly external-link job builds and serves the rendered site through
  `make docs-external-links`; manual runs can enable it with the
  `external_links` input.
- `docs-publish.yml` serializes MkDocs publication to `gh-pages`. `main` pushes
  update `latest`, while the production release workflow calls it from the
  exact release tag to update the immutable version path, `latest`, and
  `stable` in one commit. Release branches cannot publish implicitly.

## Security and release

- `codeql.yml` analyzes the complete core distribution and maintained scripts.
- [`supply-chain-pr.yml`](workflows/supply-chain-pr.yml) first audits the
  [maintained dependency locks](../docs/security/dependency-audit.md). It then
  scans commits in the pull request for secrets and audits the installed core
  and Hugging Face environments. If the lock audit fails, start with the
  `supply-chain-pr-cve-audit` artifact. A skipped installation check gives no
  result for that environment.
- `scorecards.yml` publishes OpenSSF Scorecard results.
- `secret-history.yml` is the scheduled full-history secret scan.
- `main-branch-guard.yml` supplies the required `release-branch` check for every
  pull request targeting `main`, including retargeted PRs. It accepts only a
  versioned `release/vX.Y.Z` head from the same repository. Work, staging and
  Dependabot branches must enter through `staging/next` and a release promotion.
  The job reads branch metadata without checking out or executing PR code.
  The main ruleset must require this check from the GitHub Actions app; a workflow
  file alone does not make its result mandatory. Keep code-owner review and the
  other required checks enabled. This is a branch-route restriction, not a
  substitute for version, ancestry, artifact or release-readiness verification.
- `release.yml` validates pre-tag candidates and builds, attests, and publishes
  tagged Python distributions. After verified production publication, it calls
  the reusable documentation publisher from the same tag; TestPyPI and
  bootstrap runs cannot publish documentation. A manual run with publication
  disabled and a candidate version exercises the Linux release gates without
  creating or moving a tag.
  The [release workflow](workflows/release.yml) divides the tests into
  non-overlapping groups. It combines their coverage reports and enforces the
  thresholds before attesting a tagged candidate.

The release workflow builds, validates, attests, and publishes one Python
distribution: `invarlock`. Judge collection, diagnostics, and all maintained
runtime providers are in core; optional dependencies are installed through the
`judge`, `diagnostics`, and `vision-text` extras. Hugging Face execution
dependencies come from the source-only `hf` dependency group and maintained
runtime environments. Provider-specific native runtime dependencies stay
outside the base wheel.

The candidate and hosted release steps pass their selected wheels to
`scripts/ci/smoke_release_wheel.sh`. It checks the installed version against
the resolved release tag and runs the core and optional consumers in separate
environments. Both steps use `scripts/release/core_wheel_consumers.py`,
the same consumer suite as local installed-wheel validation. It stages quickstart,
captured, judge, three-scorer and retained approval journeys outside the checkout
and checks signing, independent verification, reports and rejection exit codes
without installing optional dependency extras.

## Local checks

```bash
make verify-fast
make workflow-lint
make docs-check
make security
make dist-check
make evaluator-parity-test
make evaluator-sdk-test EVALUATOR=ragas
```

The SDK probes use the maintained evaluator package pins in isolated evaluator
environments. These pins do not lock every transitive SDK dependency. The
installed recipient gate uses the hash-locked core dependency set. SDK serializer
tests establish compatibility with the exercised source shape; they do not
establish new model or service measurements.

The container journey is opt-in because it builds an image from authenticated
committed source. Create the archive with `scripts/qualification_source.py`
and supply `RUNTIME_SOURCE_COMMIT`, `RUNTIME_SOURCE_BUNDLE`, and
`RUNTIME_SOURCE_BUNDLE_SHA256` to `make container-front-door-smoke`.
The [workflow](workflows/container-front-door-smoke.yml) contains the complete
source authentication and installed-wheel procedure.

## Dependency updates

Dependabot version updates target `staging/next`. If a security update targets
`main`, land the equivalent fix on `staging/next` and promote it through a
release branch. A Dependabot branch cannot pass the `release-branch` check.

The Python configuration uses the `uv` ecosystem to update `pyproject.toml` and
`uv.lock` together, following the [uv integration guide](https://docs.astral.sh/uv/guides/integration/dependabot/).
Code-owner review is requested through `CODEOWNERS`.

Before merging a dependency update, synchronize each affected hashed workflow
lock, build-tool pin, and tool hook. Dependabot's root lock update does not
regenerate those independent files. Use the existing compile recipes in
`scripts/security/refresh_pinned_requirements.sh`, keeping unrelated versions
fixed, and run the affected installed-package checks as well as `make
lock-sync` and `make security`. Audit failures require remediation even when
the affected dependency predates the pull request.

The fixed evaluator images derive explicitly versioned wheels from
SHA-256-pinned upstream wheels. Their upstream input requirement files remain
in the dependency-audit inventory. Preserve historical signed evidence and its
declared dependency identities when changing the current image build inputs.

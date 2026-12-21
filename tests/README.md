# Tests

The test tree follows the paired release-regression product: authenticated
schedule preparation, baseline and subject execution, canonical evidence
publication, independent verification, and report rendering.

## Markers

- `unit` covers isolated component behavior.
- `integration` covers external tools or complete user journeys.
- `regression` covers stability and reproducibility checks.
- `slow` covers long-running tests excluded from the fast lane.
- `manual` covers checks that require an environment not present in CI.
- `gpu` covers tests that require an accelerator.
- `notebook` covers Jupyter notebook behavior.
- `extras` covers tests that require optional provider dependencies.

The complete `tests/integration/` subtree receives the `integration` marker
through `tests/integration/conftest.py`.

## Organization

- `tests/core/` covers requests, identities, provider contracts, the public
  engine, schedules, scorer extensions, paired statistics, and runtime
  resources.
- `tests/runtime_providers/` covers the built-in Hugging Face provider and the
  strict identity contracts shared with the GGUF and TensorRT-LLM connectors.
- `tests/runtime/` covers evaluation transactions, runtime evidence, network
  policy, image contracts, and verification helpers.
- `tests/evidence_packs/` covers canonical publication, integrity,
  verification, signed receipts, and rendering.
- `tests/evaluation_records/` and `tests/evaluation_comparison/` cover captured
  evaluator facts, explicit input projections, deterministic scores, typed NLL
  and paired comparison replay.
- `tests/judge_measurements/` covers bounded plans, retained calls, reference
  modes, collection continuation, analysis and independent judge verification.
  Native and captured dispatch also have tests under `tests/core/`.
- `tests/evidence_sets/` covers recipient composition of deterministic and judge
  evidence without merging their statistical meanings.
- `tests/examples/` covers public launchers, installed scorer journeys and
  unchanged retained references, including the real Harness likelihood capture.
- `tests/reporting/` covers report views, comparison identities, interval charts,
  format consistency, escaping and local output behavior. Public evidence and
  behavioral-observation contracts also have dedicated tests in the evidence
  and repository-check suites.
- `tests/cli/` covers the installed `evaluate`, `verify`, and `report` surface,
  including fail-closed behavior.
- `tests/integration/` covers the offline public example, packaging isolation,
  and the opt-in container journey.
- `tests/ci/`, `tests/docs/`, `tests/lint/` and `tests/scripts/` cover
  workflows, documentation, imports, release checks and supply-chain controls.
- `tests/filesystem/` covers atomic filesystem operations.
- Narrow `_support*.py` helpers live beside the tests that share them;
  root-level `_repo_root.py` and `_support_evidence_pack_signing.py` provide
  repository discovery and test-only signing. Tests otherwise construct their
  inputs in pytest temporary directories or use the checked-in public
  transaction under `examples/`.
- `tests/diagnostics/` covers optional observations and their reporting limits.

Ordinary collection tests use substituted transports; they make no paid provider
calls. The optional Inspect SDK also has a pinned-SDK gate with mocked HTTP
transport. Retained model measurements and hosted judge qualification remain
separate evidence, with their original scopes and decisions.

Keep tests with the production surface that owns the behavior. When several
files need the same setup, import it from a nearby `_support_*.py` module.
This lets each test file run independently and keeps collection from running
another test file's setup. For example, the CLI and judge workflows both use
`tests/core/_support_native_judge.py` to build offline measurements.

Use `tests._support_scripts.load_script` to run a fresh copy of a repository
script without registering it in `sys.modules`. Build test-specific inputs and
fresh signing keys under `tmp_path`. Stable, maintainer-reviewed public fixtures
belong under `examples/`.

## Boundary and accounting regressions

The policy matrices in `tests/evaluation_comparison/test_policy_boundaries.py`
and `tests/judge_measurements/test_judge_policy_boundary_matrix.py` hold measured
inputs fixed and exercise active limits just below, exactly at and just above
the boundary. Require rejection on the stricter side as well as acceptance at
equality and on the looser side. Monotonicity alone also permits an accidentally
disabled gate. Pairwise checks verify that the configured gates compose; they
do not prove every input or higher-order interaction.

`tests/judge_measurements/test_accounting_sequences.py` compares incremental
admission/completion state with a fresh full import after each transition and
requires rejected mutations to leave state unchanged. These offline cases do
not qualify live-provider behavior, actual billing or every concurrency pattern.

## Typical invocations

Run the offline fast lane:

```bash
make test-fast
```

Choose the suite that matches your change.

| Command | Scope |
| --- | --- |
| `make test-integration` | Integration tests under `tests/integration/` |
| `make runtime-test` | Diagnostics, runtime, runtime providers and judge measurements |
| `make release-retained-evidence-compatibility` | Replay the published native comparisons and signed evaluator transactions |

Useful trust and release checks include:

```bash
make trust-smoke
make docs-check
make dist-check
```

The maintained verification and coverage targets use pytest-xdist by default:

```bash
make verify-fast
make coverage-enforce
make verify
```

`make coverage-enforce` requires at least 95% branch coverage for every
branch-bearing maintained module and for the repository-wide aggregate across
the core package, examples, qualification/release helpers, and repository
check/security scripts. It also requires at least 95% combined
statement-and-branch coverage for each module and aggregate suite, so a
well-covered distribution cannot mask a local gap. Each suite uses isolated
coverage data to prevent concurrent or stale runs from inflating a result. The
examples exemption manifest is limited to dependency-isolated or containerized
journeys with explicit alternate execution gates; those classes are excluded
from per-module and aggregate branch-coverage calculations instead of being
hidden by unrelated modules.
The complete runtime gate is Linux-authoritative because GGUF executes its pinned
backend through Linux descriptor paths. CI runs that exact gate on Linux; run
it through a Linux checkout or container when developing on another host
operating system.

Set `PYTEST_WORKERS=0` for an explicit sequential diagnostic run.

## Test quality and artifacts

Tests must execute production behavior and assert meaningful outcomes. A test
that merely restates fixture contents does not validate the user journey.

Use the narrowest boundary that can prove the contract:

- Prefer public APIs and complete transaction boundaries. Test a private helper
  directly when it owns a security or resource-limit invariant that cannot be
  observed precisely through a broader call.
- Acceptance tests that pass by not raising must execute a concrete validator,
  parser, or runtime boundary. Reaching the end of an otherwise inert test is
  not a meaningful outcome.
- Source and configuration assertions are appropriate for declarative surfaces
  such as workflow permissions, package metadata, and Make target composition.
  Parse structured formats and shared target definitions instead of slicing
  neighboring text. Pair executable shell or Python snippets with a behavioral
  test where practical.
- Keep environment and module mutation local to the test through pytest
  fixtures. Avoid blanket automatically applied repair fixtures that can hide
  leaked state or import failures.
- Coverage locates untested behavior; it does not justify tests written only to
  execute a line. Every added case should name the accepted result, rejected
  boundary, cleanup guarantee, or externally visible side effect it proves.

The evaluation evidence destination comes from `output.evidence` in the
request. Verification receipts and HTML reports use the explicit destinations
passed to the CLI. These outputs are no-clobber and should be written to pytest
temporary directories. The maintained public fixture stays under `examples/`;
tests should not create ad hoc repository-root output directories.

# Maintainer scripts

Use the [CPU quickstart](../examples/quickstart/README.md) for an offline
verification example. The installed CLI describes the inputs for each step.

```bash
invarlock evaluate --help
invarlock verify --help
invarlock report --help
```

This directory contains repository maintenance, release validation and
security checks.

## Maintained families

- `checks/` synchronizes packaged contracts and public evidence, checks
  documentation links and public text, enforces branch coverage, calibrates
  bounded judge statistics and checks the source tree for stray files.
- `release/` validates a clean release checkout and built distributions.
  `make dist-check` binds the single `invarlock` wheel and source archive to
  their exact checkout sources, metadata, and entry points. The providers,
  diagnostics and judge implementation ship in that distribution.
  `make install-smoke` then installs the pinned base dependency
  closure and the wheel in a disposable environment, runs
  `pip check`, and exercises provider discovery and conformance without using
  the checkout or user site. It selects the maintained Python 3.12 or 3.13
  lock for the invoking interpreter. The shared `release/core_wheel_consumers.py`
  stages five consumers outside the checkout: quickstart, captured evaluation,
  judge replay, the three-scorer SDK journey and a retained deployment receipt.
  Local installation checks and both release wheel jobs run this same inventory
  before testing the optional dependency surface.
- `security/` generates the SBOM and runs dependency vulnerability checks.
  `build_hardened_accelerate_wheel.py bootstrap` authenticates the upstream
  Accelerate build input and the deterministic hardened wheel in `runtime/wheels`
  before repository runtime installation. Both CPU and CUDA images use the same
  derivation. The audit retains the upstream vulnerability identity and requires
  the exact derived artifact before recognizing the checkpoint remediation.
- `authenticated_runtime_build.py` consumes an authenticated Git archive,
  validates Dockerfile base overrides as named `repository@sha256:...`
  manifest references, and can publish a no-clobber build statement. Raw local
  config IDs remain valid execution identities but are rejected as `FROM`
  inputs.
- `tensorrt_llm_canary_preflight.py` authenticates the closed engine tree,
  tokenizer contract, immutable image reference, and canonical input root
  before the TensorRT-LLM wrapper starts a GPU container.
- `qualification_render_preflight.py` authenticates a frozen qualification
  schedule and replays the exact tokenizer or processor rendering contract
  before an expensive runtime evaluation. It records path-free bindings and
  token bounds for Hugging Face text, TensorRT-LLM, and vision-text inputs; the
  GGUF profile verifies a signer-pinned live-prefix statement from the exact
  runtime because the published GGUF image exposes no separate tokenizer API.
- `select_workspace_python.sh` selects the repository Python interpreter used
  by the Makefile.

Ruff, mypy, pytest/pytest-cov, MkDocs, markdownlint, cspell, actionlint, build,
twine, pip-audit, and OSV provide the general lint, test, documentation,
packaging, and security gates. The Makefile composes those established tools.

## Qualification quota failures

`prepare_qualification_suites.py` preserves balanced group and answer quotas.
When their joint capacities are infeasible, it reports a conflicting set of
groups, the required row count, the count usable under the answer quotas, and
the shortfall. For example, groups A and B may jointly need four rows while all
their rows have answer X and only two X rows are allowed. Adding more X rows
would not repair that conflict.

The `QualificationQuotaError.conflict` mapping retains the complete group quotas,
usable capacity per answer, shortfall, requested count and maximum feasible
partial allocation under the requested quota ceilings. That partial flow is not
a promise that requesting that smaller count would satisfy its newly balanced
quotas. The exception message bounds the displayed group labels. This is a
capacity witness from the allocator's residual cut; it does not relax quotas,
change selection order, or certify that a benchmark is representative.

## Public evidence

`scripts/checks/check_public_evidence.py` validates the closed publication
index, carrier layout, local byte summaries, the receipt's Ed25519 signature
and embedded verifier-key fingerprint, and the receipt-to-manifest binding. It
does not substitute for cryptographic `invarlock verify` or signed-receipt
authorization against independent policy, runtime, evidence-signer, verifier,
and, for GGUF evidence, normalized-request anchors. An empty index is valid
only when it uses the status label
`Evidence not yet created`. The wheel contains a compact index; evidence may
be carried separately as a release asset.

Replay the retained release-reference pack through the current source-tree
verifier and renderer with:

```bash
make release-reference-journey
```

This creates a fresh verifier key and external trust profile, checks the pinned
Qwen3.8 27B evidence signature, integrity, acceptance verdict, and trust
anchors, and requires two separately rendered HTML reports to be
byte-identical. It does not rerun model inference or conversion and is not a
production trust decision.

Replay every retained public pack through the same current verifier with:

```bash
make release-public-evidence-compatibility
```

Replay the four retained evaluator-qualification transactions, including their
declared passing and integrity-valid policy-rejected outcomes, with:

```bash
make release-evaluator-qualification-compatibility
```

Use `make release-retained-evidence-compatibility` for both closed sets: seven
public packs plus four evaluator transactions. Each closed set must exactly
match its retained directories. Every replay uses separately pinned policy and
trust inputs, a fresh ephemeral verifier key and receipt, and two
byte-identical reports. The JSON result records each immutable pack-manifest
digest plus the fresh receipt and deterministic report digests. This is
release compatibility evidence, not a replacement for recipient-owned
verification or a new model or evaluator execution.

Refresh the byte-identical source and packaged indexes, then check both with:

```bash
make public-evidence-sync
make public-evidence-audit
```

## Release checks

Start with a clean checkout of the candidate commit. After `make install-smoke`,
create a SHA-256 manifest outside the checkout using the
[release preflight instructions](../docs/reference/release-verification.md#local-preflight-before-a-tag).
Pass that manifest to the read-only check.

```bash
make release-preflight RELEASE_PREFLIGHT_ARGS="\
  --release-sha COMMIT_SHA \
  --expected-version X.Y.Z \
  --hash-manifest PATH/TO/core-dist.sha256"
```

`COMMIT_SHA` must be the lowercase 40-character SHA of the clean checkout. The
hash manifest uses `sha256sum` format and lists exactly the core wheel and sdist
from `dist/` by base name. Pass `--json` when machine-readable output is
required. Preflight performs the complete eleven-pack retained-evidence
compatibility replay through the isolated candidate-wheel CLI without exposing
the checkout as Python source. Preflight does not approve or publish a release.

GGUF, TensorRT-LLM, and Hugging Face vision-text conformance commands are
shipped by the core distribution. The release workflow publishes the core
wheel and source archive together.

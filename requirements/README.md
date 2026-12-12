# Pinned Requirements

Pinned, hash-checked requirements support continuous integration,
documentation, release, security, and runtime-image builds.

## Layout

The Python workflow locks live in `requirements/workflows/`. Core and tooling
locks stay independent of model runtimes. Promptfoo has its own npm lock
in `examples/evaluator-qualification/locks/promptfoo/`.

### Runtime images and evaluators

Hugging Face locks select Torch for the target platform. Image locks also
select the backend. Match each evaluator to its base image.

| Image | CPU input | CUDA input |
| --- | --- | --- |
| Base runtime | `runtime-image.in` for x86_64 and aarch64 | `runtime-image-cu126.in` or `runtime-image-cu129.in` |
| LM Evaluation Harness and Inspect AI | `runtime-image.in` | `runtime-image-cu129.in` |
| OpenAI Evals Match | `evaluator-transaction-runtime.in` | `evaluator-transaction-runtime-cu129.in` |

The evaluator locks target Python 3.12 on Linux x86_64. Select the
`-py312.txt` lock for CPU or `-py312-cu129.txt` for CUDA 12.9. Evaluator
images run `pip check` against the installed runtime.

Before installing a Hugging Face lock, follow the
[wheel preparation steps](../runtime/wheels/README.md). Install with
`--require-hashes --find-links runtime/wheels` so pip checks the derived
`accelerate==1.14.0+invarlock.1` wheel against its locked hash.
`accelerate-upstream-wheel.txt` authenticates only the build input.
Never install it as a runtime requirement.

Inspect AI and Match record the lock digest in the worker manifest and
image labels. The Harness image builds a cache-free wheel and omits the unused
`sqlitedict` dependency. Match uses a restricted Evals wheel. Each build
authenticates its upstream wheel separately. See
[how the images restrict dependencies](../docs/security/dependency-audit.md#restricted-evaluator-images).

### Installed wheel checks

Choose the lock matching Python 3.12 or 3.13. Use a separate environment
for each dependency set when testing a candidate wheel.

| Lock prefix | What it checks |
| --- | --- |
| `release-install` | Core dependencies from `release-install.in`, without NumPy or Pillow |
| `release-options` | The `diagnostics` and `vision-text` extras from `release-options.in` |
| `inspect-judge-tests` | The `judge` extra with OpenAI, OpenRouter, Anthropic and Google clients |

The distribution metadata defines the dependencies users receive. These
locks reproduce the installation checks. The base install requires neither
a provider SDK nor a model runtime.

## Refresh

From the repository root, regenerate the workflow locks.

```bash
bash scripts/security/refresh_pinned_requirements.sh
```

The refresh script prepares and verifies the hardened Accelerate and
restricted Evals wheels before resolving the workflow locks. Maintain
these two bootstrap files separately.

- `pip-bootstrap.txt` contains the Python-version-independent pip bootstrap
  wheel and source hashes already reviewed in `release-security-py313.txt`;
- `runtime-wheel-build-py312.txt` contains only the versions and hashes needed
  to build the `invarlock` wheel without build isolation.

When their source pins change, update those files in the same review,
confirm each hash against the downloaded index artifact, and keep their inline
ownership comments. The refresh script does not rewrite them.

When changing an upstream
Accelerate, Harness or Evals wheel, review the corresponding
`*-upstream-wheel.txt` hash and derivation script together.

`workflows/k2-campaign-py312.txt` is owned by the authenticated K2 runtime recipe
in [source review](../examples/qualification/k2-horizon/source-review.md#source-derivation-and-runtime-gate).
The general refresh script does not regenerate it. Preserve its frozen target,
source derivation, build and kernel inputs, and vendor wheel hashes. Its
regeneration command constrains existing versions; deliberate updates require
reviewing the changed closure and repeating the image checks. This optional
campaign runtime does not change the core installation requirements.

After refreshing, run the lock and security checks:

```bash
make lock-sync
make cve-audit
```

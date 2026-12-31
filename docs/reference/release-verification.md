# Release and distribution verification

> **Reference**
>
> **Surface:** The core distribution, release checks, provenance and
> installation checks.
>
> **Stability:** Version and ABI compatibility rules are public. Workflow
> details can change while preserving those checks.
>
> **Use this page when:** Building, publishing, installing or independently
> checking a release.

InvarLock ships one Python distribution, `invarlock`, as one wheel and
one source archive. Both contain the license and must match the release
version, source and metadata.

| Installation | What it adds |
| --- | --- |
| Core | Engine, contracts, maintained provider integrations, offline judge import and replay, verification and reporting |
| `invarlock[diagnostics]` | NumPy for optional observation-only diagnostics |
| `invarlock[vision-text]` | Pillow for vision-text support |
| `invarlock[judge]` | Pinned Inspect, OpenAI/OpenRouter, Anthropic, Google and HTTP client dependencies for hosted judge collection |

The optional [native JSON encoder](https://github.com/invarlock/invarlock/tree/main/runtime/native-canonical)
is built separately for the host. It is outside the core release archive
pair and has its own version. Offline vLLM execution uses a separate
runtime image. Checking the provider entry point does not load a model.

The local and OpenAI-compatible collectors do not require the Inspect
extra. Native model execution still needs the appropriate backend,
runtime resources and model artifacts. The source-only `hf` dependency
group is separate from published extras.

Each maintained runtime provider ships with the core version. Check that
its entry point resolves to the expected implementation and both sides
report runtime-provider ABI `1`. Third-party providers have independent
versions and require explicit authorization.

## What the release workflow checks

The [release workflow](https://github.com/invarlock/invarlock/blob/main/.github/workflows/release.yml)
separates validation, candidate creation and publication.

| Event | Inputs | Result |
| --- | --- | --- |
| Manual branch validation | `publish: false`, empty `release_tag`, `candidate_version` without the leading `v` | Validate the event commit without creating a tag or publishable candidate. |
| Version tag push | Protected tag such as `vX.Y.Z` | Validate the resolved commit, build the distribution pair and attest it. No index upload. |
| Manual publication | Tag ref, `publish: true`, `release_tag`, empty `candidate_version`, successful tag-push `candidate_run_id` and `target` | Authenticate the earlier candidate, publish those archives and verify the hosted files. |

For tag builds and publication the resolved tag commit must equal the
workflow event commit. Before tagging, run branch validation from the
candidate branch. The branch and tag checks cover the following work.

1. Run tests in coverage groups, combine the measurements and enforce the
   required thresholds. Run supplemental tests plus documentation, contract,
   static and workflow checks.
2. Audit maintained locks and scan the release history range for secrets.
3. Build one wheel and one source distribution. Record their SHA-256
   digests in `SHA256SUMS`. Run `twine check`, verify archive contents
   against the source and render the package descriptions.
4. Run preflight from a clean detached checkout. Replay the seven public
   packs and four evaluator transactions through the isolated candidate CLI.
5. Exercise installed recipients across 19 evaluator profiles and replay
   the retained evaluator campaigns. Check minimal and optional wheel
   installations and qualify the optional judge SDK separately.
6. Audit the installed core environment and produce its software bill of
   materials (SBOM). Recheck the ledger before uploading the distributions.

Validation jobs use read-only repository permissions. Only a tag push
runs the provenance job after both the build and coverage checks succeed.
That job downloads the validated distributions, rechecks the ledger and
uses its own identity token and attestation permissions. Verify the
[GitHub build attestation](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations)
against each subject digest, the trusted workflow identity and your
provenance policy.

| Workflow artifact | Configured retention |
| --- | --- |
| `dist` with both archives and `SHA256SUMS` | 14 days |
| `release-candidate-provenance` from the tag run | 14 days |
| `release-sbom` | 3 days |
| `release-cve-audit` | 30 days |
| `publish-dist` staged for a publication run | 1 day |

Collect the SBOM before its shorter retention expires. Complete publication
while the original tag-run artifacts are available. These checks establish
compatibility for the exercised package and fixtures. They cannot qualify
a new model, image, accelerator, dataset or policy.

## Local preflight before a tag

Start at the candidate commit in a clean checkout with the development
dependencies installed. Use Python 3.12 or 3.13 so the matching release
locks are available. Set the system temporary directory outside the
checkout. The checks reject tracked changes and untracked files reported
by Git.

`make dist-check` rebuilds the distribution directory and checks the
archives against the checkout. `make install-smoke` includes that target
and tests the minimal and optional installations in separate temporary
environments. Run it before writing the ledger. Rebuilding afterward can
invalidate the hashes.

Replace `X.Y.Z` with the candidate version without a leading `v`. Run this
block in a fresh Bash session. Use `sha256sum` in place of `shasum -a 256`
where appropriate.

```bash
set -eu
make install-smoke

HASH_MANIFEST="$(mktemp)"
trap 'rm -f -- "$HASH_MANIFEST"' EXIT
(cd dist && shasum -a 256 invarlock-*.whl invarlock-*.tar.gz) \
  > "$HASH_MANIFEST"
RELEASE_SHA="$(git rev-parse HEAD)"

preflight_args=(
  --release-sha "$RELEASE_SHA"
  --expected-version X.Y.Z
  --dist-dir dist
  --hash-manifest "$HASH_MANIFEST"
  --json
)
make release-preflight RELEASE_PREFLIGHT_ARGS="$(printf '%q ' "${preflight_args[@]}")"
```

The temporary ledger lists only the two distribution base names and their
SHA-256 digests. Keep it outside the checkout. Preflight checks the exact
commit, version, archive pair, metadata, license, source contents and
hashes. It installs the candidate wheel in isolation, verifies import
origins, exercises the CLI, replays the retained packs and audits the
public evidence. A ledger created from local files helps detect later changes.
Independent provenance review is still required for a published build.

Use the following targets to narrow down a replay failure. These use the
source-tree verifier. The installed candidate is checked by
`make release-preflight`.

| Target | Scope |
| --- | --- |
| `make release-reference-journey` | The designated Qwen3.8 reference |
| `make release-public-evidence-compatibility` | All seven public signed packs |
| `make release-evaluator-qualification-compatibility` | Four evaluator transactions, one pass and three verified policy rejections |
| `make release-retained-evidence-compatibility` | Both closed sets, eleven transactions in total |

Each set must cover exactly its retained directories. Update the reference
definitions explicitly when changing that inventory. Each replay checks
external policy, artifact, runtime, schedule, request and signer inputs.
It generates a fresh verifier key and receipt, checks the signed result
and requests HTML and Markdown twice. The pack contains a native
`invarlock/comparison-report-v3`. The CLI returns a separate
`invarlock/evidence-report-v2` result with `kind: runtime`. The two HTML
files must be byte-identical. The summary records
manifest, receipt and HTML digests. A successful replay of a rejection
preserves the rejection.

The installed-wheel checks cover additional paths.

| Check | What it exercises |
| --- | --- |
| Minimal core | `pip check`, CLI, all five provider entries, llama.cpp and TensorRT-LLM conformance, quickstart and retained deployment receipt. NumPy and Pillow must be absent. |
| Captured examples | Classification, extraction and judge starters, trust profile v2, receipt v3, unsigned rejection, adverse decisions and existing destinations. Checks the extracted client handoff and confirms original evidence stays unchanged. |
| Offline judge | Signed import, independently prepared recipient inputs, all three report formats and the expected `insufficient_evidence` decision. Rejects the wrong signer, plan, subject and unsigned evidence. |
| Three scorers | Exact match, normalized NLL and judge selection through captured requests and SDK helpers. The copied fixture includes `collection.json`. |
| Optional environment | Hash-pinned dependencies, seven observation-only diagnostics and vision-text conformance. |

Offline checks need no live model or judge calls. The NLL fixtures above
are synthetic. The [Harness likelihood reference](https://github.com/invarlock/invarlock/blob/main/examples/captured-results/references/harness-likelihood/README.md)
retains CPU measurements for one pinned same-model profile. Its example
tests check source and file identities, regenerated anchors, receipt and
reported model. Preserve historical receipts, original fixture bytes and
the recorded K2 qualification status.

`make evaluator-parity-test` runs **120 installed recipient checks**.
The 19 profiles, three scorers and two import routes give 114 combinations.
Six more checks supply Langfuse fixtures through both routes for each
scorer and compare the captured files and origin manifest byte for byte.
Routine pull requests run four groups of 30 cases on each of Python 3.12
and 3.13. A skip, omission or duplicate fails the check. These groups omit
campaign replay.

The full release also checks the retained judge example and replays
**184 signed campaign packs** through the installed recipient.

| Campaign | Exact match and NLL | Judge | Total |
| --- | ---: | ---: | ---: |
| Sentinel | 76 | 52 | 128 |
| Priority workflows | 32 | 24 | 56 |
| Total | 108 | 76 | 184 |

The gate preserves the original outcomes. For SDK-specific checks, use
`make inspect-judge-sdk-test` and `make langfuse-sdk-test`. These checks
do not establish new inference results.

For released wheels, [match examples to the installed version](../user-guide/getting-started.md#matching-wheels-and-examples).
Use the tag corresponding to `importlib.metadata.version("invarlock")`.
For a local wheel, use its exact source checkout. Avoid a moving branch
fallback. After local checks, run non-publishing branch validation on
the hosted Linux runner before creating the tag.

## TestPyPI and PyPI publication<span id="test-index-and-production-publication"></span>

Protect `v*` tags against updates and deletion. Require the GitHub Actions
`release-branch` check on `main` alongside code-owner review and other
required checks. Only versioned `release/vX.Y.Z` branches from the same
repository may enter `main`. Preparation branches target `staging/next`.
Check staging ancestry and candidate validation separately. See the
[workflow guide](https://github.com/invarlock/invarlock/blob/main/.github/WORKFLOWS.md#security-and-release).

Check each index's trusted publisher registration and corresponding
protected GitHub environment. A registration, a deployment approval and a
successful upload are separate events.

1. **Select the candidate.** Dispatch from the tag using the earlier
   successful tag-push run ID. The workflow checks the repository, workflow,
   tag, commit and candidate ledger.
2. **Rehearse when required.** For changes to descriptions, packaging,
   installation or publication, use `testpypi` first. This rehearsal is
   optional for other releases. Inspect the rendered version page before
   production. Complete release notes, security review and provenance
   checks. Dispatch production with `pypi` and the same tag-push run ID.
   Production verifies the candidate independently of TestPyPI state.
3. **Publish the approved archives.** Preparation checks any already hosted
   files against the ledger. Missing files may be uploaded. Matching files
   may be skipped. Unexpected names or conflicting metadata or downloaded
   bytes stop publication. The environment-gated job rechecks the tag and
   uses trusted publishing without checking out candidate code or rebuilding.
4. **Verify the hosted release.** Require both hosted distributions to match
   the ledger. Install the hosted wheel in clean environments and rerun the
   minimal and optional checks. An interrupted upload must finish this same
   path with the same candidate.
5. **Check the published pages.** Inspect headings, tables, code, links
   and images on the target index's version page. Record that review
   separately from CI. Reconcile the source tag, filenames, provenance
   subjects and release assets before announcing completion.

Before tagging, compare the wheel and source descriptions and render their
exact Markdown with the pinned PyPI renderer. The check requires one image
for each of `invarlock-logo.svg`, `quickstart-report.png`, `workflow-review.gif`
and `evaluation-verification-flow.svg`. Only the workflow demo is embedded
as a GIF. The check also requires links to both MP4 videos and the Mistral
evidence. These images and links must use the candidate tag. Check the
live destinations after publication.

The release workflow invokes the documentation publisher only after
production publication and the installed-wheel check succeed. It builds
from the tagged commit, removes the leading `v` for the versioned directory,
updates `latest` and points `stable` to the versioned directory in one
`gh-pages` commit.
The publisher serializes writes. A later publication to the same path
can replace its contents. Check the deployed pages and redirects.
TestPyPI publication cannot update Pages.

## Installation and provenance checks

Select an exact release version. Obtain the distribution hashes from a
trusted record and compare them with the index and downloaded archives.
Verify the provenance separately. After installation, confirm the version
and provider interfaces.

```bash
invarlock --version
python -m invarlock.runtime_providers.llama_cpp_conformance
python -m invarlock.runtime_providers.tensorrt_llm_conformance
```

Each conformance command should report `ok: true`, the expected provider
and `abi_version` matching the installed core. With the vision-text extra,
also run `python -m invarlock.runtime_providers.hf_vision_text_conformance`.
These commands check the lightweight interfaces without loading a model.

Before qualifying additional models on an image, run and strictly verify
one representative signed canary. Retain its evidence, signed receipt,
verifier-owned profile and referenced private key in protected storage.
Keep the key separate from the evidence. Reuse requires a matching image,
providers, task, acceptance binding and CPU or CUDA device class. See
[canary compatibility](runtime-providers.md). Each target model can still
fail to load, fit or execute.

To install from a verified local wheelhouse, prepare a requirements lock
with exact versions and independently approved hashes for the package and
all dependencies.

```bash
python -m pip download --only-binary=:all: --dest wheelhouse \
  'invarlock==X.Y.Z'

# Populate requirements.lock with the independently verified hashes, then:
python -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements.lock
```

`X.Y.Z` and the lockfile are placeholders. Never generate the lockfile from
unverified local downloads and then treat the same downloads as independently
verified.

## Published artifact checklist

| Artifact | Verify |
| --- | --- |
| Wheel | Filename/version, index SHA-256, archive integrity, metadata, entry points |
| Source distribution | Filename/version, index SHA-256, archive integrity, expected source surface |
| Provenance bundle | Subject digest matches each distribution and trusted workflow identity |
| SBOM | Generated for the installed release surface and associated with the same build |
| Package set | Exactly one coordinated `invarlock` wheel/source pair |

PyPI's index responses can supply hosted distribution digests, but the trust
decision still belongs to the installer's package and provenance policy.

### Offline review bundle

The repository can package already collected distributions, per-artifact
Sigstore sidecars, the GitHub provenance bundle, and the CycloneDX SBOM for an
offline release verifier. Replace the placeholders with approved release
and signing identities.

```bash
scripts/release/make_offline_bundle.sh \
  --version X.Y.Z \
  --tag vX.Y.Z \
  --repo OWNER/REPO \
  --certificate-identity "https://github.com/OWNER/REPO/.github/workflows/SIGNING_WORKFLOW.yml@refs/tags/vX.Y.Z" \
  --dist-dir release-material/dist \
  --sbom release-material/sbom.json \
  --provenance-dir release-material/provenance \
  --output-dir release-material/offline
```

The assembler uses existing material. It cannot fetch or create missing
provenance. Supply the actual signing workflow's approved certificate
identity. A repository OIDC subject alone is insufficient.

- Include a matching `.sigstore` or `.sigstore.json` sidecar next to each
  distribution. The assembler rejects unlisted files and symbolic links.
- If `SHA256SUMS` is present, every distribution path and digest must
  match it. The bundle retains the ledger as supporting material.
- Check `release_manifest.json`, each file digest, certificate identity
  and issuer using the bundle's `README.txt`. Verify the provenance
  subjects independently.

The GitHub workflow uploads a build-provenance bundle. Collect the
per-artifact sidecars separately and run the assembler to create the
offline archive.

## Stop, recover, and supersede

If any pre-publication gate fails, stop publication, preserve the failing
artifacts and logs privately, fix the source or workflow, and cut a fresh
candidate. Never replace an artifact while retaining its filename, tag, or
version.

For a defect discovered after publication, **fix forward under a new version**.

1. Stop promoting the affected version. Assess whether to yank it from the
   index and document the user-visible reason.
2. Preserve its tag, provenance, hashes and incident record.
3. Run all applicable local, provenance, rehearsal and production checks on
   the replacement.
4. Reconcile documentation and public-evidence links with the replacement.

Yanking a version does not remove existing installations or revoke
downloaded bytes. If compromise is suspected, also follow the applicable
key, runtime or dependency response procedures.

## What each signature covers<span id="keep-the-signature-domains-separate"></span>

| Record | Scope |
| --- | --- |
| Package provenance | Distribution digests and the release build |
| Evidence signature | The signed manifest or judge evidence statement for one comparison |
| Verifier signature | A receipt binding the technical result to independent inputs |
| Acceptance envelope signature | Transport of a native receipt and subject binding under the envelope signer's identity |

Verify the records relevant to your decision separately. Package provenance
cannot authorize an evaluation result. A signed receipt cannot identify
how a wheel was built.

## Version compatibility

Check package and extra requirements, exact runtime-provider ABI equality
and conformance results. Native execution also depends on the artifact,
image, backend, device and compute capability.

Evidence format versions are independent of package versions. A breaking
change to an artifact's interpretation requires a new format identifier
and explicit reader support. Check [supported formats](compatibility.md)
against the candidate wheel, including rejection of retired reports.

## What a release build establishes<span id="reproducibility-boundaries"></span>

The tag ledger and verified provenance bind the distributions to a selected
commit and build workflow. This does not establish bit-for-bit
reproducibility across arbitrary builders. Operators needing that stronger
property must independently rebuild the same source, control the full build
environment, and compare each wheel and source-distribution digest.

Likewise, installing a verified wheel does not validate a runtime image. OCI
image digests, provider/backend identities, model artifacts, schedules, and
evidence signatures remain separate dependency chains checked by evaluation and
verification.

## Related documentation

- [Runtime providers](runtime-providers.md) defines provider ABI compatibility
  and built-in provider conformance.
- [Public contracts](contracts.md) separates evidence-format versioning from
  package releases.
- [Architecture](architecture.md) distinguishes distribution provenance from
  evidence creation and independent acceptance.
- [Environment variables](environment.md) lists the runtime-image and native
  resource inputs checked after installation.

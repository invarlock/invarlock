# Dependency audit exceptions

> **Security guidance**
>
> **In plain language:** A temporary exception gives a team time to address
> one advisory. The risk remains until the team resolves it.
>
> **Objective:** Limit each `pip-audit` exception to a named advisory, owner,
> public issue, rationale and expiry.
>
> **Assets or boundary:** Python dependencies for the core, optional features
> and maintained runtimes audited by `make security`.
>
> **Use this page when:** Assessing an advisory or approving, reviewing or
> retiring an exception.

An approved exception covers specified package versions and source locks
for a limited time. It leaves every other finding and check in force.
Keep it distinct from a verified fix in a rebuilt dependency.

## Respond to an advisory<span id="default-response"></span>

Start by identifying which check reported the advisory.

| Check | Inventory |
| --- | --- |
| `make supply-chain-security` | The isolated security tool environment. Produces a software bill of materials and runs `pip-audit`. |
| `make cve-audit` | `uv.lock` and the maintained `.txt` locks under `requirements/workflows/` and `requirements/evidence-packs/`. Queries OSV. |
| Installed HF audit | The installed distribution inventory and the hardened component bound to the approved locks and wheel. |
| Documentation and evaluator npm checks | Separate JavaScript lock files and audit thresholds. |

`make security` runs the first two checks. The installed HF and JavaScript
checks have separate workflows.

1. Confirm the distribution, version and affected lock or installation.
2. Read the upstream advisory and fixed-version information. Identify the
   affected core, runtime, evaluator, judge, diagnostics, build or
   documentation path.
3. Prefer an upgrade, removal or dependency constraint. Run the affected
   package, runtime and repository checks.
4. Remove obsolete exceptions in the same change.

Failure to reproduce a problem locally cannot establish that the affected
code is unreachable.

## Installer certificate bundles

Keep installer trust stores in the security review alongside application
dependencies. Updating the application's `certifi` does not update the separate
certificate bundles embedded in pip and uv.

The repository pins pip `26.2.2` in the bootstrap and security workflow
locks. The workflows pin uv `0.13.4`, and `pyproject.toml` requires at least
that version. The maintained Python locks use `certifi` `2026.10.19` where
applicable. For the reason behind these pins, see the
[Python incident notice](https://discuss.python.org/t/information-for-python-users-regarding-emudhra-emsign-ca-certificate-security-incident/109576/1)
and the [uv advisory](https://github.com/astral-sh/uv/security/advisories/GHSA-hq85-5cpj-mr62).

From the repository root, use the hash-checked pip bootstrap before
installing uv in your development environment.

```bash
python -m pip install --require-hashes -r requirements/workflows/pip-bootstrap.txt
python -m pip install uv==0.13.4
python -m pip --version
uv --version
make lock-sync
make security
```

An OS trust-store update alone does not remove pip's vendored trust anchors.
Retain artifact hashes while bootstrapping from an older installer. Validate the
actual installed versions, pip's vendored bundle, hash rejection and the affected
installation workflows. An application dependency audit alone does not
exercise these boundaries.

Existing environments and built images need their own update. Rebuild affected
containers without layer caching and refresh their OS certificates as directed
by the upstream notice. A pin change does not establish that an existing image
or deployed environment has been rebuilt. Keep historical evidence and its
recorded dependency identities unchanged.

## Regenerate dependency locks<span id="regenerating-patched-dependency-locks"></span>

Review `requirements/security-constraints.in` for the complete set of
minimum versions. It includes `filelock>=4.5.1`, `setuptools>=84.1.0` and
constraints on transitive packages. Check the corresponding dependency
groups and build requirements in `pyproject.toml`.

Run `scripts/security/refresh_pinned_requirements.sh --write` to regenerate
workflow and runtime locks. The script also prepares the maintained
Accelerate, Pillow and Evals wheels. Review the resolved versions and hashes.
If you changed project dependencies, update `uv.lock` separately.
Run `make lock-sync security verify` after review. The `lock-sync` target
checks whether `uv.lock` is current and leaves it unchanged.

The floors address the upstream
[`filelock` locking fixes](https://py-filelock.readthedocs.io/en/latest/changelog.html) and
[setuptools namespace-path advisory](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w).
Exercise hash-checked installation alongside the audit. Project-wide uv
constraints also apply during installation and can reject hashed locks
without exact pins.

`filelock` 4 changes the on-disk `SoftReadWriteLock` protocol. Any external
participants using that lock type on a shared path must be stopped, upgraded
together and restarted, as described in the
[upstream migration notes](https://py-filelock.readthedocs.io/en/latest/changelog.html).
The maintained HF cache path uses `FileLock` and its `SoftFileLock` fallback.

## Documentation dependencies

The documentation workflow runs `npm ci` against the root lock and
`npm audit --audit-level=low`. The release workflow uses
`npm audit --audit-level=high` for that lock. Passing the latter alone
does not establish the documentation check.

The root `package.json` requires Node.js `22.18.0` or newer. It pins
selected transitive YAML, TOML, Markdown, pattern-matching and KaTeX
dependencies. The `run-con` override preserves compatibility with the
documented Node.js minimum. Recheck Markdown lint, spelling, rendering
and the audit when changing these constraints.

## Restricted evaluator images

The Promptfoo capture check uses
`examples/evaluator-qualification/locks/promptfoo/package-lock.json`.
It audits production dependencies at the high threshold with optional
dependencies omitted, then installs without optional dependencies or
lifecycle scripts. The overrides keep separate compatible `undici` major
versions alongside the pinned Promptfoo archive. The SDK check also pins
`glob` and `minimatch` beyond the versions requested upstream. It exercises
the file matching calls used by the SDK and its cleanup dependency through
both ES modules and CommonJS. These overrides apply only to the disposable
capture environment. Run the SDK capture and recipient checks after lock
changes.

The maintained LM Evaluation Harness and OpenAI Evals example images support
specific evaluator paths. Their build helpers authenticate the complete
upstream wheel by SHA-256, validate its `RECORD`, apply exact expected changes,
and regenerate `RECORD` under an explicit local package version. A changed
upstream input fails the derivation.

| Image | Derived wheel version | Dependencies or features omitted |
| --- | --- | --- |
| LM Evaluation Harness | `0.4.12+invarlock.exactmatch.1` | Response caching, ROUGE and NLTK |
| OpenAI Evals | `3.0.1.post1+invarlock.match.3` | LangChain, NLTK and the Snowflake connector |

Both retain the selected exact-match scorer. See the evaluator READMEs
for the supported paths. Do not assume unrelated tasks or metrics work
without their upstream dependencies.

The CPU and CUDA 12.9 locks for both images require `pyarrow>=26.0.1`
for [the upstream decoder fix](https://github.com/advisories/GHSA-9v8h-qqgm-4m35).
Rebuild each affected image and use its new digest for subsequent runs.
Keep the original image and dependency identities with retained evidence.

The Evals lock is resolved from the wheel prepared by
`scripts/security/build_restricted_openai_evals_wheel.py bootstrap`.
The local HF completion adapter works without LangChain. The builder
rejects locks that restore LangGraph, LangSmith or `orjson`. Removing
Snowflake recording avoids conflicts with the required `filelock` and
protobuf versions. Bootstrap rebuilds the complete wheel before accepting
an existing generated artifact.

Keep the original package names and versions in the hash-pinned
`requirements/workflows/*-upstream-wheel.txt` inputs. The maintained-lock audit
scans these files as well as runtime locks, so a derived package version does
not hide future advisories against its upstream code. A dependency removal
requires a consistent installed dependency closure, execution of the supported
path, and checks that the omitted packages are absent. Historical signed packs
and their declared identities are not rewritten to describe a newer image.

## Restricted Pillow for image decoding

Core evaluation, offline replay, verification and reports run without Pillow.
The optional vision-text path uses its image decoder. The repository's CI,
optional installation checks, vision-text image and Evals image use
`pillow==13.0.0+invarlock.1` while the
[ImageMath fix](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)
awaits a stable wheel. The public `vision-text` extra still resolves upstream
Pillow. This repository-specific change does not patch an existing installation.

Run `python scripts/security/build_restricted_pillow_wheel.py` before installing
one of these locks with `--require-hashes --find-links runtime/wheels`.
The builder authenticates each upstream wheel, verifies its file inventory and
removes `PIL.ImageMath`, the native `_imagingmath` extension and its type stub.
The decoder bytes remain unchanged. The loader checks the local package
version and the exact upstream native version.

The audit verifies the input lock, platform hashes, local wheel inventory and
derived bytes. It queries the upstream version and retains the raw findings.
Only `GHSA-rr9w-vmjp-9cg9` qualifies for remediation under this profile.
Any ordinary runtime pin to the affected upstream wheel still blocks the audit.
[Issue #469](https://github.com/invarlock/invarlock/issues/469) tracks removing
the temporary profile once fixed stable wheels pass the same checks.

## Hardened Accelerate runtime

The maintained HF closures use `accelerate==1.14.0+invarlock.1`. Bootstrap
verifies the pinned upstream wheel, derives the checkpoint-loading fix, and
checks the expected digest before the installer can use the wheel.

```bash
python scripts/security/build_hardened_accelerate_wheel.py bootstrap
```

The same source-derived wheel supplies repository runtime groups and OCI
builds. Runtime requirement locks allow only its SHA-256. The separate
`accelerate-upstream-wheel.txt` authenticates the build input. Use the
runtime lock for installation.

The lock audit verifies the derived artifact before scanning Accelerate under
its upstream `1.14.0` identity. It retains raw findings and records
`GHSA-4j2p-28q2-5m79` and `PYSEC-2026-3804` as remediated only when the exact
artifact binding succeeds. New advisories still block. A missing wheel,
changed hash, unsupported local version, or invalid scanner output fails
closed. The local version never exempts the remaining upstream code from
vulnerability checks.

The checkpoint APIs open index-selected paths relative to a pinned directory
and deserialize through an open file descriptor. They reject traversal,
symlinks, FIFOs and other special files. Materialize cache links
before using these direct APIs. The caller selects the checkpoint root and
must keep its contents immutable while loaded tensors remain in use. An open
file descriptor protects against pathname replacement but still permits
changes to the same file. Linux and macOS are supported.

Before replacing this derivation with an upstream release, run the same
installed adversarial checks and the maintained Transformers, PEFT and Harness
journeys. Update every runtime lock and image together, retain the upstream
advisory scan, and preserve historical runtime identities and evidence.

## When to approve an exception<span id="exception-decision"></span>

Approve an exception only when all of these conditions hold.

- No compatible fixed dependency set is available.
- The affected path and exposure are understood.
- Compensating controls materially reduce the reachable risk.
- A named maintainer owns remediation.
- A public issue tracks the work without sensitive exploit details.
- The exception expires within 30 days.
- Release owners explicitly accept the residual risk.

Do not grant an exception for known active exploitation on the deployed
surface, a credential or signature compromise, or an unauthenticated code
path that the release intends to expose. Stop the release or remove the affected
surface instead.

## Allowlist entry

The source of truth is `scripts/security/pip_audit_allowlist.json`.
The top level contains an `owner` and an `entries` array. Each entry has
exactly the following fields, validated by `scripts/security/run_pip_audit.py`.

| Field | Required content |
| --- | --- |
| `advisory` | One exact advisory ID. Do not use a wildcard. |
| `packages` | Nonempty list of affected distribution names. |
| `versions` | Nonempty list of exact approved versions. |
| `allowed_sources` | Nonempty list of repository-relative lock paths without `..` components. |
| `reason` | Why the advisory can temporarily remain open. |
| `compensating_control` | The specific control limiting exposure. |
| `owner` | Maintainer responsible for removal or renewal. |
| `tracking_issue` | Public GitHub issue URL ending in `/issues/<number>`. |
| `expires` | ISO date from today through 30 days ahead, inclusive. |

The lock audit checks the package, version and all source paths for a
matching advisory. A version found in an unapproved lock remains blocking.
Keep lists narrow so the approval covers only the intended combinations.

Never place unpublished exploit details, credentials, private hosts, or private
artifact locations in the allowlist or issue.

## Installed packages and approved locks

A plain installed-package audit inherits no requirements-file exception.
The HF check in `.github/workflows/supply-chain-pr.yml` uses additional
inputs to authenticate the selected installation.

| Input | Check |
| --- | --- |
| `--installed-lock` and `--installed-lock-sha256` | Verify the exact HF lock against its independently pinned digest. |
| `--installed-bootstrap-lock` and `--installed-bootstrap-lock-sha256` | Verify the installer lock separately. |
| `--installed-project-wheel` | Bind the candidate's name, version and installed metadata to the supplied wheel. |
| `--installed-wheel` | Match the selected component's name, version, hash and installed payload to the approved artifacts. |

The installed distribution names and versions must match the locks and
candidate. Extra plugins, duplicate metadata and missing or changed
versions fail. For the selected component, the check also rejects missing,
changed, unexpected or symlinked files and unexpected compiled bytecode.
The workflow uses `--no-compile`. Inventory matching alone does not
authenticate every file of every other dependency.

The audit scans the full inventory without advisory-ignore flags. For
the hardened wheel it checks the derivation and installed payload and
uses Accelerate's upstream version for the scan. It retains raw findings
and separates temporary exceptions, verified fixes and blocking
findings. Invalid output, scanner errors and changes to the authenticated
inputs during the check block approval.

Review and update the literal workflow digest whenever its lock changes.
An exception does not claim that the upstream code has been fixed.

## Review and remove exceptions<span id="review-and-removal"></span>

- Review every entry when dependency locks change and at least once before a
  release candidate is accepted.
- Treat an expired entry as a failed security check.
- Repeat the analysis before renewal. Update both the rationale and the issue.
- Remove the entry as soon as the fixed dependency set passes the same tests
  and audit surface.
- Preserve the history in Git and remove obsolete entries from the active list.

Run `make security` after each change. It includes `make cve-audit` for
maintained locks as well as the tool environment audit and software bill of
materials. Use `make cve-audit` alone to investigate a lock finding.

## When to report an incident<span id="incident-boundary"></span>

An allowlist is not a vulnerability-response channel. Report suspected
exploitable defects through the private process in the repository security
[policy](https://github.com/invarlock/invarlock/blob/main/SECURITY.md).
If an excepted advisory becomes actively exploitable, revoke the
exception, assess affected releases and evaluation environments, and rotate exposed
secrets or signing keys when the incident analysis requires it.

## Unpublished release candidates

Before publication, the scanner may have no entry for the local InvarLock
candidate. The installed audit records `unpublished_project` only for the
explicit not-found result for the first-party name and version bound to
the wheel and installed metadata.

| Status | Meaning |
| --- | --- |
| `clean` | Scan completed with no findings or candidate skip. |
| `dependencies_clean` | No dependency findings. The bound candidate has no published scan result. |
| `accepted_exception` | Findings matched an approved temporary exception. |
| `remediated` | Findings matched the authenticated remediation. |
| `blocked` | A blocking finding or validation failure remains. |

Review the raw scanner output alongside this status. A skipped candidate
still needs source, artifact and release checks. Third-party dependencies
remain in scope. Missing dependencies, other skip reasons and mismatched
candidate versions block approval.

## Related documentation

- [Security practices](best-practices.md) defines the broader dependency and
  runtime hardening posture.
- [Release verification](../reference/release-verification.md) describes the
  coordinated distribution gate.
- [Threat model](threat-model.md) separates dependency compromise from evidence
  integrity and acceptance claims.

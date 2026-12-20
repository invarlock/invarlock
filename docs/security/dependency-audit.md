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

A maintainer can approve a time limit during which a specific advisory
does not block the release. Approval leaves the rest of the dependency
checks in force.

## Respond to an advisory<span id="default-response"></span>

When `make security` reports an advisory:

1. confirm the affected distribution and installed version from the isolated
   audit environment;
2. read the upstream advisory and fixed-version information;
3. determine whether the vulnerable code is reachable in the core, HF runtime,
   GGUF, TensorRT-LLM, vision-text, Inspect judge collection, diagnostics,
   build, or documentation surface;
4. prefer upgrading, removing, or constraining the dependency;
5. run the relevant package, runtime, and repository checks; and
6. remove obsolete allowlist entries in the same change.

Do not add an exception merely because exploitation was not reproduced. Lack
of a local proof is not evidence that a vulnerability is unreachable.

## Installer certificate bundles

Keep installer trust stores in the security review alongside application
dependencies. Updating the application's `certifi` does not update the separate
certificate bundles embedded in pip and uv.

The [Python incident notice](https://discuss.python.org/t/information-for-python-users-regarding-emudhra-emsign-ca-certificate-security-incident/109576/1)
requires pip 26.2.2 or newer and recommends `certifi` 2026.10.19 or newer.
The [uv advisory](https://github.com/astral-sh/uv/security/advisories/GHSA-hq85-5cpj-mr62)
identifies 0.13.4 as the first patched uv release. The maintained installer pins
use those pip and uv versions, including CI, release tooling and the authenticated
K2 bootstrap wheel. The project also rejects uv versions older than 0.13.4 before
dependency operations. This remediation is separate from the earlier dependency
audit findings; affected tooling alone is not evidence of repository compromise.

For a new or existing development environment, upgrade pip through the maintained
hash-checked bootstrap before using it to install uv:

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
installation workflows; an application dependency audit alone does not exercise
these boundaries.

Existing environments and built images need their own update. Rebuild affected
containers without layer caching and refresh their OS certificates as directed
by the upstream notice. A pin change does not establish that an existing image
or deployed environment has been rebuilt. Keep historical evidence and its
recorded dependency identities unchanged.

## Regenerate dependency locks<span id="regenerating-patched-dependency-locks"></span>

`requirements/security-constraints.in` keeps `filelock` at 4.5.1 or newer and
setuptools at 84.1.0 or newer when workflow and runtime locks are regenerated.
The project groups and build requirements carry the same security floors.
Refresh through `scripts/security/refresh_pinned_requirements.sh --write` and
run `make lock-sync security verify` after reviewing the resolved changes.

The floors address the upstream
[`filelock` locking fixes](https://py-filelock.readthedocs.io/en/latest/changelog.html) and
[setuptools namespace-path advisory](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w).
Keep hash-checked installation checks alongside the audit: project-wide uv
constraints also apply during installation and can reject hashed locks if
their requirements are not exact pins.

`filelock` 4 changes the on-disk `SoftReadWriteLock` protocol. Any external
participants using that lock type on a shared path must be stopped, upgraded
together and restarted, as described in the
[upstream migration notes](https://py-filelock.readthedocs.io/en/latest/changelog.html).
The maintained HF cache path uses `FileLock` and its `SoftFileLock` fallback.

## Documentation dependencies

Documentation CI runs `npm audit --audit-level=low` after installing the root
lock. The Markdown CLI uses the existing rule configuration while avoiding the
unpatched `braces` dependency. Root overrides select patched YAML, TOML,
Markdown, and nested KaTeX releases. The `run-con` override preserves support
for the documented Node.js minimum; newer parser dependencies require a newer
Node.js release. Recheck both lint behavior and the audit when changing these
constraints.

## Restricted evaluator images

The separate Promptfoo capture gate audits and installs its reviewed npm lock.
Its overrides retain patched `body-parser`, `fast-uri`, `ip-address`, `undici`
and `zod` versions while preserving the pinned Promptfoo archive. Both `undici`
major versions remain on their compatible patched release lines. Optional
integrations remain excluded, and the actual SDK capture and recipient checks
must pass after lock updates.

The maintained LM Evaluation Harness and OpenAI Evals example images support
specific evaluator paths. Their build helpers authenticate the complete
upstream wheel by SHA-256, validate its `RECORD`, apply exact expected changes,
and regenerate `RECORD` under an explicit local package version. A changed
upstream input fails the derivation.

The LM image omits response caching, ROUGE and NLTK. The OpenAI Evals image
omits LangChain, NLTK and the Snowflake connector. Both images preserve the
selected exact-match scorer code. These images
do not provide the removed task and metric dependencies. Their respective
example READMEs describe the supported execution paths.

The Evals lock is resolved from the authenticated `invarlock.match.3` wheel,
prepared by `build_restricted_openai_evals_wheel.py bootstrap`. The local HF
completion adapter runs without LangChain. Removing its requirement before
resolution avoids pulling in LangGraph, LangSmith and `orjson`. The builder
rejects a resolved lock that brings those dependencies back. The original
upstream Evals wheel remains in the audit inventory.

Omitting the Snowflake connector keeps the
local Match dependencies compatible with patched `filelock`. The older Snowflake
connector requires `filelock` below 4, while current connectors conflict with the
protobuf range required by Evals' Gemini dependency. The maintained local Match
profile does not support Snowflake recording. Bootstrap rebuilds the complete
wheel before accepting an existing generated artifact.

Keep the original package names and versions in the hash-pinned
`requirements/workflows/*-upstream-wheel.txt` inputs. The maintained-lock audit
scans these files as well as runtime locks, so a derived package version does
not hide future advisories against its upstream code. A dependency removal
requires a consistent installed dependency closure, execution of the supported
path, and checks that the omitted packages are absent. Historical signed packs
and their declared identities are not rewritten to describe a newer image.

## Hardened Accelerate runtime

The maintained HF closures use `accelerate==1.14.0+invarlock.1`. Bootstrap
verifies the pinned upstream wheel, derives the checkpoint-loading fix, and
checks the fixed derived digest before an installer can use the wheel:

```bash
python scripts/security/build_hardened_accelerate_wheel.py bootstrap
```

The same source-derived wheel supplies repository runtime groups and OCI
builds. Runtime requirement locks allow only its SHA-256. The separate
`accelerate-upstream-wheel.txt` is an authenticated build input, not an
installable runtime closure.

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
must keep its contents immutable while loaded tensors remain in use; pinning a
file prevents pathname replacement, not writes to that same file. Linux and
macOS are the supported descriptor implementations.

Before replacing this derivation with an upstream release, run the same
installed adversarial checks and the maintained Transformers, PEFT and Harness
journeys. Update every runtime lock and image together, retain the upstream
advisory scan, and preserve historical runtime identities and evidence.

## When to approve an exception<span id="exception-decision"></span>

An exception is appropriate only when all of these are true:

- no non-breaking fixed dependency set is currently available;
- the affected path and exposure are understood;
- compensating controls materially reduce the reachable risk;
- a named maintainer owns remediation;
- a public issue tracks the work and contains no sensitive exploit detail;
- the exception expires within 30 days; and
- release owners explicitly accept the residual risk.

Do not except an advisory with known active exploitation against the deployed
surface, a credential or signature compromise, or an unauthenticated code path
that the release intends to expose. Stop the release or remove the affected
surface instead.

## Allowlist entry

The source of truth is `scripts/security/pip_audit_allowlist.json`. The checker
validates exact keys and rejects missing ownership, issue links, malformed
dates, and expirations more than 30 days ahead. Follow the shape already
enforced by `scripts/security/run_pip_audit.py`; do not add undocumented fields
or wildcard advisory IDs.

Each entry must answer:

| Field | Review question |
| --- | --- |
| Advisory/package identity | Which exact finding is being excepted? |
| Affected version | Which exact locked version is covered? |
| Allowed sources | Which exact repository lock files may use the exception? |
| Rationale | Why is the vulnerable path not currently release-blocking? |
| Compensating control | What concrete boundary reduces exposure? |
| Owner | Who is accountable for removal or renewal? |
| Issue URL | Where is remediation tracked publicly? |
| Expiration | What date forces re-review, no more than 30 days away? |

Never place unpublished exploit details, credentials, private hosts, or private
artifact locations in the allowlist or issue.

## Installed packages and approved locks

An ordinary installed-package audit does not inherit a requirements-file
exception. The HF audit binds the hardened package to its authenticated lock
using `--installed-lock`, its literal `--installed-lock-sha256`, and an
`--installed-wheel`. The wheel must match the package name, version and SHA-256
recorded in that exact lock. Its authenticated payload must match the installed
files. Missing, changed, unexpected or symbolic-link payloads, duplicate package
metadata and unexpected compiled bytecode reject the binding.

The installed distribution names and versions must also match the complete HF
lock, the separately pinned bootstrap lock and the built project wheel. Extra
plugins, duplicate distributions, and missing or different versions reject the
binding. This checks inventory; it does not authenticate every dependency file.

The HF installation uses `--no-compile` so unverified bytecode cannot substitute
for the authenticated Python source. The full installed `pip-audit` scan still
runs without advisory-ignore flags. The report preserves its raw findings and
separately identifies accepted, remediated and blocking findings. Only the matching package,
version and advisory can receive an approved exception or authenticated
remediation decision; other installed surfaces, changed locks and unmatched
findings remain blocking. Scanner errors
and invalid output cannot become successful audits.

Changing the HF lock requires reviewing and updating its literal audit digest.
For the hardened wheel, the audit verifies its derivation and installed payload,
then scans the full inventory with Accelerate mapped to its upstream version.
Its report separates remediated findings from blocking findings. An exception
for another package would apply only to its approved bytes and would not claim
that its upstream vulnerability had been fixed.

## Review and remove exceptions<span id="review-and-removal"></span>

- Review every entry when dependency locks change and at least once before a
  release candidate is accepted.
- Treat an expired entry as a failed security gate, not an administrative
  warning.
- Renew only after repeating the decision analysis; update the rationale and
  issue rather than changing the date alone.
- Remove the entry as soon as the fixed dependency set passes the same tests
  and audit surface.
- Preserve Git history as the audit record; do not keep obsolete entries in the
  live allowlist as an archive.

Run `make security` after each change. It includes `make cve-audit` for
maintained locks as well as the tool environment audit and software bill of
materials. Use `make cve-audit` alone to investigate a lock finding.

## When to report an incident<span id="incident-boundary"></span>

An allowlist is not a vulnerability-response channel. Report suspected
exploitable defects through the private process in the repository security
policy. If an excepted advisory becomes actively exploitable, revoke the
exception, assess affected releases and evaluation environments, and rotate exposed
secrets or signing keys when the incident analysis requires it.

## Unpublished release candidates

The installed audit binds the local InvarLock candidate's name, version and
metadata to the supplied wheel. Before publication, PyPI may have no record for
that exact version. Only the scanner's explicit not-found result for this bound
first-party identity is recorded as `unpublished_project`; it is not a clean
vulnerability result. With no dependency findings, the status is
`dependencies_clean` rather than `clean`. Source, artifact and release checks cover the candidate.
All third-party dependencies remain in the audit inventory. Missing dependencies,
other skip reasons, mismatched candidate versions and reported vulnerabilities
still block release. Raw scanner output remains attached to the audit report.

## Related documentation

- [Security practices](best-practices.md) defines the broader dependency and
  runtime hardening posture.
- [Release verification](../reference/release-verification.md) describes the
  coordinated distribution gate.
- [Threat model](threat-model.md) separates dependency compromise from evidence
  integrity and acceptance claims.

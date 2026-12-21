# Runtime security API

> **Reference**
>
> **Surface:** `invarlock.runtime_security` and `invarlock.security`.
>
> **Stability:** Documented names are public. Behavior depends on the host
> kernel, container and socket support.
>
> **Use this page when:** Embedding the engine, recording the runtime or
> restricting network and temporary file access in a process.

The public runtime security modules record execution context and help
harden an embedding process. These controls cannot establish a trusted
execution environment on their own.

## Runtime observation facade

Use `invarlock.runtime_security` to inspect environment settings and
container markers. The Boolean switches recognize `1`, `true`, `yes` and
`on` after trimming whitespace and ignoring case.

| Export | Return or value | Meaning |
| --- | --- | --- |
| `ALLOW_NETWORK_ENV` | `INVARLOCK_ALLOW_NETWORK` | Process-local network switch name |
| `ALLOW_REMOTE_CODE_ENV` | `INVARLOCK_ALLOW_REMOTE_CODE` | Remote-code switch name |
| `ALLOW_THIRD_PARTY_PLUGINS_ENV` | `INVARLOCK_ALLOW_THIRD_PARTY_PLUGINS` | Arbitrary provider-discovery switch name |
| `CONTAINER_EXECUTION_ENV` | `INVARLOCK_CONTAINER_EXECUTION` | Explicit container-intent switch name |
| `RUNTIME_IMAGE_ENV` | `INVARLOCK_RUNTIME_IMAGE` | Current side worker's OCI image reference input |
| `RUNTIME_IMAGE_DIGEST_ENV` | `INVARLOCK_RUNTIME_IMAGE_DIGEST` | Current side worker's pinned image digest input |
| `RUNTIME_MANIFEST_FILENAME` | `runtime.manifest.json` | Fixed sidecar name |
| `RUNTIME_MANIFEST_VERSION` | `1` | Runtime manifest implementation version |
| `network_allowed()` | `bool` | Whether the network switch is truthy |
| `remote_code_allowed()` | `bool` | Whether remote code is explicitly enabled |
| `third_party_plugins_allowed()` | `bool` | Whether arbitrary provider discovery is enabled |
| `running_inside_container()` | `bool` | Whether explicit container intent is set |
| `current_execution_mode()` | `host` or `container` | Intent-derived execution label |
| `strict_container_boundary_present()` | `bool` | Explicit intent plus kernel-visible container evidence |
| `resolve_runtime_image_digest(environment=None)` | digest or `None` | Validate an explicit or embedded digest in the supplied mapping or current environment |
| `resolve_runtime_image()` | image reference | Reference normalized with its declared digest |

`RuntimeManifestExecution` is the immutable execution-fact record written into
a runtime manifest. `RuntimeProviderManifestFiles` names the artifact identity,
scoring observation, and provider receipt files that the manifest binds.

### Image resolution

```python
from invarlock.runtime_security import (
    resolve_runtime_image,
    resolve_runtime_image_digest,
    strict_container_boundary_present,
)

if not strict_container_boundary_present():
    raise RuntimeError("strict execution requires an observed container")

image = resolve_runtime_image()
digest = resolve_runtime_image_digest()
if digest is None:
    raise RuntimeError("strict execution requires a runtime digest")
```

With neither image variable set, `resolve_runtime_image()` returns
`ghcr.io/invarlock/invarlock-runtime:latest`. This mutable development
default alone cannot identify a strict run. If you supply a separate
digest, the helper can append it to the image reference. For strict
evaluation, supply an approved image and validate its digest independently.

`running_inside_container()` reads explicit intent only.
`strict_container_boundary_present()` additionally checks `/.dockerenv`,
`/run/.containerenv`, or bounded cgroup markers. Neither function proves which
image ran, supplies host attestation, or validates the container engine.

The host launcher resolves common and per-side image inputs before it
starts the workers. Each worker receives its own `INVARLOCK_RUNTIME_IMAGE`
and `INVARLOCK_RUNTIME_IMAGE_DIGEST`. The launcher keeps the evidence key
outside the worker. The verifier uses a separate key during verification.

## Process-security facade

`invarlock.security` exposes a socket guard and secure temporary-directory
helpers.

| Export | Behavior |
| --- | --- |
| `NetworkGuard` | Installs or restores a process-global outbound socket guard |
| `enforce_network_policy(allow)` | Applies the process-global policy under a lock |
| `enforce_default_security()` | Installs the guard unless `INVARLOCK_ALLOW_NETWORK` is enabled |
| `network_policy_allows()` | Reports the current process/context policy |
| `temporarily_allow_network()` | Context-local, nested temporary bypass |
| `secure_tempdir(prefix, base_dir)` | Creates mode `0700` storage and attempts cleanup on exit |
| `is_secure_path(path)` | Checks only whether the mode of the resolved target is `0700` |

```python
from invarlock.security import enforce_default_security, secure_tempdir

enforce_default_security()
with secure_tempdir(prefix="invarlock-review-") as workspace:
    # Write transient, non-public review material beneath workspace.
    ...
```

The guard wraps `socket.socket` and `socket.create_connection` in the
current Python process. It cannot constrain subprocesses, native code
that bypasses Python sockets, other processes in the container or the host. Apply
container or infrastructure egress controls as the authoritative boundary.

`temporarily_allow_network()` is intended for tightly scoped embedding code.
Do not use it around provider execution or evidence creation. Context-local
permission does not authorize network use in strict execution. The worker
checks its environment switches independently and requires network access
turned off.

## Failure and concurrency behavior

- Malformed digests and conflicting image inputs raise `RuntimeError`.
- Socket operations blocked by the guard raise `RuntimeError`.
- Nested temporary network scopes restore the previous context on exit.
- Repeated installation or restoration of the same guard is idempotent.
- `secure_tempdir` attempts cleanup even if the block raises. Check for
  leftover files when retention matters.
- A mode check alone cannot establish directory ownership, storage
  encryption or host isolation.

## Container user and resource boundary

Repository runtime images inherit the base image's default user, which may be
root. The host launcher defaults to non-root user and group `65532:65532`,
four CPUs and 65,536 MiB per worker. The caller can set validated overrides
through the CLI or environment. The launcher mounts inputs read-only,
provides a writable output and a temporary filesystem, and sets a process
limit of 1,024 per worker.

CPU mode adds no GPU request. A CUDA selection without an index requests all GPUs. Use an indexed
device to select one. The submitted request cannot relax these controls.

For a manual invocation, adapt this example to the approved image, command,
device and mount layout. Replace `IMAGE_BY_DIGEST` and the trailing ellipsis
before running it.

```bash
docker run --rm --init --pull=never --network none --read-only \
  --cap-drop=ALL --security-opt no-new-privileges --pids-limit 1024 \
  --user 65532:65532 \
  --cpus 4 --memory 65536m \
  --mount type=bind,src="$PWD/inputs",dst=/inputs,readonly \
  --mount type=bind,src="$PWD/output",dst=/output \
  IMAGE_BY_DIGEST ...
```

Validate the selected image and mounted paths under that identity before the
real transaction. The automatic launcher also derives a finite process
deadline from the validated per-record timeout and schedule length, caps it at
24 hours, and attempts to stop or kill the worker by its engine-issued container ID
on expiry.

TensorRT-LLM images inherit NVIDIA's entrypoint and need the target GPU.
Grant only the device access required for that workload.

## Related documentation

- [Environment variables](environment.md) defines the operator inputs these
  helpers observe.
- [Security practices](../security/best-practices.md) places process controls
  inside the larger deployment boundary.
- [Threat model](../security/threat-model.md) states the attacks these helpers
  do and do not address.

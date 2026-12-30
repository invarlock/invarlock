# Optional canonical JSON encoder

This host extension can reduce CPU time spent serializing evidence. The
standard InvarLock wheel works on its own. The extension is a separate,
opt-in build for CPython 3.12 or 3.13 with the GIL on macOS or Linux.
Use an approved C compiler, matching Python headers and the project build
dependencies. Build a separate wheel for each interpreter and platform.

From the root of a trusted checkout, with the matching InvarLock version
already installed, choose a fresh output directory.

```sh
python -m build --no-isolation --outdir ./host-wheels runtime/native-canonical
python -m pip install --no-index --no-deps ./host-wheels/*.whl
INVARLOCK_NATIVE_CANONICAL=1 invarlock verify evidence --trust-profile trust.json --json
```

Here `evidence` is a signed evidence pack and `trust.json` comes from the
recipient. Keep the encoder wheel outside the evidence package. A native
module runs with the caller's privileges. Approve the source, build and
wheel independently, and record the wheel digest with the host environment.
An interface version and startup probe can catch installation mistakes.
They cannot authenticate a binary or establish correct behavior on every
input. Never load a module from a review or an untrusted search path.

Set the variable before importing InvarLock in a Python process. Unset it,
or set it to `0` in a new process, to use the standard implementation. The
encoder handles exact built-in JSON values. It hands unsupported objects,
oversized buffers and dense escape sequences back to Python. Both paths
apply the existing canonical rules, including key order, finite numbers,
UTF-8 and the caller's choice of trailing newline. Readers still validate
the input and check signatures independently. No evidence format changes.

Before using a build, run the focused tests in an environment with the
extension installed. Require the installed-extension test to run. Compare
the same retained review with the option on and off using the same trusted
expectations, and check a damaged copy is rejected in both cases.

```sh
set -e
python -c 'import _invarlock_canonical as c; assert c.API_VERSION == 1'
python -m pytest tests/evidence_packs/test_canonical_encoder.py -q
INVARLOCK_NATIVE_CANONICAL=0 invarlock verify evidence --trust-profile trust.json --json > standard.json
INVARLOCK_NATIVE_CANONICAL=1 invarlock verify evidence --trust-profile trust.json --json > accelerated.json
cmp standard.json accelerated.json
```

Measure complete runs on your own inputs. Include startup, recovery,
publication, transfer and independent verification in the comparison.
Encoding time alone cannot predict deployment latency or GPU throughput.

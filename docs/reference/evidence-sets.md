# Combined evidence sets<span id="deterministic-and-judge-evidence-sets"></span>

> **Reference**
>
> **Surface:** The evidence set index, recipient policy, verification and
> reporting.
>
> **Stability:** Each component keeps its own format and meaning. The combined
> formats have closed schemas.
>
> **Use this page when:** Requiring deterministic and repeated judge checks on
> the same frozen answers.

An evidence set combines one captured deterministic comparison and one required
bounded judge comparison over the same complete baseline and subject runs. Both
component policies must pass before a recipient accepts the combined result.

## Eligible components<span id="component-boundary"></span>

Publish each signed component with its own `evaluate` request.

| Member | Eligible policy | Statement pinned by the index |
| --- | --- | --- |
| `deterministic` | Captured comparison using only `exact_match`, `normalized_match`, `numeric_tolerance`, `json_fields`, `json_exact` or `token_f1` | `manifest.json` |
| `judge` | Bounded judge comparison with `decision_role: required` | `envelope.json` |

The deterministic member excludes both recorded scores and normalized NLL.
An advisory judge cannot satisfy the required role.

Both components must bind identical complete run digests, original case-set
digest and evaluated subject identity. Matching case IDs alone is insufficient. Inputs,
references, metadata and answers must match through those complete bindings.
Judge repetitions do not create additional deterministic records.

The index names exactly these two members. Once both child directories
exist under `evidence/`, create the index with the following helper.

```python
from pathlib import Path
from invarlock.evidence_sets.contracts import write_evidence_set_index

write_evidence_set_index(
    Path("evidence"), deterministic="deterministic", judge="judge"
)
```

The helper writes an unsigned `evidence-set.json` transport index.
It calculates actual digests in place of the placeholders shown here.

```json
{
  "format": "invarlock/evidence-set-v1",
  "members": {
    "deterministic": {
      "kind": "captured",
      "path": "deterministic",
      "statement_sha256": "sha256:..."
    },
    "judge": {
      "kind": "judge",
      "path": "judge",
      "statement_sha256": "sha256:..."
    }
  }
}
```

Each statement pin hashes the exact file bytes, including any final newline.
Writing the index grants no signer authority and makes no claim about shared
inputs. Verification rejects nested sets, overlapping member paths, traversal,
symlinks and conflicting format markers.

## Independent recipient policy

The recipient retains its composition policy and both component trust profiles
outside the entire evidence set. Relative profile paths resolve under the
composition policy's parent. The captured profile keeps its existing independent
policy, anchors, verifier identity and signing key. The judge profile keeps its
existing signer, plan, measurement, result and intended-subject pins.

```json
{
  "format": "invarlock/evidence-set-recipient-policy-v1",
  "scope": "same-answer-component-conjunction-v1",
  "index_sha256": "sha256:...",
  "shared_inputs": {
    "baseline_run_sha256": "sha256:...",
    "subject_run_sha256": "sha256:...",
    "case_set_sha256": "sha256:...",
    "subject_artifact_sha256": "sha256:..."
  },
  "members": {
    "deterministic": {
      "kind": "captured",
      "trust_profile": "captured.json",
      "trust_profile_sha256": "sha256:...",
      "role": "required"
    },
    "judge": {
      "kind": "judge",
      "trust_profile": "judge.json",
      "trust_profile_sha256": "sha256:...",
      "role": "required"
    }
  },
  "decision_rule": "all-required-components-pass",
  "statistical_scope": "component-methods-no-joint-confidence"
}
```

The example above is for a local artifact. For a hosted subject,
`shared_inputs.subject_artifact_sha256` must be `null` and
`shared_inputs.subject_service_identity_sha256` must contain
`invarlock.engine.evaluated_subject_digest(subject_run)`. The latter hashes the
complete service descriptor. It cannot identify immutable weights. Local
artifact policies omit the service field. The judge recipient policy must pin
the same evaluated subject in `intended_subject`, and both components still
require the exact complete-run digests.

All composition digests use the `sha256:` prefix. Index and trust-profile
pins hash exact file bytes. Use `run_digest` on each complete run and
`case_set_digest` on the original cases, including `id`, `input`, `expected`
and `metadata`. The two runs must yield the same case set. Approve the
component policies and shared inputs independently before approving the
transport index. Copying identities from a submission cannot establish approval.

The composition reader allows 256 KiB each for the index, composition
policy, component profiles and statement files. Each component's own
limits also apply.

The [offline example](https://github.com/invarlock/invarlock/blob/main/examples/judge-with-deterministic/demo.py)
constructs independent expectations before publishing synthetic components.
Run `python examples/judge-with-deterministic/demo.py --output demo` from the
matching checkout. Inspect `demo/recipient/composition.json` for a complete
policy. The script exits `0` when it reproduces the expected inconclusive
result. Verifying that set with the CLI returns `7`.

## Verification and report commands

```bash
invarlock verify evidence --trust-profile recipient/composition.json \
  --receipt verification.json --json
invarlock report evidence --html report.html --markdown report.md --junit report.xml
```

`verify` freshly authenticates and replays each component with its own recipient
profile, checks common input identity, then requires both accepted results.
Put component signer and policy settings in the independent profiles.
The CLI rejects explicit overrides for those settings.
`--max-bootstrap-draws` remains the recipient's captured replay work allowance.
No provider calls or scorer extensions execute.

Check the verifier's exit status before running `report`. The example writes
files to fresh destinations outside the evidence set.

| Exit | Verification result |
| --- | --- |
| `0` | Both components verified, passed and were accepted. |
| `7` | Both verified. At least one required result was adverse or inconclusive. |
| `4` | The verifier could not establish the required bindings, authentication or replay. Inspect `errors` and the member results. |
| `2` | The CLI refused the invocation or could not publish the result. Check the trust options and output destination. |

After successful replay, `regression` takes precedence over
`insufficient_evidence`. Otherwise both components must pass. Read
`verified` and `accepted` separately.

The optional `--receipt` file stores the unsigned
`invarlock/evidence-set-verification-v1` result, bounded to 1 MiB. Each
member's `receipt` contains its signed receipt as JSON text when issued,
or `null` if unavailable. Both receipts use the verifier identity and key
from the captured trust profile. Each signature covers only its component.

Reports show the original cases, component outcomes and distinct assurance
levels. Rendering cannot establish recipient acceptance. The Python API
also lets you recheck a stored result against both components.

```python
from pathlib import Path
from invarlock.evidence_sets.verification import (
    verify_evidence_set,
    verify_stored_evidence_set_result,
)

result = verify_evidence_set(
    Path("evidence"),
    recipient_policy=Path("recipient/composition.json"),
    receipt=Path("verification.json"),
)
accepted = result.accepted

rechecked = verify_stored_evidence_set_result(
    Path("verification.json"),
    Path("evidence"),
    recipient_policy=Path("recipient/composition.json"),
)
```

Rechecking verifies both components again and compares the complete results
as canonical JSON. Check `rechecked.accepted` before relying on the outcome.
Stored flags and component receipts alone cannot establish current acceptance.

## Statistical scope

The combined policy is a conjunction of component decisions. It provides **no
joint confidence guarantee**. Captured v1 retains its marginal case-based
intervals. Judge evidence retains its declared independent-unit weighting and
family-adjusted bounds. Neither method's confidence level is promoted to a
confidence claim about the entire set.

A stronger metric cannot compensate for a failed required component.
The profile does not support pooling confidence levels, additional members
or arbitrary member graphs. Standalone evidence keeps its own acceptance rules.

For the individual contracts, see [Import and verify captured results](../user-guide/captured-results.md)
and [bounded judge measurements](judge-measurements.md).

## Shared input mismatches<span id="diagnosing-shared-input-mismatches"></span>

A combined report rejects components with different frozen runs, case sets or
subject identities. Its error names the first mismatched binding and shows its
expected and observed digest. Here, expected means the identity derived from the
deterministic component. Observed means the identity bound by the judge component.
This comparison does not establish recipient authorization.

Recipient verification also identifies the first mismatched binding when the
captured component differs from the shared recipient pins. In that error,
expected comes from the external recipient policy. Missing fields are reported
as `<missing>`, separately from `null` for a hosted subject's artifact identity.
Errors identify one mismatch at a time.
Preserve the rejected evidence and compare the named runs or policies before
creating a corrected submission. Diagnostic detail does not change acceptance,
component replay, signatures or the signed evidence formats.

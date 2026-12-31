# Native judge starter

This starter selects `metric: judge` in the same native request used for exact
match and normalized NLL. It generates baseline and subject answers through the
native runtime, freezes the complete runtime evidence, collects bounded judge
ratings, and publishes evidence for offline `verify` and `report`.

Use it when you need to generate new model answers and assess them against a
rubric, such as whether an answer stays within supplied context. A judge rating
is a measurement of that rubric, not a replacement for task-specific tests. To
try the evidence workflow without models, containers or API credentials, start
with the [offline frozen-answer example](https://github.com/invarlock/invarlock/blob/main/examples/judge-measurements/README.md).
To run the judge itself from a local HF checkpoint or GGUF file, use the
[native local judge example](https://github.com/invarlock/invarlock/blob/main/examples/native-local-judge/README.md). That profile
executes the authenticated artifact directly in an offline runtime; this starter
uses a hosted judge account.

The two invented questions demonstrate wiring. They cannot establish benchmark
quality or satisfy the interval precision in the example policy. Replace them
with your own reviewed regression cases and independent-unit assignments before
using the result for a decision. Context needed to judge an answer belongs in
`prompt`. By default, the separate `expected` reference remains authenticated
but is not sent to the judge. To grade against it, set
`plan.prompt.reference_mode: per_case` in `judge-policy.json`. Every case must
then have a string reference, which is sent as a separate `reference` field and
counts toward request limits. It is never added to the evaluated model input.
Omitting the mode or setting it to `none` preserves the original request bytes.

## Prepare

You need Python 3.12 or newer, two local model snapshots, Docker or Podman, a
digest-pinned native runtime image, a supported judge account and an Ed25519
evidence-signing key. Use core and example files from the same source
revision. The [getting-started guide](https://github.com/invarlock/invarlock/blob/main/docs/user-guide/getting-started.md)
explains model identities, image preparation and key separation.
Links open the repository source so they also work in a copied starter.
For a released wheel, select its matching Git tag when reading those pages.

Install the core with live judge collection:

```bash
python -m pip install "invarlock[judge]"
```

Use the example files matching the installed release. For a local source build,
install from the same repository root with
`python -m pip install '.[judge]'`.
Offline judge import, verification and reporting need only the core package.

The `judge` extra pins Inspect `0.3.263`, `httpx==0.28.1` and `httpx2==2.12.0`.
It also pins the provider SDKs for OpenAI `3.13.0`, Anthropic `1.6.0` and
Google Gen AI `2.24.0`. Preflight checks both HTTP clients, Inspect and the
SDK for the selected provider. The grader prefix selects the official
OpenAI, Anthropic, Google or OpenRouter endpoint. The collector rejects
provider base-URL overrides. The starter explicitly selects temperature
`1` and reasoning effort `none` for `openai/gpt-5.6-sol`. Keep these settings
consistent with the approved plan and collection configuration.

Copy this directory to a private workspace. Replace the baseline and subject
artifact identities, immutable revisions, checkpoint and tokenizer digests in
`request.yaml` with your actual models. Supply their artifact files and native
runtime resources as described in the native evaluation guide. The placeholder
digests deliberately prevent this example from claiming real model execution.

Review `judge-policy.json`: the rubric, judge model and configuration, rating
scale, independent units, repetition count, decision thresholds, and call, token,
cost and timeout limits are explicit. Its cost reservations are safety ceilings,
not a price quote. Confirm the approved resolved model identity for your account.
Update the dataset SHA-256 in `request.yaml` whenever the exact case file changes.
Supply the key selected by the grader prefix through your secret manager:
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`/`GEMINI_API_KEY`, or
`OPENROUTER_API_KEY`. The judge code does not persist provider credentials.

Prepare these files before running the commands:

| File | What you supply |
| --- | --- |
| `cases.jsonl` | Prompts and references; each case ID must match the policy's unit assignments |
| `request.yaml` | Exact baseline, subject, case-file digest and output location |
| `judge-policy.json` | Grading instructions, judge configuration, repetition plan, thresholds and collection limits |
| `runtime-profile.json` | Your pinned native images and resources; not supplied by the starter |
| `recipient-policy.json` | Independently approved judge evidence and signer expectations; not supplied by the starter |

Create the runtime profile using the [runtime-profile reference](https://github.com/invarlock/invarlock/blob/main/docs/reference/cli.md#reusable-runtime-profiles).
Prepare the recipient policy using the [judge recipient contract](https://github.com/invarlock/invarlock/blob/main/docs/reference/judge-measurements.md).
The signing key is also supplied by you and stays outside published evidence.

## Evaluate and inspect

Run from your prepared workspace. Start with preflight; continue to evaluation
only after its resource and collection checks pass:

```bash
invarlock evaluate request.yaml --runtime-profile runtime-profile.json \
  --signing-key signer-private.pem --preflight --json
INVARLOCK_ALLOW_JUDGE_NETWORK=1 invarlock evaluate request.yaml \
  --runtime-profile runtime-profile.json --signing-key signer-private.pem --json
```

The scoped network opt-in allows only judge initialization, collection and
cleanup to reach the provider. Native model execution and preflight remain
network-disabled; do not enable the global `INVARLOCK_ALLOW_NETWORK` switch.

After evidence is published, verify it using the independently prepared
recipient policy and render a report:

```bash
invarlock verify evidence --trust-profile recipient-policy.json --json
invarlock report evidence --html report.html --json
```

Preflight makes no provider calls. It checks the native resources, installed
collector, environment, rubric and complete call reservations. Evaluation makes
billable judge calls only within the declared limits. The recipient independently
chooses the trust policy, signer, subject and evidence bindings; do not derive
trust by blindly copying the submitted envelope.

Successful publication creates `evidence/`; it does not mean the comparison
passed. With the two illustrative cases, expect insufficient evidence under the
example precision requirement. Inspect the recorded decision and the verifier's
separate `verified` and `accepted` fields. Use new evidence and report destinations for
each completed transaction because existing outputs are not overwritten.

## Resume or change the inputs

If a deadline or requested stop leaves pending trials, rerun the same request.
`judge-work` retains the original answers and call admissions; the final evidence
destination stays absent for this resumable stop. Admitted calls are not retried.
A failed answer capture is marked and cannot silently regenerate answers. Inspect
that failure before explicitly starting a new capture in a new workspace.
Changing the model, data, rubric, policy or runtime identity requires a new
workspace.

Exhausting a call, token/cost reservation or retained-storage allowance instead
publishes terminal insufficient evidence with
`collection.stop_reason: retained_capacity_exhausted`. An identical invocation
cannot gain new allowance by resuming. Inspect-backed collection also reports
`collection.capacity` to identify the limiting resources; these are conservative
admission reservations, not measured usage or billing. See the
[collection capacity reference](https://github.com/invarlock/invarlock/blob/main/docs/reference/judge-measurements.md#native-scorer).

## Start from answers collected elsewhere

Native `execution.mode: import` can use existing complete provider side files
instead of generating answers. Those files must bind the original judge policy
bytes, schedule and exact output observations. This mode still collects judge
ratings through the installed collector.

Existing evaluator exports can instead use `metric: judge` in a captured
`invarlock/evaluation-request-v2` request with this same policy recipe. That
route accepts explicit text projections and can import retained measurements
through `comparison.judge.measurements` without the collector or credentials.
Already finalized plans and frozen runs use the separate v3 `judge_import` or
`judge_collect` request. These captured-answer routes authenticate the retained
records and judge replay. They do not establish native runtime provenance.
See the
[frozen-answer request guide](https://github.com/invarlock/invarlock/blob/main/docs/reference/judge-measurements.md#frozen-answer-requests-and-preflight)
and the
[recipient verification requirements](https://github.com/invarlock/invarlock/blob/main/docs/reference/judge-measurements.md#replay-authentication-and-acceptance).

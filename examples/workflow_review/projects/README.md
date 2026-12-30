# Check a multi-file project

This example uses scripted answers to an original arithmetic task. Two
editable source files implement the same behavior in Python, TypeScript and
Go. Each language has a clean and a faulty variant for diagnosis and repair.
The default test observations are scripted as well.

From the repository root with the matching wheel installed, use a fresh
directory for each run. To run real CPU checks, build the [offline worker
image](../README.md#prepare-offline-images) first and add
`--image "$CHECK_IMAGE"` to the first command.

```bash
python -m examples.workflow_review.projects.generate exercise
invarlock evaluate exercise/plan.json --workflow-trust exercise/trust.json --preflight --json
invarlock evaluate exercise/plan.json --workflow-trust exercise/trust.json --signing-key exercise/signing.pem --json
invarlock verify exercise/evidence --trust-profile exercise/trust.json --json
invarlock report exercise/evidence --trust-profile exercise/trust.json --html exercise/review.html
```

All 24 submissions require independent review even when their mechanical
checks succeed. The example leaves that review unassigned, so the evidence
verifies with policy `insufficient_evidence`. The generated trust and signing
key illustrate local use. A recipient must independently approve the plan
and signer. Share only the evidence with that recipient, who can replay it
without a container engine.

For a separate run with a finite input domain, use
`python -m examples.workflow_review.projects.generate finite --indexed-probes`
and substitute `finite` for `exercise` in the evaluation and review steps.
The prompt specifies the permitted integer inputs −1, 0 and 4. The project
grade requires exact membership in that set. The references must still
agree and the starting implementation must differ on the claimed input.
The default example accepts new probes. Only declare a finite set if it
covers every input the prompt allows.

## Protected inputs

A `project` grade commits to the editable paths, starting file digests,
entry and line count, ordered input and expected-output digests, and
reference tree identities. Prepare an operator-held JSON object containing
`files`, `tests` and `references` as in [the fixture](fixture.py). Place
it at `projects/<hex>.json` under the resources directory using the hex
portion of its canonical digest. The grader checks its identity before
use. File values accept UTF-8 text and read-only binary assets encoded as
objects with one `base64` field. Dependencies must be pinned by the starting
tree or approved image. No dependency installation runs during grading.

The driver at `main.py`, `main.ts` or `main.go` accepts a JSON array on
standard input and writes one ordered array of answers. Go also requires
`go.mod`. Each invocation gets a separate network-disabled container with
a temporary project tree, bounded time and memory, and no host mounts.
The driver receives the probes. Expected values, private keys and other
implementations stay outside the container. The worker supports up to
2,048 distinct probes, a 32 MiB asset, a 14 MiB starting request and a
4 MiB response. See [the worker](../../../runtime/workflow-checks/project.py)
for the fixed language commands. Only use an independently approved image and project
asset. A signed worker observation still requires trust in the collection
environment.

For repair, submit a JSON object with `edits` mapping permitted paths to
complete replacement text. For an unchanged working tree submit empty
`edits` and an `explanation`. A patch must fix the failures while preserving
working behavior. A finding of `clear` also requires an explanation. For
`fault`, include the exact entry path, one-based line, cause, probe and
expected value. The grader checks the witness against two independently
pinned reference trees and the starting tree. Disagreement leaves the
witness unresolved. A reviewer still needs to assess the location, cause,
justification and adherence to the requested change.

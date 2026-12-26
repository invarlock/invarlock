# K2 Horizon studies and offline replay

The experimental SGLang image build and its dedicated dependency lock have
been retired. None of the five proposed checkpoint comparisons reached
qualification. This repository no longer provides a build or supported capture
path for that experiment.

The completed studies compared two prompts on the **same checkpoint**.
Their signed results and recorded policy decisions remain available for
offline review.

## Replay a public comparison

From the repository root, use an environment with the matching InvarLock
wheel and its CLI installed. Choose a fresh output directory.

```bash
python -I examples/captured-results/replay_reference.py --output routing-result
```

The [32B routing example](../../captured-results/references/k2-32b-routing/README.md)
checks the original evidence and receipt, replays the signed comparison and
writes a new recipient receipt and reports. The expected decision is a
**regression**. A successful replay reproduces that decision. It requires
neither model weights nor a GPU.

The [retained results](retained-results.md) summarize the other comparisons,
missing observations and original replay requirements. The
[source manifest](retained-sources.json) records provenance. For retained
judge measurements, see the [K2 reference](../../judge-measurements/K2-REFERENCE.md).

## Inspect the retired protocol on a CPU

The [catalog](catalog.json), [model-card observations](model-card-observations.json)
and [blocked readiness record](runtime-readiness.json) preserve the proposed
revisions, their limitations and the earlier assessment. The recorded
dependency inventory describes that assessment only. The five selectors
are `0.9b`, `3.7b`, `7b`, `mova-36b-a4b` and `32b`.

With the [development environment](../../../CONTRIBUTING.md#development-setup)
active, inspect a synthetic plan or exercise the offline checks.

```bash
python -m examples.qualification.k2_campaign plan \
  --model 0.9b --output draft-0.9b.json

python -m pytest tests/examples/test_k2_campaign.py \
  tests/examples/test_k2_campaign_edges.py tests/examples/test_captured_reference.py
```

The plan remains `candidate_not_qualified`. It describes 192 cases per
cohort for routing, extraction and arithmetic. Creating it makes no model
calls. The campaign and producer source files remain because the frozen
plans bind their exact bytes. Keep them with any existing captures.

## Verify an existing checkpoint capture

This route requires the original frozen plan, both raw captures, the signed
evidence and separately approved signer key and digests. Use canonical JSON
digests from independent trust records. The repository does not supply a
qualified checkpoint capture. For the completed prompt studies use the
public example above.

```bash
python -m examples.qualification.k2_campaign verify \
  --plan plan.json --baseline baseline-decision/capture.json \
  --candidate candidate-decision/capture.json --evidence evidence \
  --key evidence-public.pem --expected-plan "$EXPECTED_PLAN" \
  --expected-baseline-capture "$EXPECTED_BASELINE_CAPTURE" \
  --expected-candidate-capture "$EXPECTED_CANDIDATE_CAPTURE" \
  --verifier-signing-key verifier-private.pem --verifier-identity k2-recipient \
  --receipts verification-receipts \
  --output verification.json
```

The recipient reconstructs the recorded runs and checks the settings, input
identities, signatures and policies. It writes signed receipts outside the
original pack. Verification exits zero for intact evidence even when the
policy rejects a comparison or finds insufficient evidence. Invalid evidence
exits with status 2.

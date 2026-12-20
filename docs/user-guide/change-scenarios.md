# Evaluate a model change<span id="model-change-workflows"></span>

> **User guide**
>
> **Outcome:** Compare a model change and produce signed evidence, an
> independent verification receipt and a report.
>
> **Audience:** Teams adapting, running, evaluating or releasing models.
>
> **Prerequisites:** Stable case IDs, a representative schedule, a policy
> and independent records of the expected artifacts, runtimes and signers.

Keep the original and changed artifacts, or the complete per-case results
for both versions. InvarLock applies your policy to the same cases and
produces evidence another party can verify.

## Choose how to evaluate the change<span id="choose-the-execution-boundary"></span>

| What you have | How to compare it |
| --- | --- |
| Hugging Face causal checkpoint | Run `hf_transformers` on the saved artifacts. [Example](https://github.com/invarlock/invarlock/tree/main/examples/integrations/hf-transformers) |
| PEFT adapter | [Merge the adapter](https://github.com/invarlock/invarlock/tree/main/examples/integrations/peft-lora) and evaluate the resulting checkpoint. |
| TorchAO weight-only conversion | Run `hf_transformers` on the [materialized dense checkpoint](https://github.com/invarlock/invarlock/tree/main/examples/integrations/torchao-int8). This checks the saved values. Test the live INT8 kernel separately. |
| GGUF artifact | Run `llama_cpp` on the exact [GGUF files](https://github.com/invarlock/invarlock/tree/main/examples/integrations/gguf-llama-cpp). Pin the normalized request for verification. |
| Vision-text checkpoint | Run `hf_vision_text` with the authenticated image inputs. |
| TensorRT-LLM engine | Run `tensorrt_llm` on the engine you intend to ship. InvarLock does not rebuild it from the source checkpoint. |
| A harness export with the schedule, both sets of provider sidecars and paired records | Use native import. See the [LM Evaluation Harness example](https://github.com/invarlock/invarlock/tree/main/examples/integrations/lm-evaluation-harness). |
| Evaluator exports or hosted endpoint captures | [Import and verify captured results](captured-results.md). Pin both complete runs and the request. |

## Separate model creation from evaluation<span id="keep-the-change-boundary-explicit"></span>

The system that trained, pruned, quantized or converted the candidate
remains responsible for creating that artifact. Record the inputs, tool
versions and settings needed to reproduce the change. For quantization,
include the format and any calibration data. Testing the original checkpoint
cannot tell you how a compiled engine or a different kernel will behave.

Native requests can attach [observations](diagnostics.md) such as throughput,
sparsity, lineage or rounding error. Signing binds those records to the
comparison. The scorer and policy still determine the verdict.

## Choose a metric for the task<span id="select-a-metric-that-matches-the-task"></span>

- Use exact match for closed-answer tasks. Native pack-v1 reports include paired
  regressions, paired improvements, effect size, an interval, and McNemar's exact
  test. Captured exact-match comparisons report the effect and interval without
  those discordance counts or McNemar probability.
- Use normalized NLL for expected-continuation likelihood. It does not measure
  general model quality. When tokenizers and target-token accounting are
  comparable, native pack-v1 reports render perplexity ratio as a derived
  interpretation, not a second acceptance metric. Captured NLL reports retain
  the mean ratio and its interval without that perplexity interpretation.
- Use a verifier-replayable native scorer extension for task-specific F1,
  structured extraction, VQA normalization, or another deterministic text score
  computed only from authenticated record facts.
- Use the built-in `judge` scorer and [native judge workflow](evaluation-request.md#judge)
  when fixed answers, a declared
  rubric, a supported text judge, repeated ratings, and independent-unit
  analysis fit the decision. Keep other model-judge results as authenticated
  observations.

## Prepare the same cases for both models<span id="prepare-a-meaningful-paired-schedule"></span>

For a native comparison, both providers must return the same IDs and
input digests in schedule order. Captured comparisons match on case ID,
check inputs, references and metadata, then pair in sorted ID order.
An independently frozen case set can detect an omission shared by both exports.

Select cases from the intended task and record the source revision and
selection method. Include the groups you need to protect. A small example
can confirm that an integration works. It gives little information about
rare failures.

The [hosted Mistral example](hosted-service-requalification.md) and the
[Gemma 4 example](schedule-and-policy.md) each use 400 pairs. Choose your
own count and allowable uncertainty before evaluating. If the evidence
is too imprecise, preserve the result and plan a new comparison. Repeatedly
adding cases until a result passes can bias the decision.

## Evaluate, verify and report<span id="execute-verify-and-report"></span>

For a native run, prepare a [request](evaluation-request.md) that writes
to `evidence/`. The example assumes a shared runtime image for both sides.
Use its approved name and digest for `RUNTIME_IMAGE` and `RUNTIME_DIGEST`.
Check the configuration before allocating model compute.

```console
invarlock evaluate request.yaml --signing-key evidence-signer.pem \
  --runtime-image "$RUNTIME_IMAGE" --runtime-image-digest "$RUNTIME_DIGEST" \
  --preflight
```

Resolve each artifact, provider, schedule, policy, runtime, and destination
error. Preflight cannot predict model behavior.

Evaluate with the evidence key. The verifier supplies a separate
[trust profile](evidence-and-verification.md#prepare-independent-verification-inputs)
and chooses new output paths under `verifier/`. Read each exit status
before continuing.

```console
invarlock evaluate request.yaml --signing-key evidence-signer.pem \
  --runtime-image "$RUNTIME_IMAGE" --runtime-image-digest "$RUNTIME_DIGEST"
invarlock verify evidence/ --trust-profile verifier/trust-inputs.json \
  --receipt verifier/verification.receipt.json
invarlock report evidence/ --html verifier/report.html --explain
```

Import mode uses the same public transaction without runtime-image arguments.
It requires complete provider sidecars and paired records, not aggregate scores.
For evaluator exports and hosted captures, use captured mode and its independent
run and request pins. Deterministic scorers replay retained facts.
Judge verification replays admitted ratings and analysis without calling
the judge again.

## Interpret the outcome

Confirm that the verifier authenticated the evidence, then read the policy
verdict. A completed native verification with exit `7` can mean the policy
rejected an intact comparison. Inspect the failed bound or sample check.
If integrity failed, resolve that problem before interpreting model quality.

A pass covers the named change, cases, scorer and limits. Compare those
with your deployment requirements before approving a release.

## Run the integration examples<span id="run-the-maintained-journeys"></span>

Choose one target from the repository root. The model examples can download
weights, build images and use GPUs. For a local handoff without model
calls, use `make example-evidence-handoff`.

```console
make example-hf-transformers
make example-hf-vision-text
make example-peft-lora
make example-torchao-int8
make example-gguf-llama-cpp
make example-lm-evaluation-harness
make example-tensorrt-llm
make example-evidence-handoff
```

The [TensorRT-LLM example](https://github.com/invarlock/invarlock/tree/main/examples/integrations/tensorrt-llm)
uses Qwen3-0.6B with TensorRT-LLM 1.2.1. It builds BF16 and calibrated
FP8 engines on two compatible CUDA GPUs. For existing engines, use
`make example-tensorrt-llm-prepared` with the inputs listed in that guide.

Other targets have different resource needs. For example, the vision-text
comparison uses Qwen2-VL checkpoints at 2B and 7B. A compact text example
using Qwen3.5 0.8B exercises a different interface and workload.

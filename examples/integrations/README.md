# Find your integration

Already have per-case results? [Import them](../captured-results/README.md)
without running the models again. To collect new results, choose a guide
below and check its hardware and key requirements before starting.

## Work offline

- [Inspect saved evaluator runs](../evaluator-qualification/signed-transactions/README.md)
  from LM Evaluation Harness and Inspect AI.
- [Check a ModelKit handoff](modelkit-handoff/README.md) with
  `python examples/integrations/modelkit_handoff.py --request recipient.json`.
  Supply the model directories, evidence and recipient policy.
- [Inspect an SPDX 3.0.1 AI observation](spdx-ai-observation/README.md) with
  `make example-spdx-ai-observation`. This CPU fixture checks metadata mapping.
  It cannot establish SPDX conformance or acceptance.

## Run a model or evaluator

These targets download or create artifacts and run real inference.
They run from this checkout. Follow the [shared setup](#before-running-a-model-example)
and open the guide for the full command, including required arguments.

| Integration | Make target | What runs |
| --- | --- | --- |
| [Hugging Face Transformers](hf-transformers/README.md) | `make example-hf-transformers` | A Qwen3.5-0.8B checkpoint and a modified version |
| [Hugging Face vision-text](hf-vision-text/README.md) | `make example-hf-vision-text` | Qwen2-VL 2B and 7B on four color images |
| [Hugging Face PEFT](peft-lora/README.md) | `make example-peft-lora` | LoRA training, reload and merge |
| [TorchAO](torchao-int8/README.md) | `make example-torchao-int8` | INT8 weight quantization and checkpoint comparison |
| [GGUF with llama.cpp](gguf-llama-cpp/README.md) | `make example-gguf-llama-cpp` | Qwen3.5-0.8B Q8 and a Q5 derivative |
| [BF16 to GGUF](gguf-deployment/README.md) | `make example-gguf-deployment` | Transformers on CUDA and llama.cpp on CPU for selected 8B, 9B and 27B profiles |
| [TensorRT-LLM](tensorrt-llm/README.md) | `make example-tensorrt-llm` | Qwen3-0.6B engines on Linux with Docker and two compatible CUDA GPUs |
| [LM Evaluation Harness](lm-evaluation-harness/README.md) | `make example-lm-evaluation-harness` | Per-case outputs from the upstream evaluator |
| [Inspect AI](inspect-ai/README.md) | `make example-inspect-ai` | A native Inspect task and scorer |
| [OpenAI Evals](openai-evals/README.md) | `make example-openai-evals` | CPU Match adapter with no retained signed transaction |

## Import from an existing evaluator

Use `adapter: evaluator-native-json` for [supported SDK exports](../evaluator-qualification/maintained/CAPTURE.md#dedicated-native-shapes).
With compatible dependencies, `invarlock.engine.export_evaluator_result`
can also convert SDK objects for `adapter: evaluator-json`. Use
`capture_evaluator_run` for explicitly mapped records. The recipient needs
only core InvarLock to verify the result offline.

Keep the planned case IDs, actual model and source identities, slices and
per-case records. An aggregate score alone cannot reproduce exact matches,
reference likelihoods or judge ratings. Record the provenance of any
additional numeric metrics.

Compare the [six-pair Harness check](../captured-results/references/harness-likelihood/README.md)
with the [two-model Mistral run](evaluator-live/references/mistral-7b-sentinel/README.md)
across 19 evaluator profiles. The [priority workflows](evaluator-live/references/priority-workflows/README.md)
include local and HTTP comparisons, judge budget and restart checks, policy
rejections and insufficient-evidence outcomes.

## Before running a model example

Start at a clean, committed repository root with Git, Make, Python 3.12+ and
`uv`. Use the specified container engine and hardware. Allow network access
for initial downloads and builds, and space for snapshots and image layers.

Keep keys and a fresh trust directory outside the workspace. Replace the
`/secure` placeholders with real paths to Ed25519 PEM files. Use a new workspace
and trust directory for each run. Avoid symlinks in all path components.
On macOS, use the resolved temporary directory because `/tmp` is a symlink.

- The evidence key signs the comparison. A separate verifier key signs the receipt.
- Harness, Inspect and OpenAI Evals also need a builder key pair for the runtime
  image. Keep the private key for image construction. Use the public key to
  check the signature at completion.

For example, the Inspect launcher takes all three key roles.

```bash
make example-inspect-ai EXAMPLE_ARGS="--evidence-signing-key /secure/keys/evidence.pem --verifier-signing-key /secure/keys/verifier.pem --builder-signing-key /secure/keys/builder.pem --builder-public-key /secure/keys/builder-public.pem --trust-root /secure/trust/inspect-ai"
```

Keep all required arguments when adding flags to `EXAMPLE_ARGS`. For a
specific GPU, supported checkpoint examples accept `--runtime-device cuda:1`.
The evaluator bridges use `--device cuda:1` where supported. The signed
evaluator commands never use `--ephemeral-trust-root`. That option is for
disposable demonstrations on supported workers.

The evaluator launchers rerun the evaluator in the inspected image at
completion. They retain the upstream records and remove the temporary image
tags they created, even when retaining the workspace. Their adapters live in
`examples/integrations/evaluator_transaction/` and are separate from the
installed Python API.

TensorRT-LLM builds engines on the selected GPUs and authenticates the resulting
bytes. Independently compiled engines may differ.

## Check the result

Keep the immutable evidence directory, separate receipt and reviewer trust
inputs. The HTML report explains the result. Verification checks the evidence
against the reviewer's expectations.

A comparison can fail its policy even when the evidence is authentic. Where
supported, `--allow-policy-fail` preserves a rejection for inspection. It
cannot override the decision or an integrity failure. After a setup or worker
failure, fix the cause and use fresh output paths.

To try acceptance, policy rejection and tampering with local fixtures,
follow the [offline handoff](../README.md#try-an-offline-handoff) instructions.

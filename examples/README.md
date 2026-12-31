# Choose an example

**[Verify a signed comparison](quickstart/README.md)** to see what a reviewer
receives. **[Open two worked reviews](client-review/README.md)** to see why
a release owner might decline a model even when the comparison passes.
Both examples run on a CPU without new model calls.

Use [matching package and example versions](../docs/user-guide/getting-started.md#matching-wheels-and-examples).

## Choose by what you want to do

### Work offline

- [Replay a model comparison](captured-results/references/README.md) or
  [inspect 10,260 saved judge ratings](judge-measurements/references/k2-32b-luna-xhigh-heldout/README.md).
- [Import judge ratings](judge-measurements/README.md) to see an example
  with insufficient evidence, or [combine judge and deterministic checks](judge-with-deterministic/README.md).
- [Check a delivered model package](integrations/modelkit-handoff/README.md),
  [verify a receipt in CI](ci/README.md) or [apply an OPA or CUE policy](policy-engine-interop/README.md).

### Try an offline handoff

From the repository root, `make example-evidence-handoff` uses disposable keys
to demonstrate acceptance, a policy rejection and rejection of altered evidence.
The verifier rejects paths through symlinks. On macOS, resolve the temporary
directory for this command.

```bash
TMPDIR="$(cd "${TMPDIR:-/tmp}" && pwd -P)" make example-evidence-handoff
```

### Use existing results

- [Compare paired records](captured-results/README.md) or
  [bring a Langfuse experiment](integrations/langfuse/README.md).
  Keep the inputs and outputs for each case.
- [Trace a score change](../docs/reference/evaluation-records.md#explain-an-additive-score-change)
  to individual contributions, including omitted terms and rounding.

### Collect new answers

- [Connect your pipeline](answer-capture/README.md) with an offline example
  before substituting your executable or Python module.
- [Compare two HTTP deployments](hosted-service/README.md) or
  [run a model and judge its answers](native-judge/README.md).
  Check the call limits and costs first. These paths can make live requests.

## Inspect a practical model change

These examples use retained measurements. You can inspect them without
calling a model. The thresholds belong to each example.

| Change | What happened |
| --- | --- |
| [Quantize Qwen3.5-9B from BF16 to GGUF](integrations/gguf-deployment/README.md#retained-results) | Exact matches rose from 212 to 219 out of 400. The policy allowed a drop of 2 percentage points and required at least 20% on each side. Both checks passed. |
| [Add an extraction instruction to K2 32B](judge-measurements/references/k2-32b-luna-xhigh-heldout/README.md#task-and-proposed-change) | Across 1,288 source units the candidate met both the regression limit and the minimum rubric score. |
| [Replace a base Mistral checkpoint with an instruction-tuned one](captured-results/references/mistral-7b-likelihood/README.md) | On 400 prose continuations, normalized log loss increased by about 9.1%. The policy allowed 5% and rejected the change. |

The [six-case Harness check](captured-results/references/harness-likelihood/README.md)
and [Mistral HTTP example](hosted-service/references/mistral-7b-http/README.md)
test integration behavior. The HTTP example passed at 6% exact match because
its policy set no minimum accuracy and the change stayed within tolerance.

## Terms used in the examples

The **baseline** is the version you compare against. Reports call the proposed
change the **candidate**. Requests and evidence use `subject` for that same
version. A **pair** contains both versions' results on one case.
The **policy** sets the requirements before you evaluate the results.

A **fixture** supplies example data. The guide for each example identifies
synthetic inputs or retained model measurements. Successful verification
can confirm a recorded rejection. It does not authorize deployment.

## Run a model-backed integration

Read the [integration setup](integrations/README.md#before-running-a-model-example)
first. These targets need additional arguments and can download checkpoints,
create artifacts and run inference.

| Change | Guide and Make target |
| --- | --- |
| Checkpoint or image input | [Transformers](integrations/hf-transformers/README.md) · `make example-hf-transformers` or [vision-text](integrations/hf-vision-text/README.md) · `make example-hf-vision-text` |
| Adapter merge or quantization | [PEFT](integrations/peft-lora/README.md) · `make example-peft-lora` or [TorchAO](integrations/torchao-int8/README.md) · `make example-torchao-int8` |
| Runtime or evaluator | [Find your integration](integrations/README.md) for GGUF, TensorRT-LLM, Harness, Inspect and other options |

Model runs require a clean committed checkout, caller-owned evidence and verifier
keys and a new directory for trust inputs. Some evaluator integrations also
require builder keys. A completed run produces a signed evidence pack, a
separate verification receipt and an evidence report.

`--prepare-only` skips evaluation. Transformers, PEFT and TorchAO preparation
can still download or prepare models. Vision-text preparation writes inputs
without downloading checkpoints. Where supported, `--ephemeral-trust-root`
creates disposable demonstration keys.

## Adapt an example to your own comparison

Choose cases and [acceptance requirements](../docs/user-guide/schedule-and-policy.md)
for your workload. Follow the [model-change guide](../docs/user-guide/change-scenarios.md)
or [import existing results](../docs/user-guide/captured-results.md).
The reviewer supplies [independent trust inputs](../docs/user-guide/evidence-and-verification.md).

For [K2 Horizon studies and offline replay](qualification/k2-horizon/README.md),
start with the signed 32B routing example. The experimental image build is retired.

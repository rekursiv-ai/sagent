# Self-hosted Models

Sagent can run HuggingFace causal LMs through the `SelfHosted` provider. The
default public model is `Qwen/Qwen3.8-27B`. On CUDA, Qwen3 and Qwen3.5
checkpoints run in priml's paged sampler; every other model and device loads
through `transformers`.

Install the optional local runtime dependencies from a checkout:

```bash
uv sync --extra selfhosted
```

Or install them from PyPI:

```bash
pip install "sagent[selfhosted]"
```

Use the default Qwen 3.8 model:

```bash
sagent --provider SelfHosted
```

Or download a Qwen 3.8 snapshot and load it from a local cache path:

```bash
hf download Qwen/Qwen3.8-27B --local-dir /opt/models/qwen3.8-27b
```

Run it from Python:

```python
from sagent.agent.agent import Agent
from sagent.providers.selfhosted.server import SelfHosted

async with SelfHosted() as local:
    model = local["Qwen/Qwen3.8-27B+bfloat16+cuda"]
    async with Agent(model=model, system_prompt="Answer concisely.") as agent:
        print(await agent.send("Say hi."))
```

The weights load on the first request.

Run Qwen 3.8 27B from the CLI:

```bash
sagent --provider SelfHosted --model Qwen/Qwen3.8-27B+bfloat16+cuda
```

Test Qwen 3 0.6B on macbook:

```bash
# To reduce memory: use a shorter bare prompt, load no tools, use less effort
sagent --provider SelfHosted --model Qwen/Qwen3-0.6B+float16+mps --max-tool-call-rounds 1 --tools none --effort none
```

Note that on the first turn, the model might need extra warmup time (e.g., run compile).

SelfHosted model specs are the HuggingFace repo ID or local path followed by
`+` options in any order:

```text
MODEL[+DEVICE][+DTYPE][+compile][+SIZE]
```

`SIZE` caps the context window, such as `+200k`; `+fullcontext`, the default, uses the config's.

Supported devices are `cpu`, `cuda`, `mps`, and `shard`. `shard` delegates
placement to `accelerate` through `device_map="auto"` so large models can shard
across visible GPUs. When no device option is provided, SelfHosted uses MPS if
available, then CUDA if available, then the PyTorch CPU default.

Supported dtypes are `float16`, `bfloat16`, and `float32`; `torch.float16`,
`torch.bfloat16`, and `torch.float32` are accepted too. `compile` wraps the
loaded model with `torch.compile`; it is off by default because it can add a
large first-request cost and varies by device/backend.

Each option category may appear at most once. These are invalid:

```bash
# Invalid
sagent --provider SelfHosted --model Qwen/Qwen3.8-27B+bfloat16+float16
sagent --provider SelfHosted --model Qwen/Qwen3.8-27B+cuda+mps
```

To force a local cache path, pass it as the model:

```bash
sagent --provider SelfHosted --model /opt/models/qwen3.8-27b+bfloat16+cuda
```

Cloud Qwen model IDs such as `qwen-plus-3.7` still route to DashScope. Use
`SelfHosted` explicitly for local paths and HuggingFace snapshots.

Other frontier open-weight HuggingFace repos to evaluate with the same provider:

| Model | Repo ID |
| --- | --- |
| DeepSeek V4 Flash | `deepseek-ai/DeepSeek-V4-Flash` |
| DeepSeek V4 Pro | `deepseek-ai/DeepSeek-V4-Pro` |
| Qwen 3.6 35B-A3B | `Qwen/Qwen3.6-35B-A3B` |
| Qwen 3.8 27B | `Qwen/Qwen3.8-27B` |
| Kimi K2 Thinking | `moonshotai/Kimi-K2-Thinking` |
| GLM 4.6 | `zai-org/GLM-4.6` |
| Gemma 4 31B IT | `google/gemma-4-31B-it` |

Check each model card for license, hardware, quantization, chat-template, and
`trust_remote_code` requirements. Some newly released architectures require the
latest `transformers` build or a serving runtime such as vLLM or SGLang before
they work with `AutoModelForCausalLM`; multimodal or custom-code models may need
additional runtime support.

The `selfhosted` extra tracks the released HuggingFace runtime stack needed by
these examples: `transformers`, `accelerate`, `torchvision`,
`compressed-tensors`, `sentencepiece`, `protobuf`, `safetensors`, and `torch`.
Kimi checkpoints are tagged as custom-code models, so they still require an
explicit `trust_remote_code=True` load.

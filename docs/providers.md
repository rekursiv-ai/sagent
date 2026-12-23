# Providers

Sagent separates providers from models. A provider owns authentication and creates model objects. A model sends typed requests and returns typed responses.

## Public provider matrix

| Provider class | Environment variable | Default model | Utility model | Notes |
| --- | --- | --- | --- | --- |
| `Anthropic` | `ANTHROPIC_API_KEY`, or workload identity | `opus-5.6` | `haiku-5.5` | Anthropic API-key provider; `best` resolves to `fable-5.2`. |
| `OpenAI` | `OPENAI_API_KEY`, or workload identity | `sol-6.2` | `luna-6.0` | OpenAI API provider; `best` resolves to `astra-6.3`. |
| `Google` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` | `gemini-argon-4.0` | `gemini-flash-lite-3.5` | Google Gemini provider. |
| `Moonshot` | `MOONSHOT_API_KEY` | `kimi-3.0` | `kimi-2.6` | OpenAI-compatible Kimi provider. |
| `DashScope` | `DASHSCOPE_API_KEY` | `qwen-plus-3.7` | `qwen-flash-3.8` | Alibaba DashScope provider. |
| `MiniMax` | `MINIMAX_API_KEY` | `minimax-3.0` | `minimax-3.0` | MiniMax provider. |
| `SelfHosted` | none | `Qwen/Qwen3.8-27B` | same as default | Local HF models: priml's paged sampler on CUDA for Qwen3 and Qwen3.5, `transformers` otherwise; `SelfHosted(model=...)` names what every role means. |
| `OpenAICompatible` | subclass-defined | subclass-defined | subclass-defined | Base class for chat-completions-compatible APIs. |

The public package is designed around API-key providers. With no key, `OpenAI` and `Anthropic`
also sign in by workload identity: set `OPENAI_IDENTITY_TOKEN_COMMAND`, a command
that prints an identity token, with `OPENAI_IDENTITY_PROVIDER_ID` and
`OPENAI_SERVICE_ACCOUNT_ID`; or `ANTHROPIC_IDENTITY_TOKEN_COMMAND` with
`ANTHROPIC_FEDERATION_RULE_ID`, `ANTHROPIC_ORGANIZATION_ID`, `ANTHROPIC_SERVICE_ACCOUNT_ID` and
`ANTHROPIC_WORKSPACE_ID`. A key wins when both are set.

## Subscriptions and API keys

A provider is billed one of two ways:

| Kind | Providers | Billed | Signed in by |
| --- | --- | --- | --- |
| Subscription | `anthropic-cli` (the `claude` login), `openai-sub` (a ChatGPT plan), `google-cli`, `kiro-cli`, `kimi-code` (a Kimi Code plan) | A monthly plan, within its quota | The vendor's own login: `sagent login --provider NAME` |
| API key | `anthropic`, `openai`, `google`, `deepseek`, and every other provider that names a key variable | Every call | Its environment variable, or a key saved with `sagent login --provider NAME` |

What decides the kind is how a call is billed, not what signs it: `kimi-code` signs with a key the plan issues, `KIMI_CODE_API_KEY`, yet each call spends the plan's quota, so it is a subscription, with a named account per plan and a spent quota moving to the next, as the others do.

A call on a subscription costs nothing beyond the plan, and a call on an API key is billed, so use subscriptions by default and API keys on purpose.

Say which you mean. Sagent starts on the first provider in its list, `anthropic`, an API key, unless `--provider` or `SAGENT_PROVIDER` names another; and a model named without its provider (`--model opus-5.5`) is asked of the provider in use first, then of each provider in list order, where an API-key provider comes before its subscription.

### Subscriptions only

```bash
sagent login --provider anthropic-cli    # once per login
sagent login --provider openai-sub
```

and in your shell profile:

```bash
export SAGENT_PROVIDER=anthropic-cli
export SAGENT_ALLOW_PROVIDERS=anthropic-cli,openai-sub
```

The allow-list keeps a session, and every agent it starts, off the API-key providers. A second login of one subscription is a named account: `sagent login --provider anthropic-cli --account work`, chosen with `--account work`. When a call spends a login's quota, Sagent moves it to the next login with quota left, in the order `/login.precedence` sets. A login found signed out is passed over the same way, unless it is the account you chose with `--account` or `/account`: that one stops the turn until you sign in again.

### API keys only

With no subscription, as with DeepSeek, give the key once and start on its provider:

```bash
printf '%s\n' "$KEY" | sagent login --provider deepseek   # or export DEEPSEEK_API_KEY
export SAGENT_PROVIDER=deepseek
```

Saving the key is safe here: no subscription stands to be displaced by it. A rate limit on the key is waited out. One key is saved for each provider; a second key of the same provider is not stored: give it in the environment of the job that spends it, as below.

### Both on one machine

Keep the key out of everyday sessions and give it only to the jobs meant to spend it:

- Do not export the key from your shell profile, and do not save it with `sagent login`. Either way every later session can find it. `claude` itself also prefers an exported `ANTHROPIC_API_KEY` over its login, so a key in the profile quietly moves your own work onto it.
- Limit everyday sessions to your subscriptions, as above.
- Run a job that should use the key through a small wrapper that puts the key in that one command's environment and allows only the API-key providers. A missing or rejected key then fails the job, instead of falling back to your subscription:

  ```bash
  #!/usr/bin/env bash
  # with-api-keys: run one command with the API keys in ~/.secrets/api-keys.env (mode 600).
  set -euo pipefail
  set -a; . ~/.secrets/api-keys.env; set +a   # ANTHROPIC_API_KEY=..., OPENAI_API_KEY=...
  export SAGENT_ALLOW_PROVIDERS=anthropic,openai
  unset SAGENT_PROVIDER                       # a provider named here joins the allowed ones
  exec "$@"
  ```

  ```bash
  with-api-keys sagent --provider anthropic < task.md
  ```

The wrapper reads the key from a file rather than taking it as an argument, so it stays out of process listings. A rate limit on the key is the key's own: Sagent waits it out and never moves the job to a subscription or to another key.

## Where a key comes from

Every API-key provider looks for its key in the same order, and uses the first
it finds:

1. `api_key=`, where the provider's constructor takes one.
2. Its environment variable (`OPENAI_API_KEY`; Google reads `GOOGLE_API_KEY`,
   then `GEMINI_API_KEY`).
3. Workload identity, for `OpenAI` and `Anthropic`, when its token command is
   set.
4. The key saved for the provider.

A key is saved from a program, with no terminal and no environment variable:

```python
from sagent.providers.openai.api import OpenAI

await OpenAI().save_key(key)
```

or from a shell, typed without echo at a terminal, else read from standard
input:

```bash
sagent login --provider openai
printf '%s\n' "$KEY" | sagent login --provider openai
```

Neither prints the key. It is kept in
`<config>/rekursiv-ai/secrets/<provider>.json`, one key for each provider: a
plaintext file that only its owner can read (mode `0600`; a directory Sagent
makes for it is `0700`). Anyone who can read that user's files can read the
key. In CI, or wherever a secret manager is at hand, keep the key there and
pass it by the environment variable instead.

On a desktop, the system keyring can hold saved keys instead of the file:
Secret Service on Linux, the Keychain on macOS, the Credential Manager on
Windows.

```bash
pip install 'sagent[keyring]'
export SAGENT_KEY_STORE=keyring   # file, the default, or keyring
sagent login --provider openai
```

With `SAGENT_KEY_STORE=keyring`, keys are saved and read only in the keyring,
as the entry `sagent` / `<provider>`; a key file is ignored, and none is
written. A provider asks the keyring once, at its first request. A keyring
that is locked or does not answer within 10 seconds reads as no key, and
`sagent login` reports that it could not save, so a headless run never waits
on an unlock dialog.

`sagent login` saves a key only for the provider `--provider` names. Without
it, and at the prompt, `/login` on an API-key provider saves nothing and says
how. A request with no key says which variable is unset and the `sagent login`
command that saves one. A provider that takes no key (`Ollama`, `LMStudio`,
`Vertex`, `SelfHosted`) saves none.

An environment variable moves each provider's endpoint, to a proxy or a
gateway; `base_url=` wins over it:

| Provider class | Endpoint variable | Holds |
| --- | --- | --- |
| `Anthropic` | `ANTHROPIC_BASE_URL` | the origin, as for Claude Code: `https://api.anthropic.com` |
| `OpenAI` | `OPENAI_BASE_URL` | `https://api.openai.com/v1` |
| `OpenAISub` | `OPENAI_SUB_BASE_URL` | `https://chatgpt.com/backend-api/codex` |
| `Google` | `GOOGLE_GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta`, its version included |
| `Moonshot` | `MOONSHOT_BASE_URL` | `https://api.moonshot.ai/v1` |
| `DashScope` | `DASHSCOPE_COMPATIBLE_BASE_URL` | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` |
| `MiniMax` | `MINIMAX_BASE_URL` | `https://api.minimax.io/v1` |

Each other API provider names its own in its class's `base_url_variable`, such
as `GROQ_BASE_URL` or `VERTEX_BASE_URL`.

## Basic usage

A `ModelCatalog` offers every provider by name, sharing one HTTP client and process pool:

```python
from sagent.providers.catalog import ModelCatalog

async with ModelCatalog() as catalog:
    model = catalog["google"]["gemini-pro-3.1"]
    utility = catalog["google"]["utility"]
```

A provider also works alone. API-key providers look for their key when a request is made, in the environment and then in the key saved:

```python
from sagent.providers.google.api import Google

async with Google() as google:
    model = google["gemini-pro-3.1"]
```

Looking a model up does no I/O. An unknown model ID raises `UnknownModelError`.

Catalog keys are exact names of the form `family-major.minor`, such as
`sol-6.2`, `luna-6.0`, and `opus-5.5`. A prefix names the newest model it
starts: `sol` and `sol-6` both mean `sol-6.2`, and `opus-4` means `opus-4.8`.
The roles `default`, `utility`, and `best` resolve the same way. Vendor wire
IDs remain accepted as compatibility aliases. A bare model ID selects its
largest context window. Append `+272k` for a smaller
OpenAI window or `+200k` for a smaller Anthropic window when the model offers
one. An explicit `+1m` is also accepted when the bare model already provides
that window. Both OpenAI providers use the Responses API. Supported reasoning
efforts vary by model.

API-key requests send output-token limits and temperature for non-reasoning
models. The subscription backend omits those unsupported fields. Both paths
replay local conversation history with `store: false`, preserving encrypted
reasoning and image-bearing tool results. Existing sessions need no conversion.

## CLI dispatch

```bash
sagent --provider google --model gemini-pro-3.1
```

`--provider` takes the name `ModelCatalog` offers the provider under, in any case and with or without separators (`Google`, `openai_sub`), or an alias (`gapi`, `acli`).

If no provider answers to the name, Sagent reports an error. No flag takes a
key, so none lands in shell history: set the provider's variable, or save the
key with `sagent login --provider NAME`.

## Provider inference

`ModelCatalog.model(name, current=...)` finds the provider that serves a model
name: it asks the current provider first, then each other provider in the order
offered. Short IDs such as `opus-4.8` and `luna-6.0`, and vendor wire IDs such
as `claude-sonnet-4-6`, switch providers without a separate provider argument.
`PROVIDER/MODEL` asks only that provider. `SelfHosted` answers to any name with
a `/`, a Hugging Face repo or a local path; a repo whose org names a provider
is `selfhosted/ORG/NAME`.

`AgentSelf(model=...)` and `--model` resolve names this way.

## Context-window tags

Anthropic model IDs may include window tags such as:

```bash
sagent --provider Anthropic --model sonnet-4.6+200k
sagent --provider Anthropic --model opus-4.7+1m
```

The provider strips the tag for API calls and uses it to select the request-token budget.

## OpenAI-compatible endpoints

Subclass `OpenAICompatible` (`sagent.providers.openai.compat`) for endpoints that implement OpenAI chat completions.

Set the subclass's `package` and `section` (where its model catalog lives), `url`, and `key_variable`. Override `encode` for whatever its server reads differently.

```python
from sagent.providers import moonshot
from sagent.providers.openai.compat import OpenAICompatible


class Kimi(OpenAICompatible):
    package, section = moonshot, "moonshot"
    url = "https://api.moonshot.ai/v1"
    key_variable = "MOONSHOT_API_KEY"
    reasoning_field = "reasoning_content"


async with Kimi() as kimi:
    model = kimi["default"]
```

`Kimi(api_key=..., base_url=...)` overrides the key and the class `url` at construction time.
Set `base_url_variable` to name an environment variable read between the two.
A subclass that names a `key_variable` saves and reads a key as every API-key
provider does: `await Kimi().save_key(key)` writes `moonshot.json`, named for
its `section`. One that names none takes no key.

## Self-hosted HuggingFace models

Use `SelfHosted` for HuggingFace causal LMs. On CUDA, Qwen3 and Qwen3.5
checkpoints run in priml's paged sampler; every other model and device loads
through `transformers`:

```bash
uv sync --extra selfhosted
# Or: pip install "sagent[selfhosted]"
hf download Qwen/Qwen3.8-27B --local-dir /opt/models/qwen3.8-27b
sagent --provider SelfHosted
sagent --provider SelfHosted --model /opt/models/qwen3.8-27b+bfloat16+cuda
sagent --provider SelfHosted --model Qwen/Qwen3-0.6B+float16+cuda \
  --effort none --max-tool-call-rounds 1
```

Python API:

```python
from sagent.providers.selfhosted.server import SelfHosted

async with SelfHosted() as local:
    model = local["Qwen/Qwen3.8-27B+bfloat16+cuda"]
```

Pass a local snapshot path as the model name or `--model` when you want to use an
already-populated cache. SelfHosted options such as `+cuda`, `+bfloat16`, and
`+compile` can appear in any order. Cloud Qwen IDs continue to infer
`DashScope`; select `SelfHosted` explicitly for local model paths.

Examples of frontier open-weight HuggingFace repos to evaluate:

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

## Model contract

A model exposes:

- `capability`: every setting it offers, its limits, and its prices.
- `settings`: the settings chosen; assign to change them.
- `count(request)`: tokens a request would send, exact where the vendor says.
- `stream(request)`: yields `TextChunk`s as the reply is written, then the finished `Response`.

A transient failure raises a `RetryableError` subclass such as `RateLimitedError`; others raise errors such as `AuthError` and `ContextOverflowError`. `Response` holds the reply's records, token counts, spend, and stop reason.

## Pricing and costs

Provider model profiles include token limits and per-million-token pricing. Sagent records request, response, cache-write, and cache-read tokens for every response. `Agent.spend_usd` and CLI `--max-budget-usd` use these costs.

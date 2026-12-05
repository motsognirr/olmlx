# applerum

> applerum was previously named **olmlx**. The package, the `applerum` command, the `APPLERUM_` environment variables and the `~/.applerum` data directory all carry the new name.

Drop-in Ollama API replacement powered by Apple's [MLX](https://github.com/ml-explore/mlx) framework. Get faster inference on Mac M-series hardware while using any tool that speaks the Ollama REST API.

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4/M5)
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)

## Install

### Option 1: Install from PyPI (recommended)

Requires Apple Silicon — the MLX backend is arm64-only.

```bash
# With uv (recommended) — installs an isolated tool, Python handled for you
uv tool install applerum

# ...or with pipx
pipx install applerum

# Start the server
applerum
```

Upgrade later with `uv tool upgrade applerum` (or `pipx upgrade applerum`).

To install the latest unreleased version straight from git instead:

```bash
uv tool install git+https://github.com/motsognirr/applerum.git
```

On first run, `~/.applerum/models.json` is created with example model mappings.

### Option 2: From source

```bash
git clone <repo-url> && cd applerum
uv sync --no-editable
uv run applerum
```

The server starts on `http://localhost:11434` — the same default port as Ollama.

### Optional extras

Text-to-speech (`/v1/audio/speech`, `applerum chat --voice`) ships in the `audio`
extra; the `voice` extra adds microphone capture on top.

Kokoro's English text processing also needs the spaCy `en_core_web_sm` model,
which is **not on PyPI** (spaCy distributes its models as GitHub-release
wheels), so it is not pulled in automatically. Because `uv tool` / `pipx`
installs are isolated, the model has to go **into the same environment** as
applerum — a bare `python -m spacy download` would target the wrong interpreter.
Install it alongside the extra:

```bash
# uv — install the extra and the spaCy model into applerum's isolated tool env
uv tool install "applerum[audio]" \
  --with "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

# ...or with pipx — install the extra, then inject the model into its venv
pipx install "applerum[audio]"
pipx inject applerum "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

Swap `audio` for `voice` to also get push-to-talk mic capture. Source installs
(`uv sync`) provision the model automatically — no extra step. Without it, the
first `/v1/audio/speech` request fails with a spaCy load error.

Text-to-image (`/v1/images/generations`, via [mflux](https://github.com/mflux-community/mflux))
ships in the `image` extra: `uv tool install "applerum[image]"`, `pipx install
"applerum[image]"`, or `uv sync --extra image` from source. See
[Image Generation](#image-generation).

## CLI

```bash
applerum                        # Start the server (default)
applerum serve                  # Start the server (explicit)
applerum chat <model>           # Interactive terminal chat with MCP tool support
applerum models list            # List locally downloaded models
applerum models pull <name>     # Download a model
applerum models show <name>     # Show model details
applerum models delete <name>   # Delete a local model
applerum models search <query>  # Search for models by name (fuzzy matching)
applerum flash prepare <model>  # Prepare a model for flash inference
applerum flash info <model>     # Show flash preparation status
applerum bench run [--model M]  # Run benchmark scenarios
applerum bench compare <a> <b>  # Compare two benchmark runs
applerum bench list             # List past benchmark runs
applerum config show            # Show current configuration
applerum service install        # Install as launchd service
applerum service status         # Check service status
applerum service uninstall      # Remove the service
```

## Terminal Chat

`applerum chat` provides an interactive terminal chat that runs inference directly in-process — no server needed. It supports MCP tool servers for agent-style workflows where the model can call external tools.

```bash
# Basic chat
applerum chat qwen3:8b

# With a system prompt
applerum chat qwen3:8b --system "You are a helpful coding assistant"

# With MCP tools (reads ~/.applerum/mcp.json by default)
applerum chat qwen3:8b --mcp-config path/to/mcp.json

# Disable thinking or MCP
applerum chat qwen3:8b --no-thinking --no-mcp
```

### Slash commands

| Command | Description |
|---|---|
| `/exit` | Quit the chat |
| `/clear` | Clear conversation history |
| `/tools` | Show available MCP tools |
| `/skills` | Show loaded skills |
| `/system <prompt>` | Set or show the system prompt |
| `/model <name>` | Switch to a different model |

Multiline input is supported with a trailing `\`.

### MCP tool servers

Configure MCP servers in `~/.applerum/mcp.json` using the same format as Claude Desktop:

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    },
    "remote": {
      "url": "http://localhost:8080/sse"
    }
  }
}
```

Entries with `command` use stdio transport; entries with `url` use SSE transport. When tools are available, the model can call them and the results are automatically fed back for the model to continue — a full agent loop.

### Skills

Skills are markdown files that provide specialized instructions the model can load on demand. Instead of stuffing everything into the system prompt, skill descriptions are listed briefly and the model uses a `use_skill` tool to load the full content only when relevant.

```bash
# Create the skills directory and copy the examples
mkdir -p ~/.applerum/skills
cp examples/skills/*.md ~/.applerum/skills/

# Chat with skills enabled (default)
applerum chat qwen3:8b

# List loaded skills in chat
/skills

# Disable skills
applerum chat qwen3:8b --no-skills

# Use a custom skills directory
applerum chat qwen3:8b --skills-dir /path/to/skills
```

Skill files use a simple frontmatter format:

```markdown
---
name: code-review
description: Structured code review focusing on correctness, clarity, and maintainability
---

When reviewing code, follow this structured approach...
```

The `name` field is required; `description` is optional but recommended — it's shown in the system prompt so the model knows when to use each skill.

**Included example skills** (in `examples/skills/`):

| Skill | Description |
|---|---|
| `code-review` | Structured review: correctness, clarity, maintainability, security |
| `explain` | Explain code or concepts, adapting depth to the question |
| `commit-message` | Write clear conventional commit messages from diffs |
| `debug` | Systematic debugging: reproduce, isolate, fix, verify |
| `refactor` | Safe refactoring — improve structure without changing behavior |

## Auto-start on Login (macOS)

```bash
# Install as a launchd service — starts on login, restarts on crash
applerum service install

# Check status
applerum service status

# Remove the service
applerum service uninstall
```

The service writes logs to `~/.applerum/applerum.log`.

## Model Configuration

Edit `~/.applerum/models.json` to map Ollama-style model names to HuggingFace repos. MLX-format models from [mlx-community](https://huggingface.co/mlx-community) work best:

```json
{
  "llama3.2:latest": "mlx-community/Llama-3.2-3B-Instruct-4bit",
  "mistral:7b": "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
  "qwen2.5:3b": "mlx-community/Qwen2.5-3B-Instruct-4bit",
  "gemma2:2b": "mlx-community/gemma-2-2b-it-4bit"
}
```

You can also pass HuggingFace paths directly in API calls — any model name containing `/` is treated as an HF repo ID.

## Usage

### Pull and chat

```bash
# Pull a model (downloads from HuggingFace)
curl http://localhost:11434/api/pull -d '{"model": "llama3.2:latest"}'

# Generate a completion (non-streaming)
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.2:latest",
  "prompt": "Why is the sky blue?",
  "stream": false
}'

# Chat (streaming by default)
curl http://localhost:11434/api/chat -d '{
  "model": "llama3.2:latest",
  "messages": [{"role": "user", "content": "Hello!"}]
}'
```

### OpenAI-compatible API

The server also exposes OpenAI-format endpoints at `/v1/`, so you can point any OpenAI SDK client at it:

```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:latest",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused")
response = client.chat.completions.create(
    model="llama3.2:latest",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

### Use with the Ollama Python library

```python
import ollama

client = ollama.Client(host="http://localhost:11434")
response = client.chat(
    model="llama3.2:latest",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response["message"]["content"])
```

## Vision-Language Models

applerum supports vision-language models (VLMs) that can process images alongside text. VLMs are automatically detected and loaded using mlx-vlm.

### Using a VLM

```bash
# Chat with an image (base64-encoded in message)
curl http://localhost:11434/api/chat -d '{
  "model": "llava:1.5-7b",
  "messages": [{
    "role": "user",
    "content": "What is in this image?",
    "images": ["iVBOR..."]
  }]
}'
```

Note: images should be raw base64 without a `data:image/...;base64,` prefix.

### VLM Model Configuration

Add VLM mappings to `~/.applerum/models.json`:

```json
{
  "llava:1.5-7b": "mlx-community/llava-1.5-7b-4bit"
}
```

VLMs are automatically detected by inspecting `config.json` for vision-related keys (`vision_config`, `vision_tower`, `vision_model`, `mm_vision_tower`, etc.) and loaded via mlx-vlm instead of mlx-lm. Beyond LLaVA, this covers current mlx-vlm architectures such as Gemma 4 (which also supports tools alongside images) and Qwen-VL. One exception: hybrid Qwen 3.5 text towers whose `text_config.layer_types` include `linear_attention` are routed through mlx-lm — the mlx-vlm path crashes with a Metal stream error on that architecture.

## Image Generation

applerum serves text-to-image on the OpenAI-compatible `/v1/images/generations`
endpoint via mflux (requires the `image` extra). Supported models are
**Qwen-Image-2.1** (`Qwen/Qwen-Image-2.1`, 7.1B DiT + Qwen3-VL text encoder) and
**Qwen-Image** (`Qwen/Qwen-Image-2512`, 20B MMDiT).

Image models are never auto-detected — declare them in `~/.applerum/models.json`
with `"type": "image"`; the `hf_path` must be the exact repo id. Like every other
model, the weights are stored in `APPLERUM_MODELS_DIR` (default `~/.applerum/models`):
`applerum models pull qwen-image:2.1` (or `/api/pull`) downloads them ahead of time,
otherwise the first request downloads them. They show up in `/api/tags` with
`family: "image"`. `image_quantize` (3/4/5/6/8) quantizes the diffusion
transformer on load (the text encoder stays bf16):

```json
{
  "qwen-image:2.1": { "type": "image", "hf_path": "Qwen/Qwen-Image-2.1", "image_quantize": 8 },
  "qwen-image:20b": { "type": "image", "hf_path": "Qwen/Qwen-Image-2512", "image_quantize": 4 }
}
```

```bash
curl http://localhost:11434/v1/images/generations -d '{
  "model": "qwen-image:2.1",
  "prompt": "a lighthouse on a cliff at dusk, oil painting",
  "size": "1024x1024"
}' | jq -r '.data[0].b64_json' | base64 -d > out.png
```

Request fields: `prompt` (max `APPLERUM_IMAGE_MAX_PROMPT_CHARS`, default 8192), `size` (`WxH`, multiples of 16, max
`APPLERUM_IMAGE_MAX_DIMENSION`), `output_format` (`png`/`jpeg`/`webp`), plus the
applerum extensions `seed`, `steps`, `guidance` and `negative_prompt` (unset
`steps`/`guidance` use each model's defaults: 40 / 1.0 for Qwen-Image-2.1,
4 / 4.0 for Qwen-Image). `negative_prompt` only takes effect with classifier-free
guidance, i.e. `guidance` > 1 — Qwen-Image-2.1's default of 1.0 ignores it, so
pass e.g. `"guidance": 4.0` alongside it. Only `n: 1` and `response_format: "b64_json"` are
supported; the response echoes the `seed` used. Closing the connection cancels
the generation at the next diffusion step.

Image models take a `APPLERUM_MAX_LOADED_MODELS` slot like any other model (expect
~20–25 GB resident for Qwen-Image-2.1 at `image_quantize: 8`), and a
high-step 1024px generation holds the inference lock for minutes. Requests
queued behind it give up after `APPLERUM_INFERENCE_QUEUE_TIMEOUT` (default 300 s);
raise it, or set a per-model `inference_queue_timeout`, if that bites.

## API Endpoints

### Ollama API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Health check — returns `"Ollama is running"` |
| `/api/version` | GET | Server version |
| `/api/tags` | GET | List available models |
| `/api/ps` | GET | List currently loaded models |
| `/api/generate` | POST | Text completion (streaming/non-streaming) |
| `/api/chat` | POST | Chat completion (streaming/non-streaming) |
| `/api/show` | POST | Model details and metadata |
| `/api/pull` | POST | Download a model from HuggingFace |
| `/api/copy` | POST | Create a model alias |
| `/api/create` | POST | Create model from Modelfile |
| `/api/delete` | DELETE | Delete a local model |
| `/api/embed` | POST | Generate embeddings |
| `/api/embeddings` | POST | Generate embeddings (legacy format) |
| `/api/blobs/:digest` | HEAD/POST | Check or upload blobs |

### OpenAI-compatible API

| Endpoint | Method | Description |
|---|---|---|
| `/v1/chat/completions` | POST | Chat completion (SSE streaming supported) |
| `/v1/completions` | POST | Text completion |
| `/v1/responses` | POST | Responses API (SSE streaming supported) |
| `/v1/responses/:id` | GET/DELETE | Retrieve or delete a stored response |
| `/v1/models` | GET | List models |
| `/v1/embeddings` | POST | Generate embeddings |
| `/v1/rerank` | POST | Rerank documents against a query (cross-encoder) |
| `/v1/audio/transcriptions` | POST | Speech-to-text (Whisper) |
| `/v1/audio/speech` | POST | Text-to-speech (Kokoro) |
| `/v1/images/generations` | POST | Text-to-image (mflux Qwen-Image; `image` extra) |

### Anthropic Messages API

| Endpoint | Method | Description |
|---|---|---|
| `/v1/messages` | POST | Anthropic Messages API (SSE streaming supported) |
| `/v1/messages/count_tokens` | POST | Count tokens for a messages request |

This endpoint allows using the server as a backend for tools that speak the Anthropic API, such as Claude Code. It supports thinking blocks, tool use, streaming, and prompt caching (KV cache reuse across requests).

### Observability

| Endpoint | Method | Description |
|---|---|---|
| `/metrics` | GET | Prometheus metrics (request counts, token throughput, latency) |

## Configuration

All settings can be overridden with `APPLERUM_`-prefixed environment variables or a `.env` file in the project root:

| Variable | Default | Description |
|---|---|---|
| `APPLERUM_HOST` | `127.0.0.1` | Bind address (loopback by default; set `0.0.0.0` to expose on the LAN — see below) |
| `APPLERUM_PORT` | `11434` | Port |
| `APPLERUM_MODELS_DIR` | `~/.applerum/models` | Where downloaded models are stored |
| `APPLERUM_MODELS_CONFIG` | `~/.applerum/models.json` | Path to model mapping file |
| `APPLERUM_DEFAULT_KEEP_ALIVE` | `5m` | How long idle models stay loaded (`0` = unload immediately, `-1` = never unload) |
| `APPLERUM_MAX_LOADED_MODELS` | `1` | Max models loaded concurrently (LRU eviction when exceeded) |
| `APPLERUM_MEMORY_LIMIT_FRACTION` | `0.75` | Max fraction of system RAM for Metal GPU memory (0–1). Models exceeding this are rejected to prevent OOM crashes |
| `APPLERUM_MODEL_LOAD_TIMEOUT` | `None` | Timeout in seconds for model loading (no timeout by default) |
| `APPLERUM_LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `APPLERUM_PROMPT_CACHE` | `true` | Enable KV cache reuse across requests for faster inference |
| `APPLERUM_PROMPT_CACHE_MAX_TOKENS` | `32768` | Invalidate the KV cache after a conversation exceeds this many tokens. Use a very large value to effectively disable |
| `APPLERUM_MAX_TOKENS_LIMIT` | `131072` | Maximum tokens allowed per request |
| `APPLERUM_CORS_ORIGINS` | `http://localhost:*`, `http://127.0.0.1:*` | Allowed CORS origins |
| `APPLERUM_SPECULATIVE` | `false` | Enable speculative decoding with a draft model (also `--speculative` on `applerum serve`) |
| `APPLERUM_SPECULATIVE_DRAFT_MODEL` | `None` | HuggingFace path of the draft model (also `--speculative-draft-model`) |
| `APPLERUM_SPECULATIVE_TOKENS` | `4` | Candidate tokens generated per verification step (also `--speculative-tokens`) |
| `APPLERUM_SPECULATIVE_CACHE_SLOTS` | `2` | Cross-request KV snapshots kept per model so each agent turn prefills only the new suffix (`classic`/`pld` only). `0` disables (fresh prefill every turn). Each slot is a full target (+draft) KV snapshot — keep small. Hybrid models also keep one system-prompt snapshot outside these slots. |
| `APPLERUM_KV_CACHE_QUANT` | `None` | KV cache quantization: `turboquant:4` (~3.9x), `turboquant:2` (~7.5x), `spectral:4` (~5.9x), `spectral:2`, `spectral-qa:{2,4}` (attention-aware calibration), `shard:{2,4,8}` (asymmetric K/V + sink/window), or `kvarn:k4v2` / `kvarn:{2,4}` (variance-normalized, per-K/V bits) (also `--kv-cache-quant`) |
| `APPLERUM_KV_EVICTION` | `None` | StreamingLLM sink+window KV eviction `'<sink>:<window>'` (e.g. `4:512`, #505): pure full-attention models keep the first `sink` attention-sink tokens plus a rotating `window` and drop the middle, bounding KV memory and letting the server serve prompts past the nominal context window. Applies to the single-instance non-batched text paths (#755): requests that keep plain decoding get the bounded cache — including a speculative model's grammar/media requests, where speculation is disabled for that request — while requests that speculate, distributed and VLM models, and hybrid/SWA layouts keep the default unbounded cache. KV quant takes precedence when both are set (also per-model `kv_eviction` in models.json) |

### Flash inference settings

Primary user-facing knobs (most users only need `APPLERUM_FLASH`):

| Variable | Default | Description |
|---|---|---|
| `APPLERUM_FLASH` | `false` | Enable LLM in a Flash inference (also `--flash` on `applerum serve`) |
| `APPLERUM_FLASH_SPARSITY_THRESHOLD` | `0.5` | Activation sparsity threshold (0-1] |
| `APPLERUM_FLASH_MIN_ACTIVE_NEURONS` | `128` | Minimum active neurons per layer |
| `APPLERUM_FLASH_MAX_ACTIVE_NEURONS` | *(unset)* | Cap on active neurons per layer |
| `APPLERUM_FLASH_MEMORY_BUDGET_FRACTION` | *(unset)* | Fraction of system RAM Flash may use for its neuron cache |

Advanced tuning (rarely needed; left under the experimental prefix):

| Variable | Default | Description |
|---|---|---|
| `APPLERUM_EXPERIMENTAL_FLASH_WINDOW_SIZE` | `5` | Rolling-window steps used by the active-neuron policy |
| `APPLERUM_EXPERIMENTAL_FLASH_IO_THREADS` | `32` | I/O threads for SSD weight loading |
| `APPLERUM_EXPERIMENTAL_FLASH_CACHE_BUDGET_NEURONS` | `1024` | Budget for cached neurons in memory |
| `APPLERUM_EXPERIMENTAL_FLASH_BYPASS_OS_CACHE` | `false` | `O_DIRECT`/`F_NOCACHE` reads (skip page cache) |
| `APPLERUM_EXPERIMENTAL_FLASH_PREALLOCATED_BUFFER` | `false` | Use a single preallocated read buffer per worker |
| `APPLERUM_FLASH_SPECULATIVE` | `false` | Enable speculative decoding with draft model (requires Flash) |
| `APPLERUM_FLASH_SPECULATIVE_DRAFT_MODEL` | `None` | Draft model name or HuggingFace path |
| `APPLERUM_FLASH_SPECULATIVE_TOKENS` | `4` | Candidate tokens per speculative step |
| `APPLERUM_FLASH_PREFETCH` | `false` | Enable speculative neuron prefetching |

### Flash-MoE settings

| Variable | Default | Description |
|---|---|---|
| `APPLERUM_FLASH_MOE` | `false` | Enable Flash-MoE expert offloading for MoE models |
| `APPLERUM_FLASH_MOE_CACHE_BUDGET_EXPERTS` | `48` | Experts cached per layer (LRU eviction) |
| `APPLERUM_FLASH_MOE_IO_THREADS` | `32` | I/O threads for expert loading |

The legacy names `APPLERUM_EXPERIMENTAL_FLASH_MOE*` are no longer honored — the server emits a warning and ignores them. Use the `APPLERUM_FLASH_MOE*` names above.

### Distributed inference settings (experimental)

| Variable | Default | Description |
|---|---|---|
| `APPLERUM_DISTRIBUTED` | `false` | Enable distributed inference |
| `APPLERUM_DISTRIBUTED_HOSTFILE` | `~/.applerum/hostfile.json` | Path to hostfile with hosts and model |
| `APPLERUM_DISTRIBUTED_BACKEND` | `ring` | MLX distributed backend (tensor parallelism only; `pipeline` strategy removed) |
| `APPLERUM_DISTRIBUTED_PORT` | `32323` | Base port for ring backend (increments per rank) |
| `APPLERUM_DISTRIBUTED_SIDEBAND_PORT` | `32400` | TCP port for coordinator↔worker sideband |
| `APPLERUM_DISTRIBUTED_SECRET` | *(empty)* | Shared secret for worker authentication |
| `APPLERUM_DISTRIBUTED_REMOTE_WORKING_DIR` | *(empty)* | Working directory on remote workers |
| `APPLERUM_DISTRIBUTED_REMOTE_PYTHON` | `python` | Python command on remote workers |

## Speculative Decoding

Speculative decoding pairs a small *draft* model with a larger *target* model: the draft proposes several tokens autoregressively, and the target verifies them in a single forward pass. When most drafts are accepted you get multiple tokens per target step, which lowers latency. Verification is performed with greedy argmax against the target's logits — so for `temperature=0` requests the output is bit-identical to plain greedy decoding. With `temperature > 0`, output quality is preserved but the token stream is no longer drawn from the target's sampled distribution, so individual completions can differ from a non-speculative run with the same seed.

```bash
APPLERUM_SPECULATIVE=true \
APPLERUM_SPECULATIVE_DRAFT_MODEL=mlx-community/Qwen3-0.6B-4bit \
applerum serve
```

Or, equivalently, with CLI flags:

```bash
applerum serve \
  --speculative \
  --speculative-draft-model mlx-community/Qwen3-0.6B-4bit \
  --speculative-tokens 4
```

You can also pin per-model defaults in `~/.applerum/models.json`:

```json
{
  "mlx-community/Qwen3.5-27B-4bit:latest": {
    "hf_path": "mlx-community/Qwen3.5-27B-4bit",
    "speculative": true,
    "speculative_draft_model": "mlx-community/Qwen3.5-0.8B-MLX-4bit",
    "speculative_tokens": 4
  }
}
```

### Picking a draft model

- Use the same model family — vocabulary mismatches are rejected at load.
- Smaller is better for latency *if* the draft tracks the target's distribution. A 0.5–1B draft for a 7–32B target is a good starting point.
- Quantization matters less for the draft than for the target — pick whatever fits comfortably alongside the target in memory.

### Expected speedup

Real-world speedup typically lands between **1.4x and 2x** on Apple Silicon for code/chat workloads, dropping toward **1x** on highly creative or out-of-distribution prompts where the draft is frequently rejected. The token budget (`--speculative-tokens`, default 4) trades draft work for verification savings — try 4–8 for routine workloads, lower if your prompts are noisy.

### When not to use it

- The target is already small (under ~3B). The draft+target overhead can dominate.
- You're memory-constrained: both models stay resident, including their KV caches.
- Prompts are highly stochastic / high-temperature — acceptance drops and overhead dominates.
- You're using vision-language models that don't expose `.language_model` (most VLMs work, but a few do not).

### Migration from `APPLERUM_EXPERIMENTAL_SPECULATIVE_*`

The settings have been promoted out of `experimental`. The new env vars are `APPLERUM_SPECULATIVE`, `APPLERUM_SPECULATIVE_DRAFT_MODEL`, and `APPLERUM_SPECULATIVE_TOKENS`. The legacy `APPLERUM_EXPERIMENTAL_SPECULATIVE*` names are still honoured for one release: their values are forwarded to the new settings (the new names win when both are set) and a deprecation warning is logged at startup. Per-model `models.json` entries that previously placed these keys under `"experimental": {...}` now go at the top level — loading an old config raises a clear migration error pointing at the new location.

**Important — also rename the keys in your `.env`.** pydantic-settings reads the project's `.env` file to populate `Settings`; if your `.env` still has the old `APPLERUM_EXPERIMENTAL_SPECULATIVE*` names, the deprecation banner and per-field forwarder honour them too. Rename the keys in `.env` to the new names; the legacy names are scanned and forwarded for one release only.

**Important — `.env` opt-outs during the deprecation window.** The legacy env-var forwarder cannot distinguish "field was never set" from "field was explicitly written to its schema default in `.env`" (e.g. `APPLERUM_SPECULATIVE=false`). If you have an explicit-default `.env` opt-out **and** the old `APPLERUM_EXPERIMENTAL_SPECULATIVE*` still set in your shell, the legacy value will silently overwrite the `.env` value — and speculative will be re-enabled despite your `.env` saying otherwise. Two ways to avoid this surprise:

- Remove the legacy `APPLERUM_EXPERIMENTAL_SPECULATIVE*` exports from your shell profile before upgrading.
- Watch the startup logs for `Forwarding legacy …` warnings — they fire per-field whenever the forwarder applies a value, so you can spot an unwanted override immediately.

**Behaviour change — Settings now validate on assignment.** As part of this change, `Settings` runs Pydantic validators on every programmatic field assignment (not just the speculative ones). Code that previously did `settings.port = 0` to test error handling will now raise `ValidationError` instead of silently accepting the bad value. This is intentional — invalid settings should never be reachable — but it is a behaviour change for anyone who was monkey-patching settings in tests or tools.

## LLM in a Flash

Run models larger than available GPU memory by keeping only active neurons in RAM and loading the rest from SSD on demand. The primary user-facing knobs (`APPLERUM_FLASH*`) are stable; only advanced tuning (speculative-prefetch, window size, I/O thread count, etc.) remains under the `APPLERUM_EXPERIMENTAL_*` prefix.

### Setup

```bash
# 1. Prepare the model (one-time). Takes 15-30 min on an M-series Mac;
#    produces a `flash/` directory next to the model with bundled
#    weights and trained sparsity predictors. Disk usage is roughly the
#    same as the model itself (you keep both the original safetensors
#    and the bundled .flashweights — the original still hosts attention
#    weights at load time).
applerum flash prepare mlx-community/Qwen2.5-32B-Instruct-4bit

# 2. Check preparation status
applerum flash info mlx-community/Qwen2.5-32B-Instruct-4bit

# 3. Start with flash enabled
applerum serve --flash
# (or: APPLERUM_FLASH=true applerum serve)
```

### Supported architectures

Flash dense (sparse FFN with SSD-backed neurons) is validated on Qwen3-family text models today (`Qwen3`, `Qwen3-Coder`, and the hybrid linear-attention variants `Qwen3.5` / `Qwen3-Coder-Next` text towers). Architectures with non-standard FFN shapes (gated MoE, vision encoders, hybrid Mamba blocks) may need adapter work. For Mixture-of-Experts targets use Flash-MoE instead — it routes through a separate code path (`APPLERUM_FLASH_MOE=true`).

### Tuning the sparsity threshold

`APPLERUM_FLASH_SPARSITY_THRESHOLD` (default `0.5`) controls how aggressively neurons are pruned per step. Lower values keep more neurons resident (faster, more RAM), higher values load fewer (slower, less RAM). The trained sparsity predictor outputs a per-neuron activation score; only the top-K above this threshold are loaded for the current token. `APPLERUM_FLASH_MIN_ACTIVE_NEURONS` and `APPLERUM_FLASH_MAX_ACTIVE_NEURONS` clamp the floor and ceiling so that even a very confident predictor cannot starve a layer or thrash the SSD.

### Speculative decoding

Combine flash with a small draft model for faster token generation:

```bash
APPLERUM_FLASH=true \
APPLERUM_FLASH_SPECULATIVE=true \
APPLERUM_FLASH_SPECULATIVE_DRAFT_MODEL=mlx-community/Qwen2.5-0.5B-Instruct-4bit \
applerum serve
```

Or with CLI flags:

```bash
applerum serve \
  --flash \
  --flash-speculative \
  --flash-speculative-draft-model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --flash-speculative-tokens 4
```

You can also pin per-model defaults in `~/.applerum/models.json`:

```json
{
  "mlx-community/Qwen2.5-32B-Instruct-4bit:latest": {
    "hf_path": "mlx-community/Qwen2.5-32B-Instruct-4bit",
    "flash_speculative": true,
    "flash_speculative_draft_model": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "flash_speculative_tokens": 4
  }
}
```

The draft model generates candidate tokens in-memory, then the flash model verifies them in one pass — producing multiple tokens per SSD read.

### Neuron prefetching

Prefetching predicts and pre-loads neuron weights from SSD before they are needed, hiding I/O latency during Flash inference. It is gated on `APPLERUM_FLASH_PREFETCH=true` (or `--flash-prefetch` on `applerum serve`) and provides two complementary paths:

| Configuration | Prefetch path(s) active | How it works |
|---|---|---|
| Flash, no speculative | Path A — cross-layer only | While layer L computes, predicts layer L+1's active neurons and starts background SSD reads |
| Flash + speculative | Path A + Path B — both | Path A fires continuously; during draft generation, draft hidden states are used to prefetch all target layers before verification begins |
| Dense, no speculative | — (no Flash, no prefetch) | Standard in-memory inference; prefetch is a Flash-only feature |
| Dense + speculative | — (no Flash, no prefetch) | Standard speculative decoding without SSD neuron prefetch |

`LookaheadBank` opt-in: when `APPLERUM_FLASH_PREFETCH=true` is set during `applerum flash prepare`, dedicated cross-layer predictors are trained for Path A (otherwise falls back to reusing the layer L+1 sparsity predictor).

The four prefetch tuning knobs remain under the experimental prefix:

| Variable | Default | Description |
|---|---|---|
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_CONFIDENCE_THRESHOLD` | `0.3` | Minimum predictor confidence for prefetching |
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_MIN_NEURONS` | `64` | Minimum neurons per prefetch batch |
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_MAX_NEURONS` | *(unset)* | Maximum neurons per prefetch batch |
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_IO_THREADS` | `16` | I/O threads for prefetch loading |

### Migration from `APPLERUM_EXPERIMENTAL_FLASH_*`

Flash inference's primary knobs have been promoted out of `experimental`. Rename:

| Old | New |
|---|---|
| `APPLERUM_EXPERIMENTAL_FLASH` | `APPLERUM_FLASH` |
| `APPLERUM_EXPERIMENTAL_FLASH_SPARSITY_THRESHOLD` | `APPLERUM_FLASH_SPARSITY_THRESHOLD` |
| `APPLERUM_EXPERIMENTAL_FLASH_MIN_ACTIVE_NEURONS` | `APPLERUM_FLASH_MIN_ACTIVE_NEURONS` |
| `APPLERUM_EXPERIMENTAL_FLASH_MAX_ACTIVE_NEURONS` | `APPLERUM_FLASH_MAX_ACTIVE_NEURONS` |
| `APPLERUM_EXPERIMENTAL_FLASH_MEMORY_BUDGET_FRACTION` | `APPLERUM_FLASH_MEMORY_BUDGET_FRACTION` |
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH` | `APPLERUM_FLASH_PREFETCH` |
| `APPLERUM_EXPERIMENTAL_FLASH_SPECULATIVE` | `APPLERUM_FLASH_SPECULATIVE` |
| `APPLERUM_EXPERIMENTAL_FLASH_SPECULATIVE_DRAFT_MODEL` | `APPLERUM_FLASH_SPECULATIVE_DRAFT_MODEL` |
| `APPLERUM_EXPERIMENTAL_FLASH_SPECULATIVE_TOKENS` | `APPLERUM_FLASH_SPECULATIVE_TOKENS` |

The legacy names for all nine fields above are **no longer honored** — the server emits a warning and ignores them. Use the new `APPLERUM_FLASH*` names listed in the table above. Per-model `models.json` entries that previously placed these keys under `"experimental": {...}` now go at the top level — loading an old config raises a clear migration error pointing at the new location. Only the advanced tuning fields (`APPLERUM_EXPERIMENTAL_FLASH_WINDOW_SIZE`, `..._IO_THREADS`, `..._CACHE_BUDGET_NEURONS`, `..._BYPASS_OS_CACHE`, `..._PREALLOCATED_BUFFER`, `..._PREFETCH_CONFIDENCE_THRESHOLD`, `..._PREFETCH_MIN_NEURONS`, `..._PREFETCH_MAX_NEURONS`, `..._PREFETCH_IO_THREADS`) remain under the experimental prefix. The Flash-MoE primary knobs were promoted too — use `APPLERUM_FLASH_MOE*` (see above); their legacy `APPLERUM_EXPERIMENTAL_FLASH_MOE*` names are no longer honored.

### Flash-MoE

For Mixture-of-Experts models (DeepSeek-V3, Kimi-K2.5, Qwen3-MoE incl. Qwen3-235B-A22B, Qwen3-Next MoE, MiniMax, gpt-oss), Flash-MoE keeps only the router in RAM and loads routed experts from SSD on demand:

```bash
APPLERUM_FLASH_MOE=true applerum serve
```

### TurboQuant KV cache

Compress the KV cache ~4-8x using TurboQuant quantization, enabling longer context windows. Add to your `.env` file:

```bash
# 4-bit (~3.9x compression)
APPLERUM_KV_CACHE_QUANT=turboquant:4

# 2-bit (~7.5x compression, lower quality)
APPLERUM_KV_CACHE_QUANT=turboquant:2
```

**SpectralQuant** improves on TurboQuant with data-driven eigenvector rotations and non-uniform bit allocation (~19% better compression, +2.6pp cosine similarity). Requires one-time calibration:

```bash
# Calibrate the model (one-time)
applerum spectral prepare <model>

# Use spectral quant
APPLERUM_KV_CACHE_QUANT=spectral:4
```

**Attention-aware SpectralQuant** (`spectral-qa`, issue #749, after NOVA-KV) calibrates the key side to minimize error in the attention products q·k instead of key reconstruction error: calibration also captures each layer's query statistics, and the key basis and bit split are chosen to spend bits where queries look (falling back to the plain spectral calibration per layer when nothing beats it). Same runtime codec and memory footprint as `spectral`; it reads its own `spectral_qa/` calibration, so both can coexist for A/B runs (`applerum bench` has `spectral-qa-{2,4}` scenarios). On Qwen3-0.6B / 4B it cuts held-out attention-logit error to ~0.35x at 2 bits and ~0.8–0.9x at 4 bits; on Qwen3-4B `spectral-qa:2` stays coherent where `spectral:2` does not.

```bash
applerum spectral prepare <model> --objective attention --avg-bits 2
APPLERUM_KV_CACHE_QUANT=spectral-qa:2
```

**Shard** (issue #377, ref [krish1905/shard](https://github.com/krish1905/shard)) treats K and V asymmetrically: keys are de-RoPE'd into a per-head PCA basis with rank truncation, values get a Hadamard rotation + product vector quantization, and the first 4 (sink) + last 64 (window) tokens stay uncompressed. The compressed middle is dequantized on read, so this is a memory-capacity win (longer context in the same RAM), not a speed win. Requires one-time calibration:

```bash
# Calibrate the model (one-time)
applerum shard prepare <model>

# Use shard quant (2, 4, or 8 bits)
APPLERUM_KV_CACHE_QUANT=shard:4
```

**KVarN** (issue #748, modeled on Huawei CSL's KVarN) applies a randomized Hadamard rotation, normalizes each tile to zero mean / unit variance before Lloyd-Max quantization, and stores a per-tile scale chosen so each token's magnitude survives quantization exactly. Keys and values take independent widths. No calibration:

```bash
# 4-bit keys, 2-bit values (~4.6x at head_dim 128): near 4-bit quality
APPLERUM_KV_CACHE_QUANT=kvarn:k4v2

# Symmetric: kvarn:4 (~3.6x) or kvarn:2 (~6.4x)
APPLERUM_KV_CACHE_QUANT=kvarn:2
```

Note: TurboQuant, SpectralQuant, Shard, and KVarN are incompatible with disk cache offload.

## Distributed Inference (Experimental)

> **Tensor parallelism only.** Distributed inference uses tensor (all-reduce) parallelism exclusively. The `pipeline` strategy was removed in this release. All ranks load the full model and each rank owns a slice of the attention/MLP weight tensors; `all_sum` synchronizes partial results across ranks.

Run models across multiple Apple Silicon machines connected via network (Thunderbolt recommended for best performance). This lets you run models that don't fit on a single machine — e.g. a 72B model split across two 64GB Mac Minis.

### Setup

1. **Both machines** need applerum installed and the same model downloaded:
   ```bash
   cd ~/Documents/applerum_distributed
   git clone <repo-url> . && uv sync --no-editable
   ```

2. **Passwordless SSH** from the coordinator to all workers:
   ```bash
   ssh-copy-id user@worker-ip
   ssh-keyscan -H worker-ip >> ~/.ssh/known_hosts
   ```

3. **Create a hostfile** on the coordinator at `~/.applerum/hostfile.json`:
   ```json
   {
     "hosts": ["10.0.1.1", "10.0.1.2"],
     "model": "mlx-community/Qwen2.5-32B-Instruct-4bit"
   }
   ```
   The first host is the coordinator (rank 0). All hosts must be reachable via SSH.

4. **Configure** the coordinator with a `.env` file or environment variables:
   ```bash
   APPLERUM_DISTRIBUTED=true
   APPLERUM_DISTRIBUTED_HOSTFILE=~/.applerum/hostfile.json
   APPLERUM_DISTRIBUTED_BACKEND=ring
   APPLERUM_DISTRIBUTED_PORT=32323
   APPLERUM_DISTRIBUTED_SIDEBAND_PORT=32400
   APPLERUM_DISTRIBUTED_REMOTE_WORKING_DIR=~/Documents/applerum_distributed
   APPLERUM_DISTRIBUTED_REMOTE_PYTHON=.venv/bin/python
   APPLERUM_HOST=0.0.0.0
   ```

5. **Start the server** on the coordinator only — workers are launched automatically via SSH:
   ```bash
   .venv/bin/python -m applerum serve
   ```

6. **Send requests** using the model from the hostfile:
   ```bash
   curl http://coordinator-ip:11434/api/chat -d '{
     "model": "mlx-community/Qwen2.5-32B-Instruct-4bit",
     "messages": [{"role": "user", "content": "Hello!"}],
     "stream": false
   }'
   ```

### How it works

- The coordinator generates an MLX ring hostfile from the hosts list and launches workers on remote machines via SSH
- MLX's ring distributed backend (`mx.distributed.init`) connects all ranks
- A sideband TCP channel (separate from the ring) broadcasts inference parameters to workers
- On each request, the coordinator broadcasts prompt/params, both ranks run `stream_generate` in lockstep, and `all_sum` operations synchronize partial results
- Only the coordinator returns results; worker output is discarded

### Combining with Flash inference

Flash and distributed can be used together for dense (non-MoE) models. Attention is distributed across ranks while each rank loads active MLP neurons from its local SSD. Each machine must independently run `applerum flash prepare <model>`. Enable with `APPLERUM_FLASH=true` alongside distributed settings. See [DISTRIBUTED.md](DISTRIBUTED.md) for details.

### Limitations

- The requested model must match the model in the hostfile (workers pre-load it at startup)
- VLM (vision) models are not supported in distributed mode
- If the coordinator crashes mid-inference, workers hang indefinitely (MLX has no timeout on collective operations) — the atexit handler kills worker processes
- Distributed adds per-token latency from network synchronization — it's slower than single-machine for models that fit in memory, but enables models that otherwise wouldn't run at all

## How It Works

Instead of GGUF models and llama.cpp, this server uses [mlx-lm](https://github.com/ml-explore/mlx-examples/tree/main/llms/mlx_lm) to run inference directly on Apple Silicon's GPU via the Metal framework. Models are downloaded from HuggingFace Hub in MLX safetensor format.

The server translates Ollama API requests into `mlx_lm.generate()` / `mlx_lm.stream_generate()` calls, with a sync-to-async streaming bridge so the FastAPI event loop stays responsive during generation.

Key internals:
- **Model Manager** — loads/unloads models with configurable keep-alive TTLs and LRU eviction
- **Registry** — resolves Ollama model names to HuggingFace paths via `models.json`
- **Streaming Bridge** — runs `mlx_lm.stream_generate()` in a thread, feeds tokens through an `asyncio.Queue`
- **Chat Templates** — uses each model's built-in `tokenizer.apply_chat_template()` for correct prompt formatting
- **Prompt Caching** — reuses KV cache across requests when the prompt shares a common prefix, reducing time-to-first-token. Works with both text models (mlx-lm) and vision models (mlx-vlm)

## Troubleshooting

### "Model not found" errors

When you see `Model 'X' not found`, the model name isn't recognized. Fix it by:

1. **Add a mapping** to `~/.applerum/models.json`:
   ```json
   {
     "my-model:latest": "mlx-community/Model-Repo-Name"
   }
   ```

2. **Use a HuggingFace path directly** in API calls:
   ```bash
   curl http://localhost:11434/api/generate -d '{
     "model": "mlx-community/Qwen2.5-3B-Instruct-4bit",
     "prompt": "Hello"
   }'
   ```

### Metal GPU crashes / out of memory

If a model is too large for your system, applerum will reject it at load time with a clear error message (HTTP 507) instead of crashing. The server checks Metal GPU memory usage after loading and compares it against `APPLERUM_MEMORY_LIMIT_FRACTION` (default: 75% of system RAM).

If you still experience crashes or want to adjust the threshold:

1. **Use a smaller model** — try 4-bit quantized models instead of 8-bit or 16-bit
2. **Increase the limit** — set `APPLERUM_MEMORY_LIMIT_FRACTION=0.85` if you have headroom
3. **Free memory** — close other GPU-heavy apps (video editors, 3D apps)
4. **Check logs** — if running as a service, view `~/.applerum/applerum.log`

### Model won't unload / memory pressure

Models stay loaded based on `APPLERUM_DEFAULT_KEEP_ALIVE`:

- `5m` (default) — unload after 5 minutes idle
- `0` — unload immediately after use
- `-1` — never unload

To force unload a model:
```bash
curl -X POST http://localhost:11434/api/unload -d '{"model": "llama3.2:latest"}'
```

To see loaded models:
```bash
curl http://localhost:11434/api/ps
```

The `active_refs` field shows how many requests are currently using each model. Models with `active_refs > 0` cannot be unloaded until requests complete.

### Context window limits

If responses get cut off or you see context-related errors:

1. **Shorten your prompt** — remove old messages from the conversation
2. **Use a model with larger context** — some models support 32K+ tokens
3. **Check model documentation** — verify the model's actual context limit

### Tool calling not working

Tool calling requires:
1. A model with tool calling capability (Qwen 2.5, Llama 3.1+, Mistral Nemo)
2. Tools passed in the request
3. A chat template that supports tools

If the template doesn't support tools, applerum falls back to injecting tool descriptions into the system message.

## Model Compatibility

| Model Family | Chat | Tools | Thinking | Vision |
|---|---|---|---|---|
| Qwen 2.5 | ✓ | ✓ | ✗ | ✗ |
| Qwen 3 / 3.5 / 3.6 | ✓ | ✓ | ✓ | ✓ (3.5 VLM) |
| Llama 3.1/3.2 | ✓ | ✓ | ✗ | ✗ |
| Mistral / Nemo | ✓ | ✓ | ✗ | ✗ |
| DeepSeek (V3 / V3.2) | ✓ | ✓ | ✗ | ✗ |
| GLM-4.5 / 4.6 | ✓ | ✓ | ✗ | ✗ |
| MiniMax | ✓ | ✓ | ✗ | ✗ |
| gpt-oss (Harmony) | ✓ | ✓ | ✓ | ✗ |
| Gemma 2 / 3 | ✓ | ✗ | ✗ | ✗ |
| Gemma 4 | ✓ | ✓ | ✓ | ✓ |
| Step-3.5 | ✓ | ✓ | ✗ | ✗ |
| Phi 3 | ✓ | ✗ | ✗ | ✗ |
| LLaVA / other mlx-vlm VLMs | ✓ | ✗ | ✗ | ✓ |

Notes:
- **Tools** cover the native tool-call formats parsed by `engine/tool_parser.py` — Qwen `<tool_call>`/XML, Mistral `[TOOL_CALLS]`, Llama `<|python_tag|>`, DeepSeek block, MiniMax `<invoke>`, GLM `<arg_key>/<arg_value>`, gpt-oss Harmony `commentary` channel, and Gemma 4 — plus a bare-JSON fallback. Whether a given checkpoint emits them still depends on its chat template.
- **Thinking** is exposed for templates with a `<think>` channel (Qwen 3+), the gpt-oss Harmony `analysis` channel, and Gemma 4's `<|channel>thought` state machine.
- **Vision** is auto-detected from `config.json` (`vision_config`, `vision_tower`, …) and routed through mlx-vlm. Gemma 4 (VLM + tools + images) and LLaVA are verified end-to-end; other mlx-vlm architectures load through the same path. Qwen 3.5 text towers with `linear_attention` deliberately route through mlx-lm instead (the mlx-vlm path crashes on that hybrid).

Check a model's chat template on HuggingFace to verify feature support.

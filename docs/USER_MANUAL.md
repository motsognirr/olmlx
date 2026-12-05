# applerum User Manual

A comprehensive guide to applerum — an Ollama-compatible API server powered by Apple's MLX framework for fast local inference on Apple Silicon.

## Table of Contents

- [Introduction](#introduction)
- [Requirements & Installation](#requirements--installation)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [Terminal Chat](#terminal-chat)
- [Model Management](#model-management)
- [API Reference](#api-reference)
- [Configuration Reference](#configuration-reference)
- [Server Architecture & Internals](#server-architecture--internals)
- [LLM in a Flash (Experimental)](#llm-in-a-flash-experimental)
- [Distributed Inference (Experimental)](#distributed-inference-experimental)
- [macOS Service Management](#macos-service-management)
- [TurboQuant KV Cache Quantization (Experimental)](#turboquant-kv-cache-quantization-experimental)
  - [KVarN: Variance-Normalized KV Quantization](#kvarn-variance-normalized-kv-quantization)
- [Flash-MoE Expert Offloading](#flash-moe-expert-offloading)
- [Benchmarking](#benchmarking)
- [Troubleshooting](#troubleshooting)
- [Model Compatibility](#model-compatibility)

---

## Introduction

applerum is a drop-in replacement for the Ollama API server, built on Apple's [MLX](https://github.com/ml-explore/mlx) framework. It provides faster inference on Mac M-series hardware while remaining compatible with any tool that speaks the Ollama, OpenAI, or Anthropic REST APIs.

### Key Features

- **Ollama API compatibility** — use existing Ollama clients, libraries, and tools without changes
- **OpenAI API compatibility** — works with the OpenAI Python SDK and any OpenAI-compatible client
- **Anthropic Messages API** — use as a backend for Claude Code and other Anthropic API clients
- **Native Apple Silicon acceleration** — runs inference directly on the Metal GPU via MLX
- **Vision-language models** — process images alongside text with VLM support
- **Reranking** — cross-encoder document reranking via `/v1/rerank`
- **Audio** — speech-to-text (Whisper) and text-to-speech (Kokoro) via `/v1/audio/*`
- **Image generation** — text-to-image (mflux Qwen-Image) via `/v1/images/generations`
- **Interactive terminal chat** — full-featured chat with MCP tool servers and skills
- **Prompt caching** — KV cache reuse across requests for faster time-to-first-token
- **LLM in a Flash** — SSD-based inference for running larger models with limited memory
- **Distributed inference** — split large models across multiple Apple Silicon machines
- **macOS service integration** — auto-start on login via launchd

### Architecture Overview

```
┌─────────────────┐      ┌─────────────────────────────────────┐
│     Clients     │      │           applerum Server              │
│                 │      │                                     │
│ Ollama CLI/SDK ─┼─────→│─→ Ollama API ──┐                   │
│ OpenAI SDK ─────┼─────→│─→ OpenAI API ──┼→ Inference Engine │
│ Claude Code ────┼─────→│─→ Anthropic API┘    ├ Model Mgr   │
│ curl / HTTP ────┼─────→│─→ (any router)      └ Prompt Cache │
└─────────────────┘      └──────────┬──────────────────────────┘
                                    │
                                    ▼
                              MLX Framework
                                    │
                                    ▼
                            Apple Silicon GPU
```

---

## Requirements & Installation

### System Requirements

- **macOS** with Apple Silicon (M1, M2, M3, M4, M5 or later)
- **Python 3.11** or newer
- **[uv](https://docs.astral.sh/uv/)** — fast Python package manager

### Option 1: Global Install (Recommended)

Install applerum as a global tool — no repository clone needed:

```bash
uv tool install git+ssh://git@github.com/motsognirr/applerum.git

# Start the server
applerum
```

### Option 2: From Source

```bash
git clone git@github.com:motsognirr/applerum.git
cd applerum
uv sync --no-editable

# Start the server
uv run applerum
```

### Optional Dependencies

Install the `search` extra for web search support in the chat TUI:

```bash
uv tool install 'git+ssh://git@github.com/motsognirr/applerum.git[search]'
# or from source:
uv sync --no-editable --extra search
```

Other extras:

| Extra | Enables | Carries |
|-------|---------|---------|
| `audio` | `/v1/audio/speech` text-to-speech (Kokoro) | `mlx-audio`, `misaki[en]`, spaCy `en_core_web_sm` (several GB) |
| `voice` | `applerum chat --voice` push-to-talk | everything in `audio`, plus `sounddevice` (PortAudio) |
| `image` | `/v1/images/generations` text-to-image (Qwen-Image via mflux) | `mflux` (+ torch, opencv, matplotlib; ~150–250 MB) |
| `otel` | OpenTelemetry tracing | OTel SDK + OTLP HTTP exporter |

Audio *transcription* (`/v1/audio/transcriptions`, Whisper) is part of the
core install — no extra needed.

### First Run

On first run, applerum creates:

| Path | Purpose |
|------|---------|
| `~/.applerum/` | Configuration directory |
| `~/.applerum/models.json` | Model name-to-HuggingFace mapping (seeded with defaults) |
| `~/.applerum/models/` | Local model storage |

The server starts on `http://localhost:11434` — the same default port as Ollama.

---

## Quick Start

### 1. Start the server

```bash
applerum
```

### 2. Pull a model

```bash
curl http://localhost:11434/api/pull -d '{"model": "llama3.2:latest"}'
```

### 3. Chat with the model

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "llama3.2:latest",
  "messages": [{"role": "user", "content": "Hello!"}],
  "stream": false
}'
```

### Sequence Overview

```
User                applerum               HuggingFace       Apple Silicon GPU
 │                    │                      │                    │
 │─ POST /api/pull ──→│                      │                    │
 │  {model: llama3.2} │── Download weights ─→│                    │
 │                    │←── safetensors ──────│                    │
 │←── {status: ok} ──│                      │                    │
 │                    │                      │                    │
 │─ POST /api/chat ──→│                      │                    │
 │                    │── Load model ────────────────────────────→│
 │                    │── stream_generate ───────────────────────→│
 │                    │←── generated tokens ─────────────────────│
 │←── streaming NDJSON│                      │                    │
```

---

## CLI Reference

applerum provides six command groups. Running `applerum` with no arguments is equivalent to `applerum serve`.

### `applerum serve`

Start the API server.

```bash
applerum              # implicit
applerum serve        # explicit
```

The server binds to `APPLERUM_HOST:APPLERUM_PORT` (default `127.0.0.1:11434` — loopback only; set `APPLERUM_HOST=0.0.0.0` to expose it on the LAN). All configuration is via environment variables or `.env` file (see [Configuration Reference](#configuration-reference)).

### `applerum chat`

Interactive terminal chat with in-process inference — no server needed.

```bash
applerum chat <model> [options]
```

| Argument / Flag | Description | Default |
|---|---|---|
| `<model>` | Model name or HuggingFace path | *(required)* |
| `--system`, `-s` | System prompt | *(none)* |
| `--mcp-config` | Path to MCP configuration file | `~/.applerum/mcp.json` |
| `--no-mcp` | Disable MCP tool servers | *(MCP enabled)* |
| `--no-thinking` | Disable model thinking blocks | *(thinking enabled)* |
| `--max-tokens` | Maximum output tokens per response | `4096` |
| `--max-turns` | Maximum agent loop turns | `25` |
| `--repeat-penalty` | Repetition penalty factor (1.0 = disabled) | `1.1` |
| `--repeat-last-n` | Context window for repetition penalty | `64` |
| `--no-skills` | Disable skill loading | *(skills enabled)* |
| `--no-builtin-tools` | Disable built-in tools | *(enabled)* |
| `--skills-dir` | Custom skills directory | `~/.applerum/skills` |

**Examples:**

```bash
# Basic chat
applerum chat qwen3:8b

# With system prompt and thinking disabled
applerum chat qwen3:8b --system "You are a coding assistant" --no-thinking

# With custom MCP config
applerum chat qwen3:8b --mcp-config ~/my-tools/mcp.json
```

### `applerum models`

Model management commands.

```bash
# List locally downloaded models
applerum models list

# Pull/download a model from HuggingFace
applerum models pull <model_name>

# Show model details (size, family, quantization, etc.)
applerum models show <model_name>

# Delete a local model (prompts for confirmation)
applerum models delete <model_name>

# Delete without confirmation
applerum models delete <model_name> --yes

# Search for models by name (fuzzy matching)
applerum models search <query>
```

**Example search:**

```bash
applerum models search qwen
```

Lists matching model names and HuggingFace paths from the configured registry.

`applerum models list` displays a table with columns: **NAME**, **SIZE**, **PARAMS**, **QUANT**, **HF_PATH**.

### `applerum bench`

Benchmarking and functional testing.

```bash
# Run benchmark scenarios against a model
applerum bench run [--model MODEL] [--scenarios SCENARIOS] [--max-tokens N] [--output-dir DIR]

# Compare two benchmark runs
applerum bench compare <run1> <run2>

# List past benchmark runs
applerum bench list
```

| Flag | Default | Description |
|---|---|---|
| `--model` | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | Model name or HuggingFace path |
| `--scenarios` | all | Comma-separated scenario names to run |
| `--max-tokens` | *(per-scenario)* | Override max tokens for all prompts |
| `--output-dir` | `~/.applerum/bench/runs` | Output directory for results |

| Environment variable | Default | Description |
|---|---|---|
| `APPLERUM_BENCH_REQUEST_TIMEOUT` | `300` | Seconds each prompt's request may take. Raise it for long prompts on slow models: `agentic-69k` prefills for about 15 minutes on a flash-MoE giant like Edge0-145B. |
| `APPLERUM_BENCH_WORKER_TIMEOUT` | `1800` | Seconds a whole scenario may take before its worker is killed and all of that scenario's results are lost. Keep it above `APPLERUM_BENCH_REQUEST_TIMEOUT`; the run warns if it isn't. |
| `APPLERUM_BENCH_THINK` | *(engine default)* | `true` / `false` forces the model's thinking mode on or off for every prompt. |

**Examples:**

```bash
# Run all benchmarks with default model
applerum bench run

# Run specific scenarios with a larger model
applerum bench run --model qwen3:8b --scenarios throughput,latency

# Give each prompt up to an hour (and each scenario 90 minutes) on a slow model
APPLERUM_BENCH_REQUEST_TIMEOUT=3600 APPLERUM_BENCH_WORKER_TIMEOUT=5400 \
  applerum bench run --model Edge0/Edge0-145B-q3k --scenarios flash-moe

# Compare two runs (by timestamp or path)
applerum bench compare 20260401T120000Z 20260402T150000Z

# List all past runs
applerum bench list
```

### `applerum flash`

LLM in a Flash management commands (see [LLM in a Flash](#llm-in-a-flash-experimental)).

```bash
# Prepare a model for flash inference
applerum flash prepare <model> [options]

# Show flash preparation status
applerum flash info <model>
```

| Flag | Default | Description |
|---|---|---|
| `--rank` | `128` | Predictor rank — higher values improve accuracy but increase predictor size |
| `--samples` | `256` | Number of calibration samples for activation analysis |
| `--threshold` | `0.01` | Activation threshold — neurons below this value are considered inactive |
| `--epochs` | `5` | Predictor training epochs |
| `--calibration-dataset` | `None` (uses `c4`) | Calibration dataset: `c4` (default) or `synthetic`. Prefer `c4`: `synthetic` is a few short templates and under-calibrates large head dims (e.g. Gemma 4's 512-dim layers) |
| `--sensitive-layers` | `0` | Number of last layers to use higher predictor rank (0 = disabled) |
| `--sensitive-rank-multiplier` | `4` | Rank multiplier for sensitive layers |

### `applerum service`

macOS launchd service management (see [macOS Service Management](#macos-service-management)).

```bash
applerum service install      # Install and start the launchd service
applerum service status       # Check service status
applerum service uninstall    # Stop and remove the service
```

### `applerum config show`

Display the current configuration, including all resolved environment variables.

```bash
applerum config show
```

---

## Terminal Chat

`applerum chat` provides a rich interactive terminal experience with streaming markdown, tool use, and skills — all running inference directly in-process without needing a server.

### Slash Commands

| Command | Description |
|---|---|
| `/exit`, `/quit` | Exit the chat |
| `/clear` | Clear conversation history |
| `/tools` | Show available MCP tools |
| `/skills` | Show loaded skills |
| `/safety` | Display tool safety policy |
| `/system [prompt]` | Set or show the system prompt |
| `/model [name]` | Switch to a different model |
| `/model thinking [on\|off]` | Enable or disable thinking |

Multiline input is supported with a trailing backslash (`\`).

### MCP Tool Servers

applerum chat connects to external [Model Context Protocol](https://modelcontextprotocol.io/) servers for tool use. Configure servers in `~/.applerum/mcp.json` using the same format as Claude Desktop:

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    },
    "remote-server": {
      "url": "http://localhost:8080/sse"
    }
  }
}
```

- Entries with `command` use **stdio** transport (local subprocess)
- Entries with `url` use **SSE** transport (HTTP server)
- Environment variables can be passed with the `env` key

When tools are available, the model can call them and the results are automatically fed back — a full agent loop.

### Tool Safety

Control which tools require confirmation before execution. Add a `toolSafety` section to your MCP config file:

```json
{
  "mcpServers": { "..." : "..." },
  "toolSafety": {
    "defaultPolicy": "confirm",
    "tools": {
      "read_file": "allow",
      "delete_file": "deny"
    }
  }
}
```

| Policy | Behavior |
|---|---|
| `allow` | Execute without confirmation |
| `confirm` | Ask for user approval before execution |
| `deny` | Block execution entirely |

The default policy is `confirm` if not specified. Built-in tools and skills always bypass the safety policy.

### Built-in Tools

When enabled (default), the chat session provides these tools without any MCP configuration:

| Tool | Parameters | Description |
|---|---|---|
| `read_file` | `path`, `offset?`, `limit?` | Read a file with line numbers (max 10 MB) |
| `write_file` | `path`, `content` | Create or overwrite a file; creates parent directories |
| `edit_file` | `path`, `old_text`, `new_text` | Find-and-replace; `old_text` must match exactly once |
| `glob` | `pattern`, `path?` | Find files by glob pattern (max 500 results) |
| `grep` | `pattern`, `path?` | Regex search in files (max 50 KB output) |
| `bash` | `command`, `timeout?` | Run a shell command (default 120s timeout, max 100 KB output) |
| `web_search` | `query`, `max_results?` | DuckDuckGo search (requires `ddgs` package) |
| `web_fetch` | `url` | Fetch a URL as text (max 10K chars, HTML stripped) |
| `create_plan` | `content` | Write a markdown plan to `~/.applerum/plans/plan.md` |
| `update_plan` | `content` | Overwrite an existing plan |
| `read_plan` | *(none)* | Read the current plan |

Disable built-in tools with `--no-builtin-tools`.

### Skills

Skills are markdown files that provide specialized instructions the model can load on demand. Instead of stuffing everything into the system prompt, skill descriptions are listed briefly and the model uses a `use_skill` tool to load the full content only when relevant.

**Setup:**

```bash
mkdir -p ~/.applerum/skills
cp examples/skills/*.md ~/.applerum/skills/
```

**Skill file format:**

```markdown
---
name: code-review
description: Structured code review focusing on correctness, clarity, and maintainability
---

When reviewing code, follow this structured approach...
```

The `name` field is required; `description` is optional but recommended — it's shown in the system prompt so the model knows when to use each skill.

**Built-in example skills:**

| Skill | Description |
|---|---|
| `code-review` | Structured review: correctness, clarity, maintainability, security |
| `explain` | Explain code or concepts, adapting depth to the question |
| `commit-message` | Write clear conventional commit messages from diffs |
| `debug` | Systematic debugging: reproduce, isolate, fix, verify |
| `refactor` | Safe refactoring — improve structure without changing behavior |

### Agent Loop

When tools are available, the chat operates as a full agent loop:

```
User sends message
       │
       ▼
┌─ Model generates response ◄──────────────────────┐
│      │                                            │
│      ▼                                            │
│  Contains tool calls?                             │
│   ├─ No → Display response → Wait for next msg ──┘
│   └─ Yes                                          │
│      │                                            │
│      ▼                                            │
│  Check tool safety policy                         │
│   ├─ allow ──→ Execute tool calls ─┐              │
│   ├─ confirm → Prompt user ─┬─ Approved → Execute │
│   │                         └─ Denied ──┐         │
│   └─ deny ──→ Block tool ──────────────┤         │
│                                         │         │
│              Feed results back ◄────────┘         │
│                     │                             │
│                     ▼                             │
│              Turn limit reached?                  │
│               ├─ No ─────────────────────────────→┘
│               └─ Yes → Display + max turns warning
│                              │
└──────────────────────────────┘
```

The model can make up to `--max-turns` (default 25) consecutive tool calls before stopping. Repetition detection automatically halts the loop if the model gets stuck repeating the same output.

**Event stream types** (yielded during the agent loop):

| Event Type | Description |
|---|---|
| `token` | Regular text token from the model |
| `thinking_token` | Token from within a thinking block |
| `thinking_start` / `thinking_end` | Thinking block boundaries |
| `tool_call` | Model requests a tool call |
| `tool_result` | Successful tool execution result |
| `tool_error` | Tool execution error |
| `tool_confirmation_needed` | Tool requires user approval |
| `tool_approved` / `tool_denied` | User response to confirmation |
| `max_turns_exceeded` | Agent loop reached turn limit |
| `done` | Generation complete |

---

## Model Management

### Model Name Resolution

applerum resolves model names through a registry chain:

```
Model Name
    │
    ▼
Contains "/"?
 ├─ Yes → Treat as HuggingFace path (auto-register) → Load model
 └─ No
    │
    ▼
 In aliases.json?
  ├─ Yes → Resolve alias to HuggingFace path → Load model
  └─ No
    │
    ▼
 In models.json?
  ├─ Yes → Resolve to HuggingFace path → Load model
  └─ No  → Error: model not found
```

1. **Direct HuggingFace paths** — any name containing `/` is treated as a HF repo ID (e.g., `mlx-community/Qwen3-8B-4bit`)
2. **Aliases** — checked in `~/.applerum/aliases.json` (aliases store HuggingFace paths directly, no further lookup needed)
3. **Mappings** — checked in `~/.applerum/models.json`

Names without a `:tag` suffix automatically get `:latest` appended (e.g., `llama3.2` -> `llama3.2:latest`).

### models.json

Edit `~/.applerum/models.json` to map Ollama-style model names to HuggingFace repos. MLX-format models from [mlx-community](https://huggingface.co/mlx-community) work best:

```json
{
  "llama3.2:latest": "mlx-community/Llama-3.2-3B-Instruct-4bit",
  "mistral:7b": "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
  "qwen2.5:3b": "mlx-community/Qwen2.5-3B-Instruct-4bit",
  "gemma2:2b": "mlx-community/gemma-2-2b-it-4bit"
}
```

These four models are seeded on first run.

### Aliases

Create aliases that point to existing model mappings:

```bash
# Via the API
curl http://localhost:11434/api/copy -d '{
  "source": "llama3.2:latest",
  "destination": "my-llama:latest"
}'
```

Aliases are stored in `~/.applerum/aliases.json`.

### Auto-Registration

When you use a direct HuggingFace path in an API call (e.g., `Qwen/Qwen3-8B`), applerum automatically registers it in `models.json` for future use.

### Vision-Language Models

applerum supports VLMs that process images alongside text. VLMs are automatically detected by inspecting the model's `config.json` for vision-related keys (`vision_config`, `vision_tower`, `vision_model`, `mm_vision_tower`, `image_token_id`, etc.) and loaded via [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) instead of mlx-lm. Beyond LLaVA this covers current mlx-vlm architectures such as Gemma 4 (which also supports tools alongside images) and Qwen-VL. One exception: hybrid Qwen 3.5 text towers whose `text_config.layer_types` include `linear_attention` are routed through mlx-lm — the mlx-vlm path crashes with a Metal stream error on that architecture.

**Add a VLM mapping:**

```json
{
  "llava:1.5-7b": "mlx-community/llava-1.5-7b-4bit"
}
```

**Use with the API:**

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "llava:1.5-7b",
  "messages": [{
    "role": "user",
    "content": "What is in this image?",
    "images": ["iVBORw0KGgo..."]
  }]
}'
```

Images must be raw base64 without a `data:image/...;base64,` prefix.

**Text-only serving (`text_only`).** A VLM served through mlx-vlm gets no prompt-cache reuse in an agent loop on a sliding-window model such as Gemma 4. mlx-vlm stores the state after generation, and Gemma 4's chat template drops thought blocks from earlier turns, so the cache holds tokens the next prompt doesn't have. A wrapped sliding-window layer can't be trimmed back to the shared prefix, so every turn re-prefills the whole prompt. Set `"text_only": true` at the top level of the model's `models.json` entry to load the checkpoint's language model through mlx-lm instead. You lose image and audio input, and you gain the per-message checkpoint cache. Measured on gemma-4-26B-A4B with a 19k-token agent prompt: every turn after the first took 0.7–0.9 s instead of ~29 s. If mlx-lm can't load the checkpoint (Gemma 4 e2b/e4b, whose KV-shared layers mlx-lm doesn't model), applerum logs a warning and serves it through mlx-vlm as before.

```json
{
  "mlx-community/gemma-4-31b-it-4bit:latest": {
    "hf_path": "mlx-community/gemma-4-31b-it-4bit",
    "text_only": true
  }
}
```

**Qwen3.8-Flash-Next and Edge0 reuse the prompt cache in text chats.** These `qwen4_exp` models can't use `text_only` (mlx-lm has no module for them), but their text-only chat requests keep per-message checkpoints anyway, so each turn prefills only what is new. No setting is needed. Requests with images still re-read the whole conversation. Measured on Qwen3.8-Flash-Next-4bit with a 4k-token prompt: the second turn took 13 s and the third 9.5 s, against 63 s without the cache.

### Image Generation Models

Text-to-image models (Qwen-Image-2.1, Qwen-Image-2512, served on
`/v1/images/generations` via mflux; needs the `image` extra) are **declared**,
never auto-detected — their diffusers-layout repos have no top-level
`config.json`. Mark the entry with `"type": "image"` and use the exact repo id:

```json
{
  "qwen-image:2.1": { "type": "image", "hf_path": "Qwen/Qwen-Image-2.1", "image_quantize": 8 }
}
```

Storage is the same as for every other model: `applerum models pull qwen-image:2.1`
(or the first request) downloads the repo into `APPLERUM_MODELS_DIR`
(`~/.applerum/models/Qwen_Qwen-Image-2.1/`), and the model is loaded from there —
applerum never uses the Hugging Face cache (`~/.cache/huggingface`) for model
weights. The store recognizes a diffusers download by its `model_index.json`
and lists it with `family: "image"`; `applerum models delete` removes it. Budget
~33 GB of disk for Qwen-Image-2.1. See the README's *Image Generation* section
for the request format.

### Modelfile Support

Create models with custom system prompts and parameters using the `/api/create` endpoint:

```bash
curl http://localhost:11434/api/create -d '{
  "model": "my-custom-model",
  "modelfile": "FROM llama3.2:latest\nSYSTEM You are a pirate.\nPARAMETER temperature 0.7"
}'
```

Supported directives: `FROM` (required — base model), `SYSTEM` (system prompt; `"""..."""` may span lines), `PARAMETER` (inference parameters; repeat `PARAMETER stop` for several stop strings). Ollama's structured request shape works too:

```bash
curl http://localhost:11434/api/create -d '{
  "model": "my-custom-model",
  "from": "llama3.2:latest",
  "system": "You are a pirate.",
  "parameters": {"temperature": 0.7}
}'
```

The new model is a `models.json` entry that shares the base's weights. Its `system` is the default system prompt: it applies when a chat has no system message, and on `/api/generate` when the request has no `system`. Its parameters become per-model `options`. A `FROM`-only Modelfile just creates an alias. Parameters without an applerum equivalent (`num_ctx`, `mirostat`, ...) are ignored. `TEMPLATE`, `ADAPTER`, `MESSAGE`, `files` and `adapters` are rejected with a 400. Deleting a created model (or an alias) leaves the shared weights in place.

---

## API Reference

applerum exposes three API surfaces. All APIs support both streaming and non-streaming modes.

### Ollama API

Full compatibility with the [Ollama API](https://github.com/ollama/ollama/blob/main/docs/api.md).

#### Status Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET, HEAD | Health check — returns `"Ollama is running"` |
| `/api/version` | GET | Server version |
| `/api/ps` | GET | List currently loaded models with expiry info |
| `/metrics` | GET | Prometheus metrics exposition |

**GET /api/ps response:**

```json
{
  "models": [{
    "name": "llama3.2:latest",
    "model": "mlx-community/Llama-3.2-3B-Instruct-4bit",
    "size": 1928000000,
    "expires_at": "2025-03-22T12:05:00Z",
    "size_vram": 1928000000,
    "active_refs": 0
  }]
}
```

**GET /metrics**

Prometheus-format exposition of operational metrics, scrapable by any Prometheus
server (point a scrape job at `http://localhost:11434/metrics`). No extra
configuration is required — the endpoint is always available.

```bash
curl http://localhost:11434/metrics
```

Exposed metrics (labels in parentheses):

| Metric | Type | Description |
|---|---|---|
| `applerum_http_requests_total` (`path`, `method`, `status`) | counter | HTTP requests handled |
| `applerum_http_request_duration_seconds` (`path`, `method`) | histogram | HTTP request latency |
| `applerum_http_requests_in_flight` | gauge | Requests currently being handled |
| `applerum_inference_requests_total` (`model`, `surface`) | counter | Completed generations |
| `applerum_inference_errors_total` (`model`, `surface`) | counter | Generations that failed mid-flight |
| `applerum_inference_tokens_total` (`model`, `surface`, `direction`) | counter | Prompt/completion tokens processed |
| `applerum_inference_ttft_seconds` (`model`, `surface`) | histogram | Time to first token (prefill) |
| `applerum_inference_decode_tokens_per_second` (`model`, `surface`) | histogram | Decode throughput per generation |
| `applerum_inference_request_duration_seconds` (`model`, `surface`) | histogram | Total generation wall-clock |
| `applerum_speculative_proposed_total` / `_accepted_total` (`strategy`) | counter | Speculative draft tokens proposed / accepted |
| `applerum_loaded_models` | gauge | Models currently resident |
| `applerum_model_size_bytes` / `applerum_model_active_refs` (`model`) | gauge | Per-model weight size / active refs |
| `applerum_kv_cache_bytes` (`model`, `location`) | gauge | Prompt-cache KV bytes (ram/disk) |
| `applerum_prompt_cache_lookups_total` (`model`, `kind`, `result`) | counter | Prompt-cache hits/misses (cache_id/radix) |
| `applerum_prompt_cache_evictions_total` (`model`, `location`) | counter | Prompt-cache evictions |
| `applerum_flash_expert_cache_events_total` / `applerum_flash_prefetch_events_total` (`model`, `result`) | counter | Flash-MoE expert / prefetch hits, misses, failures |

`surface` is one of `ollama`, `openai`, `anthropic`, `audio`. Inference
throughput/latency values are read from the same timings reported by
`applerum bench run`, so scraped numbers match a bench on the same workload. The
`/metrics` series for per-model counters persist across model eviction/reload
(they are folded into process-lifetime totals).

#### Distributed Tracing (OpenTelemetry)

applerum can emit per-phase OpenTelemetry spans for each request, exportable to any
OTLP collector (Jaeger, Tempo, Honeycomb, …). Tracing is **off by default** and
adds **zero cost when disabled** — nothing under `applerum.utils.tracing` even
imports `opentelemetry` on the off path.

**Install** the optional dependencies and **enable** the toggle:

```bash
uv sync --extra otel          # installs the OTel SDK + OTLP HTTP exporter
APPLERUM_TRACING=true uv run applerum
```

All endpoint/protocol/sampling/service-name configuration uses the **native
`OTEL_*` environment variables** the SDK already honors — applerum adds no settings
of its own beyond the `APPLERUM_TRACING` switch:

| Env var | Purpose | Example |
|---|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Collector URL | `http://localhost:4318` |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` (default) or `grpc` | `http/protobuf` |
| `OTEL_TRACES_SAMPLER` | Sampling strategy (bound span volume) | `parentbased_traceidratio` |
| `OTEL_TRACES_SAMPLER_ARG` | Sampler argument | `0.1` (sample 10%) |
| `OTEL_SERVICE_NAME` | Service name in the trace UI | `applerum` |
| `OTEL_TRACES_EXPORTER=console` | Print spans to stderr (no collector needed) | for local debugging |

**Span inventory** (one trace per HTTP request):

```
http.request                       (root: http.method, http.route, surface, status, request_id)
└─ inference                       (model, surface, strategy, gen.stream)
   ├─ prefill                      (prompt_tokens)
   ├─ decode                       (eval_count, decode_tok_s)
   ├─ spec.prefill / spec.step / spec.verify   (strategy, proposed, accepted)
   ├─ flash.prefetch / flash.weight_load        (layer_idx, active_neurons/experts)
   └─ cache.disk_read / cache.disk_write        (cache_id, hit, bytes)
mcp.tool_call                      (terminal chat: tool.name, mcp.server)
```

Per-step speculative spans are intentionally high-volume — bound them with
`OTEL_TRACES_SAMPLER`. Log lines emitted while a span is active are stamped with
`trace_id`/`span_id` so a log can be pivoted to its trace.

**Quick start with Jaeger** (collector-free local viewing):

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one
APPLERUM_TRACING=true OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 uv run applerum
# send a request, then open the Jaeger UI at http://localhost:16686
```

For a quick check without any collector, set `OTEL_TRACES_EXPORTER=console` to
print spans to stderr.

#### POST /api/chat — Chat Completion

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "llama3.2:latest",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"}
  ],
  "stream": false,
  "options": {
    "temperature": 0.7,
    "top_p": 0.9,
    "seed": 42
  }
}'
```

**Request fields:**

| Field | Type | Required | Description |
|---|---|---|---|
| `model` | string | Yes | Model name or HuggingFace path |
| `messages` | array | Yes | Conversation messages (`role`, `content`, optional `images`, `tool_calls`) |
| `stream` | boolean | No | Enable streaming (default: `true`) |
| `tools` | array | No | Tool definitions (OpenAI function-calling format) |
| `options` | object | No | Inference parameters (see below) |
| `keep_alive` | string | No | How long to keep model loaded (e.g., `"5m"`, `"0"`, `"-1"`) |
| `format` | string | No | Response format |

**Inference options:**

| Option | Type | Description |
|---|---|---|
| `temperature` | float | Sampling temperature (0 = greedy) |
| `top_p` | float | Nucleus sampling threshold (0-1) |
| `top_k` | int | Top-K sampling |
| `min_p` | float | Minimum probability threshold |
| `seed` | int | Random seed for reproducibility |
| `num_predict` | int | Maximum tokens to generate (-1 = infinite, -2 = fill context) |
| `stop` | array | Stop sequences |
| `repeat_penalty` | float | Repetition penalty (1.0 = disabled) |
| `repeat_last_n` | int | Context window for repetition penalty (-1 = none) |
| `num_ctx` | int | Context window size |
| `presence_penalty` | float | Presence penalty |
| `frequency_penalty` | float | Frequency penalty |

**Streaming response** (NDJSON — one JSON object per line):

```json
{"model":"llama3.2:latest","created_at":"2025-03-22T12:00:00Z","message":{"role":"assistant","content":"The"},"done":false}
{"model":"llama3.2:latest","created_at":"2025-03-22T12:00:00Z","message":{"role":"assistant","content":" capital"},"done":false}
...
{"model":"llama3.2:latest","created_at":"2025-03-22T12:00:00Z","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","eval_count":42,"prompt_eval_count":15,"eval_duration":1200000000,"prompt_eval_duration":300000000}
```

**Non-streaming response:** A single JSON object with the complete response and timing statistics.

#### POST /api/generate — Text Completion

```bash
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.2:latest",
  "prompt": "Once upon a time",
  "stream": false
}'
```

**Additional fields** (beyond those shared with `/api/chat`):

| Field | Type | Description |
|---|---|---|
| `prompt` | string | Input text |
| `system` | string | System prompt (prepended unless `raw: true`) |
| `images` | array | Base64-encoded images for VLMs |
| `raw` | boolean | Skip system prompt prepending |

#### POST /api/show — Model Details

```bash
curl http://localhost:11434/api/show -d '{"model": "llama3.2:latest"}'
```

Returns model metadata: format, family, parameter size, quantization level, modification date.

#### POST /api/pull — Download Model

```bash
curl http://localhost:11434/api/pull -d '{"model": "llama3.2:latest"}'
```

Streams NDJSON progress events:

```json
{"status": "pulling manifest"}
{"status": "downloading mlx-community/Llama-3.2-3B-Instruct-4bit"}
{"status": "verifying"}
{"status": "success"}
```

#### Model Management Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/tags` | GET | List all available models (downloaded + configured) |
| `/api/copy` | POST | Create a model alias: `{"source": "...", "destination": "..."}` |
| `/api/create` | POST | Create model from Modelfile: `{"model": "...", "modelfile": "..."}` |
| `/api/delete` | DELETE | Delete a model: `{"model": "..."}` |
| `/api/warmup` | POST | Preload model into GPU: `{"model": "...", "keep_alive": "5m"}` |
| `/api/unload` | POST | Manually unload model from GPU: `{"model": "..."}` |
| `/api/abort` | POST | Cancel generation (no-op; disconnect to cancel) |
| `/api/push` | POST | Not implemented (models stored on HuggingFace) |

#### Embedding Endpoints

**POST /api/embed** — Generate embeddings (batch):

```bash
curl http://localhost:11434/api/embed -d '{
  "model": "nomic-embed-text",
  "input": ["Hello world", "Goodbye world"]
}'
```

Response: `{"model": "...", "embeddings": [[0.1, 0.2, ...], [0.3, 0.4, ...]]}`

**POST /api/embeddings** — Generate single embedding (legacy):

```bash
curl http://localhost:11434/api/embeddings -d '{
  "model": "nomic-embed-text",
  "prompt": "Hello world"
}'
```

Response: `{"embedding": [0.1, 0.2, ...]}`

#### Blob Storage

| Endpoint | Method | Description |
|---|---|---|
| `/api/blobs/{digest}` | HEAD | Check if a blob exists (200 or 404) |
| `/api/blobs/{digest}` | POST | Upload a blob (verifies SHA256 digest) |

---

### OpenAI-Compatible API

Use any OpenAI SDK client by pointing it at `http://localhost:11434/v1`.

#### POST /v1/chat/completions

```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:latest",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.7,
    "stream": true
  }'
```

**Request fields:**

| Field | Type | Description |
|---|---|---|
| `model` | string | Model name (required) |
| `messages` | array | Chat messages with `role` and `content` (required) |
| `temperature` | float | 0-2 range |
| `top_p` | float | 0-1 range |
| `stream` | boolean | Enable SSE streaming |
| `stop` | string/array | Stop sequences |
| `max_tokens` | int | Output token limit. Default: **512** when neither field is set |
| `max_completion_tokens` | int | Alias for `max_tokens` (takes precedence). Default: **512** when neither field is set |
| `presence_penalty` | float | -2 to 2 |
| `frequency_penalty` | float | -2 to 2 |
| `tools` | array | Tool definitions |
| `tool_choice` | string/object | Tool selection strategy (`"auto"`, `"none"`, or specific tool) |
| `seed` | int | Random seed |
| `response_format` | object | `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {...}}` |

**Non-streaming response:**

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1711100000,
  "model": "llama3.2:latest",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Hello! How can I help?"},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}
}
```

**Streaming** uses Server-Sent Events (SSE) with `data: {...}` lines and a final `data: [DONE]` sentinel.

#### POST /v1/completions

Text completion endpoint (same fields as chat, but uses `prompt` instead of `messages`).

```bash
curl http://localhost:11434/v1/completions -d '{
  "model": "llama3.2:latest",
  "prompt": "The meaning of life is",
  "max_tokens": 100
}'
```

#### GET /v1/models

List available models in OpenAI format:

```json
{
  "object": "list",
  "data": [
    {"id": "llama3.2:latest", "object": "model", "created": 1711100000, "owned_by": "applerum"}
  ]
}
```

#### POST /v1/embeddings

Generate embeddings in OpenAI format:

```bash
curl http://localhost:11434/v1/embeddings -d '{
  "model": "nomic-embed-text",
  "input": ["Hello world"]
}'
```

Response:

```json
{
  "object": "list",
  "data": [{"index": 0, "embedding": [0.1, 0.2, ...], "object": "embedding"}],
  "model": "nomic-embed-text",
  "usage": {"prompt_tokens": 3, "total_tokens": 3}
}
```

#### Using the OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused")

response = client.chat.completions.create(
    model="llama3.2:latest",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

#### Using the Ollama Python SDK

```python
import ollama

client = ollama.Client(host="http://localhost:11434")
response = client.chat(
    model="llama3.2:latest",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response["message"]["content"])
```

#### JSON Mode / Structured Output

Request JSON responses using `response_format`:

```python
response = client.chat.completions.create(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": "List 3 colors as JSON"}],
    response_format={"type": "json_object"},
)
```

For schema-constrained output:

```python
response = client.chat.completions.create(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": "List 3 colors"}],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "colors",
            "schema": {
                "type": "object",
                "properties": {
                    "colors": {"type": "array", "items": {"type": "string"}}
                }
            }
        }
    },
)
```

> **Note:** JSON mode appends an instruction to the system prompt. Schema enforcement is not strictly applied — the model is instructed to follow the schema but may deviate.

#### POST /v1/responses

OpenAI [Responses API](https://platform.openai.com/docs/api-reference/responses). Stateful multi-turn conversations with full semantic SSE streaming.

```bash
curl http://localhost:11434/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:8b",
    "input": "What is 2+2?",
    "instructions": "You are a helpful assistant."
  }'
```

**Supported request fields:**

| Field | Type | Description |
|---|---|---|
| `model` | string | Model name (required) |
| `input` | string or array | User message text, or array of input items (required) |
| `instructions` | string | System prompt for this turn |
| `previous_response_id` | string | ID of a prior response to continue from |
| `stream` | boolean | Enable SSE streaming with semantic events |
| `temperature` | float | 0–2 range |
| `top_p` | float | 0–1 range |
| `max_output_tokens` | int | Output token limit (default: 512) |
| `tools` | array | Function tool definitions (`type: "function"`) |
| `tool_choice` | string/object | `"auto"`, `"none"`, or `{"type":"function","name":"..."}` |
| `text` | object | `{"format": {"type": "json_object"}}` or `{"format": {"type": "json_schema", "schema": {...}}}` for structured output |
| `store` | boolean | If `false`, response is not saved (no `previous_response_id` reuse) |

**Non-streaming response:**

```json
{
  "id": "resp_abc123",
  "object": "response",
  "created_at": 1711100000,
  "model": "qwen3:8b",
  "status": "completed",
  "output": [
    {
      "type": "message",
      "id": "msg_abc123",
      "role": "assistant",
      "content": [{"type": "output_text", "text": "4"}]
    }
  ],
  "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}
}
```

**Streaming** uses Server-Sent Events with semantic event types: `response.created`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, `response.completed`.

**Multi-turn continuation** via `previous_response_id`: pass the `id` of a previous response and the prior conversation history is replayed automatically. The store is bounded in memory (default 256 entries, configurable via `APPLERUM_RESPONSES_STORE_MAX`). State is not persisted to disk — the store is cleared on restart.

**Reasoning items**: if the model emits `<think>` tokens, they appear as a `reasoning` output item (with the reasoning text under `content`) before the `message` item.

**Image input**: pass `input_image` content parts in a `message` input item for VLMs. The `image_url` field accepts an http(s) URL or a `data:image/...;base64,...` data URI (base64 images are carried inline in `image_url`, not a separate `source` block).

**Not supported**: built-in OpenAI tools (`web_search`, `code_interpreter`, `computer_use`) — these are rejected with HTTP 422.

#### GET /v1/responses/{id}

Retrieve a stored response by ID:

```bash
curl http://localhost:11434/v1/responses/resp_abc123
```

Returns the full response object, or HTTP 404 if the ID is unknown or has been evicted.

#### DELETE /v1/responses/{id}

Delete a stored response:

```bash
curl -X DELETE http://localhost:11434/v1/responses/resp_abc123
```

Returns `{"id": "resp_abc123", "object": "response.deleted", "deleted": true}`.

---

### Anthropic Messages API

applerum implements the [Anthropic Messages API](https://docs.anthropic.com/en/api/messages), enabling use as a backend for tools like Claude Code.

#### POST /v1/messages

```bash
curl http://localhost:11434/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: unused" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "claude-3-5-sonnet-20241022",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

**Request fields:**

| Field | Type | Description |
|---|---|---|
| `model` | string | Model name (required). Claude model names are auto-resolved via `APPLERUM_ANTHROPIC_MODELS` |
| `messages` | array | Messages with `role` and `content` (string or content block array) (required) |
| `max_tokens` | int | Output token limit (default: 4096) |
| `stream` | boolean | Enable SSE streaming |
| `temperature` | float | 0-1 range |
| `top_p` | float | 0-1 range |
| `top_k` | int | Top-K sampling |
| `stop_sequences` | array | Stop strings |
| `system` | string/array | System prompt (string or content block array) |
| `tools` | array | Tool definitions with `name`, `description`, `input_schema` |
| `tool_choice` | object | Tool selection strategy |
| `thinking` | object | `{"type": "enabled", "budget_tokens": 5000}`, `{"type": "disabled"}`, or `{"type": "adaptive"}` |
| `metadata` | object | Custom metadata |

**Non-streaming response:**

```json
{
  "id": "msg_abc123",
  "type": "message",
  "role": "assistant",
  "content": [
    {"type": "thinking", "thinking": "Let me consider..."},
    {"type": "text", "text": "Hello! How can I help you today?"}
  ],
  "model": "qwen3:8b",
  "stop_reason": "end_turn",
  "usage": {
    "input_tokens": 12,
    "output_tokens": 45,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0
  }
}
```

**Streaming** uses SSE with event types: `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`, and `ping` (keep-alive every 5s).

**Content block types:**

| Type | Fields | Description |
|---|---|---|
| `text` | `text` | Regular text response |
| `thinking` | `thinking` | Model's reasoning (from `<think>` tags) |
| `tool_use` | `id`, `name`, `input` | Model requesting a tool call |
| `tool_result` | `tool_use_id`, `content`, `is_error` | Result of a tool call (in user messages) |

#### POST /v1/messages/count_tokens

Count tokens without generating a response:

```bash
curl http://localhost:11434/v1/messages/count_tokens \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:8b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 1024
  }'
```

Response: `{"input_tokens": 12}`

#### Thinking Blocks

Models that support thinking (Qwen 3+) can output reasoning before their response. applerum parses `<think>...</think>` tags from model output and converts them to Anthropic-style thinking content blocks.

Control thinking via the `thinking` parameter:

```json
{
  "thinking": {"type": "enabled", "budget_tokens": 10000}
}
```

Or disable:

```json
{
  "thinking": {"type": "disabled"}
}
```

**`budget_tokens`** caps the think block: once the model has generated
roughly `budget_tokens` tokens with a think block still open, applerum forces the
think-close sequence so the model moves on to its answer. As in Anthropic's
API, when `type` is `"enabled"` the budget is required and must be
non-negative and less than `max_tokens`; a request that breaks any of these
rules is rejected with a 400 `invalid_request_error` before any model is
loaded. Budgets sent with any other
`type` (`"disabled"`, `"adaptive"`, or an unknown type) are not checked, and a
negative one is ignored. In particular, `"adaptive"` (which Claude Code sends)
needs no budget; without one the think block is bounded only by `max_tokens`. Unlike Anthropic, applerum has no 1024-token minimum,
because small budgets are reasonable for local models.

The budget is **not enforced** in the following cases. The request still
succeeds, the budget is ignored, and the server logs it at info level:

| Case | Why |
|------|-----|
| Speculative models (classic, PLD, DFlash, EAGLE, MTP) | Speculative decoders don't apply logits processors yet. Support is planned once decoders gain sampler/processor support (#730). |
| Distributed inference | The processor is a Python callable and can't be sent to the worker ranks. |
| Grammar-constrained requests (JSON mode / JSON Schema) | A forced close token would break the grammar state. |
| No evidence a think block is open | The budget applies only when the prompt ends in the think opener or the model emits it, so a direct answer is never cut off by a forced `</think>`. A model that reasons without either isn't capped. |
| Tokenizers without think markers (e.g. gpt-oss, which uses the Harmony analysis channel) | There is no close sequence to force. |

Panel models pass the budget to each panelist and to the judge's final answer.
The routing classifier and the judge's gather/answer decision run with thinking
disabled.

#### Tool Use

Define tools in Anthropic format — applerum converts them to the model's native format internally:

```json
{
  "tools": [{
    "name": "get_weather",
    "description": "Get current weather for a location",
    "input_schema": {
      "type": "object",
      "properties": {
        "location": {"type": "string", "description": "City name"}
      },
      "required": ["location"]
    }
  }]
}
```

When the model uses a tool, the response contains a `tool_use` content block with `stop_reason: "tool_use"`. Feed the result back as a `tool_result` message to continue the conversation:

```json
{
  "messages": [
    {"role": "user", "content": "What's the weather in Paris?"},
    {"role": "assistant", "content": [
      {"type": "tool_use", "id": "toolu_abc123", "name": "get_weather", "input": {"location": "Paris"}}
    ]},
    {"role": "user", "content": [
      {"type": "tool_result", "tool_use_id": "toolu_abc123", "content": "Sunny, 22C"}
    ]}
  ]
}
```

#### Model Name Mapping

Map Claude model names to local models via `APPLERUM_ANTHROPIC_MODELS`:

```bash
# In .env or environment
APPLERUM_ANTHROPIC_MODELS='{"sonnet": "mlx-community/Qwen3-8B-4bit"}'
```

> **Note:** Keys must be a single segment keyword from the model name (split on `-` and `:`). For example, `"sonnet"` matches any model whose name contains the segment `sonnet` (e.g. `claude-3-5-sonnet-20241022`, `claude-sonnet-4-5`). Longer keys take priority over shorter ones.

#### Using with Claude Code

Point Claude Code at your applerum instance:

```bash
export ANTHROPIC_BASE_URL=http://localhost:11434
export ANTHROPIC_API_KEY=local-applerum  # any non-empty string; not validated by applerum
claude
```

Configure the model mapping so Claude Code's model names resolve to your local models.

### Prompt Cache Header

All inference endpoints (Ollama, OpenAI, and Anthropic) support the optional `x-cache-id` header (max 256 characters). This identifies a conversation for KV cache reuse, significantly reducing time-to-first-token for multi-turn conversations.

```bash
curl http://localhost:11434/v1/chat/completions \
  -H "x-cache-id: conversation-123" \
  -d '{"model": "qwen3:8b", "messages": [...]}'
```

---

## Configuration Reference

All settings are configured via `APPLERUM_`-prefixed environment variables. You can also place them in a `.env` file in the project root.

### Core Settings

| Variable | Type | Default | Description |
|---|---|---|---|
| `APPLERUM_HOST` | string | `127.0.0.1` | Server bind address (loopback by default; set `0.0.0.0` to expose on the LAN) |
| `APPLERUM_PORT` | int | `11434` | Server port (1-65535) |
| `APPLERUM_MODELS_DIR` | path | `~/.applerum/models` | Local model storage directory |
| `APPLERUM_MODELS_CONFIG` | path | `~/.applerum/models.json` | Model name->HF path mapping file |
| `APPLERUM_DEFAULT_KEEP_ALIVE` | string | `5m` | How long idle models stay loaded. `0` = unload immediately, `-1` = never unload, or duration like `5m`, `1h` |
| `APPLERUM_MAX_LOADED_MODELS` | int | `1` | Max models loaded concurrently (LRU eviction when exceeded) |
| `APPLERUM_MEMORY_LIMIT_FRACTION` | float | `0.75` | Max fraction of system RAM for Metal GPU memory (0-1]. Models exceeding this are rejected with HTTP 503 |
| `APPLERUM_MODEL_LOAD_TIMEOUT` | float/None | `None` | Timeout in seconds for model loading. `None` = no timeout |
| `APPLERUM_LOG_LEVEL` | string | `INFO` | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `APPLERUM_TRACING` | bool | `false` | Enable OpenTelemetry tracing (requires `uv sync --extra otel`). Endpoint/sampler/etc. configured via native `OTEL_*` env vars. See "Distributed Tracing" above |
| `APPLERUM_INFERENCE_QUEUE_TIMEOUT` | float/None | `300.0` | Max seconds to wait for inference lock (5 min). `None` = no timeout |
| `APPLERUM_BATCHING` | bool | `false` | Enable continuous batching of concurrent chat requests (see "Continuous Batching"). Eligible requests share one decode loop instead of serializing on the lock |
| `APPLERUM_BATCH_COMPLETION_SIZE` | int | `8` | Max sequences decoding concurrently in a batch |
| `APPLERUM_BATCH_PREFILL_SIZE` | int | `4` | Max sequences in chunked prefill at once |
| `APPLERUM_BATCH_PREFILL_STEP` | int | `2048` | Prefill chunk size (tokens) for batched requests |
| `APPLERUM_BATCH_CONSUMER_LAG_LIMIT` | int | `2048` | Drop a batched sequence whose unconsumed event backlog exceeds this (stalled client backpressure). `0` disables |
| `APPLERUM_BATCH_KV_ADMISSION` | bool | `true` | Hold a queued batched sequence in the inbox until the batch's combined KV fits under `APPLERUM_MEMORY_LIMIT_FRACTION` (cross-sequence OOM guard). Disable to admit on per-request check only |
| `APPLERUM_BATCH_FAIRNESS_QUANTUM` | float | `0.0` | Minimum seconds of admission-open service the batch keeps before yielding the lock to a waiting exclusive request. `0.0` yields immediately; raise to protect batched throughput under interleaved traffic |
| `APPLERUM_MAX_TOKENS_LIMIT` | int | `131072` | Maximum tokens allowed per request |
| `APPLERUM_MOE_GATE_UP_FUSION` | bool | `true` | At load, stack each MoE layer's routed-expert `gate_proj` and `up_proj` into one expert matmul (mlx-lm `SwitchGLU`, plain text load path). Output is bit-identical; decode measured 1–3% faster on Qwen3.6-35B-A3B. Flash/flash-MoE, VLM and distributed loads are never fused. LoRA adapters get the original layout back automatically. Override per model with `"moe_gate_up_fusion": false` (or `true`) at the top level of its `models.json` entry |
| `APPLERUM_QWEN4_DECODE_FUSION` | bool | `true` | At load, stack each Qwen4 (Qwen4-35B-A3B, Qwen3.8-Flash-Next) hyper-connection's mix and injection-gate projections into one quantized matmul, used only when decoding one token of one sequence. Output is bit-identical; decode measured about 4% faster on Qwen4-35B-A3B-4bit at short context. Prefill, batches and speculative verification are unchanged. Adds about 90 MB of weights for a 40-layer model |
| `APPLERUM_DEBUG_DUMP_DIR` | path/None | `None` | Debugging aid. When set, every chat request (Ollama `/api/chat`, OpenAI chat, Anthropic `/v1/messages`) writes one JSON file into this directory with the prompt exactly as the model saw it (after the chat template), the effective sampling options, the tool names, and the model's raw output before tool-call/thinking parsing. Use it to tell a model mistake (for example a misspelled tool name) from a template or parser bug. Internal model calls write files too (panel members and judge, the agent's safety judge and summarizer, terminal chat), under the same request id, so one client request can produce several files. Failed generations are written with an `error` field. An empty value leaves it off. The files contain full request contents, including untrusted tool output and model reasoning, so use a dedicated directory and turn it off when done |
| `APPLERUM_CORS_ORIGINS` | list | `["http://localhost:*", "http://127.0.0.1:*"]` | Allowed CORS origins |
| `APPLERUM_ANTHROPIC_MODELS` | dict | `{}` | Claude model name->local model mapping for the Anthropic endpoint |

### Prompt Cache Settings

| Variable | Type | Default | Description |
|---|---|---|---|
| `APPLERUM_PROMPT_CACHE` | bool | `true` | Enable KV cache reuse across requests |
| `APPLERUM_PROMPT_CACHE_MAX_TOKENS` | int | `32768` | Invalidate cache after conversation exceeds this many tokens |
| `APPLERUM_PROMPT_CACHE_MAX_SLOTS` | int | `4` | Maximum in-memory KV cache slots |
| `APPLERUM_PROMPT_CACHE_DISK` | bool | `false` | Enable disk-based KV cache offload |
| `APPLERUM_PROMPT_CACHE_DISK_PATH` | path | `~/.applerum/cache/kv` | Directory for disk KV cache |
| `APPLERUM_PROMPT_CACHE_DISK_MAX_GB` | float | `10.0` | Maximum disk space for KV cache in GB |

### Flash Inference Settings (Experimental)

| Variable | Type | Default | Description |
|---|---|---|---|
| `APPLERUM_FLASH` | bool | `false` | Enable LLM in a Flash inference |
| `APPLERUM_FLASH_SPARSITY_THRESHOLD` | float | `0.5` | Activation sparsity threshold (0-1] |
| `APPLERUM_FLASH_MIN_ACTIVE_NEURONS` | int | `128` | Minimum active neurons per layer |
| `APPLERUM_FLASH_MAX_ACTIVE_NEURONS` | int/None | `None` | Maximum active neurons per layer (None = unlimited) |
| `APPLERUM_EXPERIMENTAL_FLASH_WINDOW_SIZE` | int | `5` | SSD window size for activation prediction |
| `APPLERUM_EXPERIMENTAL_FLASH_IO_THREADS` | int | `32` | I/O threads for SSD weight loading |
| `APPLERUM_EXPERIMENTAL_FLASH_CACHE_BUDGET_NEURONS` | int | `1024` | Budget for cached neurons in memory |
| `APPLERUM_EXPERIMENTAL_FLASH_BYPASS_OS_CACHE` | bool | `false` | Bypass OS page cache for direct SSD I/O |
| `APPLERUM_EXPERIMENTAL_FLASH_PREALLOCATED_BUFFER` | bool | `false` | Preallocate I/O buffer for weight loading |
| `APPLERUM_FLASH_MEMORY_BUDGET_FRACTION` | float/None | `None` | Memory budget as fraction of system RAM |
| `APPLERUM_FLASH_PREFETCH` | bool | `false` | Enable speculative neuron prefetching (also `--flash-prefetch` on `applerum serve`) |
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_CONFIDENCE_THRESHOLD` | float | `0.3` | Minimum predictor confidence for prefetching |
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_MIN_NEURONS` | int | `64` | Minimum neurons per prefetch batch |
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_MAX_NEURONS` | int/None | `None` | Maximum neurons per prefetch batch |
| `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_IO_THREADS` | int | `16` | I/O threads for prefetch loading |
| `APPLERUM_FLASH_SPECULATIVE` | bool | `false` | Enable speculative decoding with draft model (also `--flash-speculative`) |
| `APPLERUM_FLASH_SPECULATIVE_DRAFT_MODEL` | string/None | `None` | Draft model name or HuggingFace path (also `--flash-speculative-draft-model`) |
| `APPLERUM_FLASH_SPECULATIVE_TOKENS` | int | `4` | Number of candidate tokens per speculative step (also `--flash-speculative-tokens`) |

### Distributed Inference Settings (Experimental)

| Variable | Type | Default | Description |
|---|---|---|---|
| `APPLERUM_DISTRIBUTED` | bool | `false` | Enable distributed inference |
| `APPLERUM_DISTRIBUTED_STRATEGY` | string | `tensor` | Sharding strategy: `tensor` (tensor-only; `pipeline` was removed) |
| `APPLERUM_DISTRIBUTED_HOSTFILE` | path | `~/.applerum/hostfile.json` | Path to hostfile |
| `APPLERUM_DISTRIBUTED_BACKEND` | string | `ring` | MLX distributed backend |
| `APPLERUM_DISTRIBUTED_PORT` | int | `32323` | Base port for ring backend |
| `APPLERUM_DISTRIBUTED_SIDEBAND_PORT` | int | `32400` | TCP port for coordinator-worker communication |
| `APPLERUM_DISTRIBUTED_SECRET` | string | *(empty)* | Shared secret for worker authentication |
| `APPLERUM_DISTRIBUTED_REMOTE_WORKING_DIR` | string | *(empty)* | Working directory on remote workers |
| `APPLERUM_DISTRIBUTED_REMOTE_PYTHON` | string | `python` | Python command on remote workers (e.g., `.venv/bin/python` or `uv run python`) |
| `APPLERUM_DISTRIBUTED_PRE_SHARD` | bool | `true` | Pre-shard model weights before distribution |
| `APPLERUM_DISTRIBUTED_SHARD_DIR` | path | `~/.applerum/shards` | Local directory for pre-sharded weights |
| `APPLERUM_DISTRIBUTED_WORKER_SHARD_DIR` | string | `~/.applerum/shards` | Shard directory on remote workers |

### TurboQuant KV Cache Settings

| Variable | Type | Default | Description |
|---|---|---|---|
| `APPLERUM_KV_CACHE_QUANT` | string/None | `None` | KV cache quantization method. Format: `<method>:<bits>`: `turboquant:{2,4}`, `spectral:{2,4}`, `spectral-qa:{2,4}` (spectral with attention-aware calibration: `applerum spectral prepare <model> --objective attention`), `shard:{2,4,8}`, or `kvarn:k{2,4}v{2,4}` / `kvarn:{2,4}` (see [KVarN](#kvarn-variance-normalized-kv-quantization)) |

### Flash-MoE Settings

| Variable | Type | Default | Description |
|---|---|---|---|
| `APPLERUM_FLASH_MOE` | bool | `false` | Enable Flash-MoE expert offloading for MoE models |
| `APPLERUM_FLASH_MOE_CACHE_BUDGET_EXPERTS` | int | `48` | LRU cache budget per layer (number of experts kept in RAM) |
| `APPLERUM_FLASH_MOE_IO_THREADS` | int | `32` | Parallel I/O threads for expert loading from SSD |

The legacy names `APPLERUM_EXPERIMENTAL_FLASH_MOE*` are no longer honored — the server emits a warning and ignores them. Use the `APPLERUM_FLASH_MOE*` names above.

### Configuration Precedence

```
 Priority        Source
 ──────────────────────────────────────
 highest    Environment Variables ──┐
 medium     .env File ─────────────┤→ Resolved Settings
 lowest     Built-in Defaults ─────┘
```

---

## Server Architecture & Internals

### Request Processing Flow

```
               ┌─────────────┐    ┌──────────────────────────────┐    ┌────────────┐
               │Router Layer │    │       Inference Engine        │    │  Response   │
               │             │    │                               │    │            │
HTTP ─────────→│ Ollama    ──┼───→│ Model Manager                │    │ NDJSON     │
Request        │ OpenAI   ──┼───→│  → ensure_loaded             │    │ SSE Stream │
               │ Anthropic──┼───→│  → Prompt Cache              │    │ JSON       │
               │             │    │  → Inference Lock            │    │            │
               └──────┬──────┘    │  → stream_generate (MLX)  ──┼───→└────────────┘
                      │           └──────────────────────────────┘
                      └──────────────────────────────────────────────→ (non-streaming)
```

### Model Lifecycle

```
                       ensure_loaded()
              ┌──────── NotLoaded ◄────────────────────────────┐
              │              ▲                                  │
              ▼              │ MemoryError / Timeout            │
           Loading ──────────┘                                 │
              │                                                │
              │ Success                                        │
              ▼                                                │
           Loaded ◄──────────────────────┐                     │
              │                          │                     │
              ├─ Request arrives ──→  Active  (active_refs++)  │
              │  (active_refs++)     Cannot evict while > 0    │
              │                      Request completes ────────┘
              │                        (active_refs--)         │
              ├─ Timer refreshed → KeepAlive                   │
              │                      │ TTL elapsed &           │
              │                      │ active_refs == 0        │
              │                      ▼                         │
              │                   Expired ─── unloads model ──→┘
              │
              └─ LRU eviction ──→ Evicted ─── active_refs=0 ─→┘
                (new model needs slot)
```

**Key behaviors:**

- **LRU eviction**: When `APPLERUM_MAX_LOADED_MODELS` is reached, the least-recently-used model with `active_refs == 0` is unloaded
- **Memory safety**: After loading, Metal memory (active + cache) is checked against `APPLERUM_MEMORY_LIMIT_FRACTION` of system RAM. Oversized models are rejected with HTTP 503 to prevent uncatchable Metal OOM crashes
- **Active inference protection**: Models with `active_refs > 0` are never evicted or expired
- **Keep-alive**: Each request refreshes the model's expiry timer. Background task checks every 30 seconds for expired models

### Streaming Bridge

applerum bridges synchronous MLX generation into async FastAPI responses:

```
FastAPI Router       asyncio.Queue      Background Thread     mlx_lm.stream_generate
      │                    │                    │                       │
      │── Start thread ───────────────────────→│                       │
      │                    │                    │── stream_generate() ─→│
      │                    │                    │                       │
      │                    │    ┌── for each token ──────────────────┐  │
      │                    │    │               │◄── generated token ──│
      │                    │◄── put StreamToken─│                    │  │
      │◄── await next ────│    │               │                    │  │
      │── yield to HTTP    │    └───────────────────────────────────┘  │
      │                    │                    │                       │
      │                    │                    │◄── generation done ──│
      │                    │                    │── sync Metal streams  │
      │                    │◄── put None ──────│                       │
      │◄── StopIteration ─│                    │                       │
```

The queue has a max size of 32 items to provide backpressure. On client disconnect, the cancellation event is set and the thread drains cleanly, ensuring GPU resources are released.

### Prompt Caching

When enabled (`APPLERUM_PROMPT_CACHE=true`), applerum reuses KV cache state across requests that share a common prompt prefix. This significantly reduces time-to-first-token for multi-turn conversations.

**How it works:**

```
Incoming request with x-cache-id
         │
         ▼
  Cache slot exists for this ID?
   ├─ No  → Process full prompt ──────────────────┐
   └─ Yes                                         │
         │                                        │
         ▼                                        │
   Prompt shares common prefix?                   │
    ├─ No  → Process full prompt ─────────────────┤
    └─ Yes → Skip shared prefix, process new only─┤
                                                  │
                                                  ▼
                                        Generate response
                                                  │
                                                  ▼
                                     Store updated KV cache
                                                  │
                                                  ▼
                                       Memory slots full?
                                        ├─ No  → Keep in memory
                                        └─ Yes
                                              │
                                              ▼
                                        Disk offload enabled?
                                         ├─ Yes → Evict LRU to disk
                                         └─ No  → Evict LRU permanently
```

1. Each request can include an `x-cache-id` header identifying the conversation
2. On cache hit, the engine skips recomputing the shared prefix and only processes new tokens
3. After generation, the updated cache state (prompt + generated tokens) is stored
4. Cache slots are managed LRU with a configurable maximum (`APPLERUM_PROMPT_CACHE_MAX_SLOTS`)
5. Optional disk offload saves evicted cache entries to disk for later retrieval

**Limitations:**

- Cache is invalidated when total tokens exceed `APPLERUM_PROMPT_CACHE_MAX_TOKENS`
- Prompt caching is disabled in distributed mode
- Each model maintains its own cache store

### Tool Call Parsing

applerum parses tool calls from model output in multiple formats, supporting a wide range of models:

| Format | Pattern | Models |
|---|---|---|
| Qwen | `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen 2.5, Qwen 3 |
| Mistral | `[TOOL_CALLS] [{"name": ..., "arguments": ...}]` | Mistral, Mistral Nemo |
| Llama | `<\|python_tag\|>{"name": ..., "parameters": ...}` | Llama 3.1, 3.2 |
| DeepSeek | `<\|tool_calls_begin\|>...<\|tool_calls_end\|>` | DeepSeek |
| MiniMax | `<minimax:tool_call><invoke name="..."><parameter name="...">...</parameter></invoke></minimax:tool_call>` | MiniMax |
| GigaChat 4 (GCML) | `<｜GCML｜tool_calls><｜GCML｜invoke name="..."><｜GCML｜parameter name="..." string="true">...</｜GCML｜parameter></｜GCML｜invoke></｜GCML｜tool_calls>` | GigaChat 4 |
| GLM | `<tool_call>Name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>` | GLM-4.5, GLM-4.6 |
| gpt-oss (Harmony) | `<\|channel\|>commentary to=functions.NAME<\|message\|>{...}<\|call\|>` | gpt-oss |
| Gemma 4 | `<\|tool_call>call:Name{key:<\|"\|>val<\|"\|>}<tool_call\|>` | Gemma 4 |
| Inkling 2 | `<\|message_model\|>NAME<\|content_invoke_tool_json\|>{"name": ..., "args": ...}<\|end_message\|>` | Inkling 2 Mini |
| XML | `<function=Name><parameter=key>value</parameter></function>` | Various |
| Bare JSON | `{"name": "...", "arguments": {...}}` | Fallback |

Parsers are tried in order; the first successful match is used. Tool calls are converted to a unified format before being returned in the API response.

### Inference Concurrency

A single global inference lock prevents concurrent Metal command buffer submission across all models. This sacrifices parallelism for stability on Apple Silicon — concurrent Metal operations can cause GPU crashes. The lock uses a configurable queue timeout (`APPLERUM_INFERENCE_QUEUE_TIMEOUT`, default 300s) and returns HTTP 503 with `Retry-After` when the queue is full.

### Continuous Batching (Experimental)

By default, concurrent chat requests serialize on the inference lock: request N waits for request N-1 to finish. **Continuous batching** (`APPLERUM_BATCHING=true`, off by default) instead lets eligible requests *share a single decode loop* on one model. Because decode on Apple Silicon is memory-bandwidth-bound, B sequences decode for roughly the cost of one — aggregate throughput scales with concurrency, and a newly arriving request's prefill interleaves with the running decodes instead of queueing behind them. Greedy output is bit-for-bit identical to the serial path. Measured on an M-series machine (Qwen3-4B-4bit, ~100-token generations): ~80 tok/s single stream → ~120 at 2 concurrent, ~135 at 4, ~142 at 8. **Per-request** decode speed drops as the batch fills (the bandwidth is shared); **aggregate** throughput is what rises.

This is the right tool when you drive a model with many parallel requests — e.g. Claude-Code-style subagents or a fan-out script hitting one local model. A single sequential client sees no benefit (and pays nothing).

**Eligibility.** A request is batched only when *all* hold; otherwise it transparently falls back to the exclusive-lock path:

- `APPLERUM_BATCHING=true`
- A text LLM on a plain-`KVCache` layout (dense full-attention models — Qwen3 dense, Llama-family, etc.)
- No images/audio, no VLM/Whisper/TTS/reranker/embeddings
- KV quantization off, not distributed, not flash / flash-MoE, not speculative
- No per-request `seed` (a batched global PRNG can't keep the reproducibility promise)
- Not a gpt-oss channel-format model

Grammar / JSON-schema (`response_format`, `format`) and prompt-cache reuse **do** work under batching. Hybrid linear-attention (GDN / `ArraysCache`) models stay on the exclusive path for now.

**Per-model opt-in.** `APPLERUM_BATCHING` is the global default. To turn batching on for one known-good model without flipping it on for everything, set `"batching": true` at the top level of that model's `models.json` entry; set `"batching": false` to opt a specific model out while the global default is on. A per-model value fully overrides the global toggle for that model (mechanical eligibility — cache layout, model kind, KV-quant — still applies on top). `None`/absent inherits `APPLERUM_BATCHING`.

```json
{
  "qwen3-dense:latest": { "hf_path": "Qwen/Qwen3-8B-MLX", "batching": true }
}
```

**Fairness.** Non-batchable work (embeddings, a KV-quant model, a different model) still acquires the lock normally. When such a request starts waiting, the batch stops admitting new sequences, lets its in-flight sequences finish, and hands the lock over — so exclusive traffic is never starved. A steady stream of batched requests therefore yields to a waiting exclusive request at the next drain. By default the batch yields *immediately* on the first waiter, which under heavily interleaved mixed traffic can collapse the batch to a single sequence. `APPLERUM_BATCH_FAIRNESS_QUANTUM` (seconds, default `0.0`) sets a minimum service window: the batch keeps admitting until it has held the lock for at least that long this busy period before yielding, giving batched throughput a floor at the cost of bounding the *extra* wait imposed on the exclusive request to one quantum. Raise it (e.g. `1`–`2`) when a background fan-out workload shares a model with occasional latency-tolerant exclusive requests; leave it `0` for interactive mixed traffic. The `applerum_batch_fairness_pauses_total` metric (and `batch_fairness_pauses` on `/api/ps`) counts how often the batch yielded, so you can see whether the guard is firing.

**Backpressure.** A stalled-but-connected client (slow SSE reader) can't pin a batch slot forever: if its unconsumed event backlog exceeds `APPLERUM_BATCH_CONSUMER_LAG_LIMIT` (default 2048; `0` disables), the worker drops that sequence from the batch and ends its stream, freeing the slot for live requests. A client reading at any reasonable pace never approaches the limit.

**Memory admission.** Many concurrent requests can't oversubscribe GPU memory: the worker only admits a queued sequence while the batch's *combined* KV-cache estimate stays under `APPLERUM_MEMORY_LIMIT_FRACTION` of system RAM (`APPLERUM_BATCH_KV_ADMISSION`, default on). A request that would push the batch over the limit waits in the queue until a running sequence finishes and frees its KV, rather than admitting and risking an uncatchable Metal OOM. A lone request is always admitted (its own fit is checked separately, and rejected with HTTP 503 if it alone is too large).

Tuning knobs: `APPLERUM_BATCH_COMPLETION_SIZE` (max concurrently *decoding* sequences, default 8), `APPLERUM_BATCH_PREFILL_SIZE` (max sequences in chunked prefill, default 4), `APPLERUM_BATCH_PREFILL_STEP` (prefill chunk size, default 2048), `APPLERUM_BATCH_FAIRNESS_QUANTUM` (fairness service window in seconds, default 0.0). All are per-model overridable at the top level of `models.json` (alongside the `batching` toggle).

> **Timing note:** on the batched path, `prompt_eval_duration` includes batch-queue wait and co-tenant prefill interleave, and `eval_duration` is wall time shared across co-batched sequences. These reflect user-perceived latency, not isolated single-model speed — use the exclusive path (or `bench run`) for per-model benchmarking.

### Error Handling

| Error Type | HTTP Status | API Error Code | Description |
|---|---|---|---|
| `ValueError` | 400 | `invalid_request_error` | Invalid request parameters |
| `MemoryError` | 503 | `overloaded_error` | Model exceeds memory limit |
| `ModelLoadTimeoutError` | 504 | `api_error` | Model load timed out |
| `ServerBusyError` | 503 | `overloaded_error` | Inference queue timeout (includes `Retry-After: 5`) |
| `RuntimeError` | 500 | `api_error` | Internal server error |

Error response format matches the API surface being used (Ollama, OpenAI, or Anthropic format).

---

## LLM in a Flash (Experimental)

LLM in a Flash enables SSD-based inference, allowing you to run models that are larger than available GPU memory by keeping only the most active neurons in memory and loading the rest from disk on demand.

### How It Works

```
Full Model Weights on SSD
         │
         ▼
  Activation Predictor
         │
         ▼
  ┌─ For each layer: ◄──────────────────┐
  │  Which neurons will activate?        │
  │      │                               │
  │      ▼                               │
  │  Load only active neurons from SSD   │
  │      │                               │
  │      ▼                               │
  │  Compute layer with sparse weights   │
  │      │                               │
  │      ▼                               │
  │  Cache frequently used neurons in RAM│
  │      │                               │
  │      ▼                               │
  │  Next layer ─────────────────────────┘
  └─────────────────────────────────────
```

The approach works in two phases:

1. **Preparation** (offline, one-time): Analyzes the model to determine activation sparsity patterns and trains lightweight predictor networks that can forecast which neurons will be needed for each input
2. **Inference** (online): Uses the predictors to load only the required weight slices from SSD, dramatically reducing memory requirements at the cost of some inference speed

### Preparation

Before using flash inference, you must prepare the model:

```bash
applerum flash prepare <model> [options]
```

| Option | Default | Description |
|---|---|---|
| `--rank` | `128` | Predictor rank — higher values improve prediction accuracy but increase predictor size |
| `--samples` | `256` | Number of calibration samples for activation analysis |
| `--threshold` | `0.01` | Activation threshold — neurons below this value are considered inactive |
| `--epochs` | `5` | Training epochs for predictor networks |

**Example:**

```bash
# Prepare a 32B model for flash inference
applerum flash prepare mlx-community/Qwen2.5-32B-Instruct-4bit

# With custom settings for better accuracy
applerum flash prepare mlx-community/Qwen2.5-32B-Instruct-4bit \
  --rank 256 --samples 512 --epochs 10
```

The preparation process:
1. Downloads the model if not already present
2. Runs calibration data through the model to measure activation sparsity per layer
3. Trains small predictor networks for each layer's feed-forward block
4. Saves predictor weights and metadata to `<model_dir>/flash/`

### Checking Preparation Status

```bash
applerum flash info <model>
```

Shows:
- Whether the model is prepared for flash inference
- Hidden/intermediate layer sizes and layer count
- Predictor rank and calibration sample count
- Number of weight and predictor files
- Total flash data size on disk

### Enabling Flash Inference

Once a model is prepared, enable flash inference for the server:

```bash
APPLERUM_FLASH=true applerum serve
```

Or in your `.env` file:

```bash
APPLERUM_FLASH=true
APPLERUM_FLASH_SPARSITY_THRESHOLD=0.5
APPLERUM_EXPERIMENTAL_FLASH_IO_THREADS=32
APPLERUM_EXPERIMENTAL_FLASH_WINDOW_SIZE=5
APPLERUM_FLASH_MIN_ACTIVE_NEURONS=128
APPLERUM_EXPERIMENTAL_FLASH_CACHE_BUDGET_NEURONS=1024
```

### Configuration Parameters

| Parameter | Default | Description |
|---|---|---|
| `sparsity_threshold` | `0.5` | Fraction of neurons that must be inactive for a layer to use sparse loading. Lower values mean more layers use flash (more memory savings, slower) |
| `min_active_neurons` | `128` | Minimum neurons loaded per layer regardless of predictions — prevents too-aggressive sparsity |
| `max_active_neurons` | `None` | Maximum neurons per layer (None = no cap) |
| `window_size` | `5` | Number of recent tokens considered by the activation predictor |
| `io_threads` | `32` | Parallel I/O threads for loading weight slices from SSD — higher values improve throughput on fast NVMe drives |
| `cache_budget_neurons` | `1024` | Number of frequently-used neurons kept in RAM across inference steps |

### Performance Considerations

- **SSD speed matters**: NVMe SSDs provide significantly better throughput than SATA SSDs
- **Tradeoff**: Flash inference trades inference speed for memory efficiency — expect slower token generation compared to fully in-memory inference
- **Preparation time**: The one-time preparation step can take several minutes depending on model size and calibration sample count
- **Best for**: Models that are 1.5-2x larger than available GPU memory, where you'd otherwise be unable to run them at all

### Speculative Decoding

Flash inference can be combined with speculative decoding to reduce per-token latency. A small draft model generates candidate tokens that are verified by the main flash model in a single forward pass.

Add to your `.env` file or pass as environment variables:

```bash
APPLERUM_FLASH=true
APPLERUM_FLASH_SPECULATIVE=true
APPLERUM_FLASH_SPECULATIVE_DRAFT_MODEL=mlx-community/Qwen2.5-0.5B-Instruct-4bit
APPLERUM_FLASH_SPECULATIVE_TOKENS=4
```

Or with CLI flags:

```bash
applerum serve \
  --flash \
  --flash-speculative \
  --flash-speculative-draft-model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --flash-speculative-tokens 4
```

The draft model runs fully in-memory for fast autoregressive generation, while the target flash model verifies all candidates in one pass (loading only the needed neurons from SSD). On average, each step produces multiple accepted tokens, reducing total SSD reads.

**Neuron prefetching** can be enabled alongside speculative decoding — during draft generation, hidden states are captured and used to prefetch target model neurons before verification begins:

Add to your `.env` file or pass as environment variables:

```bash
APPLERUM_FLASH_PREFETCH=true
APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_CONFIDENCE_THRESHOLD=0.3
```

The legacy names `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH` and `APPLERUM_EXPERIMENTAL_FLASH_SPECULATIVE*` are **no longer honored** — the server emits a warning and ignores them. Use `APPLERUM_FLASH_PREFETCH` and `APPLERUM_FLASH_SPECULATIVE*` instead. The four prefetch tuning knobs (`CONFIDENCE_THRESHOLD`, `MIN_NEURONS`, `MAX_NEURONS`, `IO_THREADS`) keep the `APPLERUM_EXPERIMENTAL_FLASH_PREFETCH_*` prefix.

### Combining with Distributed Inference

Flash can be combined with distributed inference for dense (non-MoE) models. Attention is distributed across ranks while each rank independently loads active MLP neurons from its local SSD. See the [Distributed Inference](#distributed-inference-experimental) section for setup details.

Each machine must independently prepare the model:

```bash
# Run on EVERY machine:
applerum flash prepare <model>
```

Then enable both features on the coordinator:

```bash
APPLERUM_FLASH=true
APPLERUM_DISTRIBUTED=true
```

Flash tuning parameters (sparsity threshold, I/O threads, etc.) are forwarded to workers automatically. Pre-sharding is skipped when Flash is enabled.

---

## Distributed Inference (Experimental)

Run models across multiple Apple Silicon machines using MLX's ring distributed backend. This enables models too large for a single machine — e.g., a 72B model split across two Mac Minis.

### Architecture

```
┌─── Coordinator (Rank 0) ──────────────┐     ┌─── Worker (Rank 1) ────────────────┐
│                                       │     │                                    │
│  applerum serve                          │     │  distributed_worker.py             │
│   ├─ Sideband Server (TCP :32400) ◄───┼─────┼──► Sideband Client                │
│   │     (inference params:             │     │     (prompt, max_tokens)           │
│   │      prompt, max_tokens)           │     │                                    │
│   ├─ uvicorn / FastAPI ◄── HTTP :11434│     │  model.shard ◄── all_sum ─────────┤
│   └─ model.shard ──── all_sum ────────┼─────┼──►  (Ring Backend)                │
│                                       │     │                                    │
│                                       │     │  stream_generate (output discarded)│
└───────────────────────────────────────┘     └────────────────────────────────────┘
```

### Startup Sequence

```
Coordinator CLI          Worker (SSH)          MLX Ring Backend     Sideband (TCP)
      │                       │                       │                    │
      │── Launch via SSH ────→│                       │                    │
      │   (sleep 3s)          │                       │                    │
      │── mx.distributed.init() ────────────────────→│                    │
      │                       │── mx.distributed.init() ────────────────→│
      │◄── group established ─────────────────────────│                    │
      │                       │◄── group established ─│                    │
      │                       │                       │                    │
      │── Start sideband server ─────────────────────────────────────────→│
      │                       │── Connect (retries up to 120s) ─────────→│
      │                       │                       │                    │
      │── Load model + shard  │                       │                    │
      │                       │── Load model + shard  │                    │
      │── mx.eval(params)     │                       │                    │
      │                       │── mx.eval(params)     │                    │
      │                       │                       │                    │
      │                       │── Send "ready" ──────────────────────────→│
      │── Start uvicorn       │                       │                    │
      │                       │                       │                    │
      │          ═══ Server ready for requests ═══    │                    │
      │                       │                       │                    │
      │── Broadcast inference params ────────────────────────────────────→│
      │── stream_generate ───────────────────────────→│                    │
      │                       │── stream_generate ───→│                    │
      │◄── generated tokens ──────────────────────────│                    │
```

### Prerequisites

- Two or more Apple Silicon Macs on the same network (Thunderbolt recommended)
- Passwordless SSH from coordinator to all workers
- Same applerum version installed on all machines
- Same model downloaded on all machines

### Setup

**1. Install on all machines:**

```bash
git clone <repo-url> ~/Documents/applerum_distributed
cd ~/Documents/applerum_distributed
uv sync --no-editable
```

**2. Set up passwordless SSH (from coordinator):**

```bash
ssh-copy-id user@worker-ip
ssh-keyscan -H worker-ip >> ~/.ssh/known_hosts

# Verify
ssh -o BatchMode=yes user@worker-ip hostname
```

**3. Create hostfile on coordinator:**

```bash
cat > ~/.applerum/hostfile.json << 'EOF'
{
  "hosts": ["10.0.1.1", "10.0.1.2"],
  "model": "mlx-community/Qwen2.5-32B-Instruct-4bit"
}
EOF
```

The first host is the coordinator (rank 0). Use Thunderbolt IPs for best performance.

**Hostfile fields:**

| Field | Required | Description |
|---|---|---|
| `hosts` | Yes | List of host IPs/hostnames. First = coordinator |
| `model` | Yes | HuggingFace model path (must be the same on all machines) |
| `strategy` | No | `"tensor"` (only supported value; `pipeline` was removed) |

**4. Configure coordinator** (`.env` or environment):

```bash
APPLERUM_DISTRIBUTED=true
APPLERUM_DISTRIBUTED_HOSTFILE=~/.applerum/hostfile.json
APPLERUM_DISTRIBUTED_REMOTE_WORKING_DIR=~/Documents/applerum_distributed
APPLERUM_DISTRIBUTED_REMOTE_PYTHON=.venv/bin/python
APPLERUM_HOST=0.0.0.0
```

**5. Pre-download the model on all machines:**

```bash
.venv/bin/python -c "import mlx_lm; mlx_lm.load('mlx-community/Qwen2.5-32B-Instruct-4bit')"
```

**6. Start (coordinator only):**

```bash
cd ~/Documents/applerum_distributed
.venv/bin/python -m applerum serve
```

Workers are launched automatically via SSH. Monitor with:

```bash
tail -f ~/.applerum/worker-1.log
```

**7. Send requests:**

```bash
curl http://coordinator-ip:11434/api/chat -d '{
  "model": "mlx-community/Qwen2.5-32B-Instruct-4bit",
  "messages": [{"role": "user", "content": "Hello!"}],
  "stream": false
}'
```

### Sharding Strategies

Distributed inference is **tensor-only**. The `pipeline` strategy was removed; the `strategy` field in the hostfile is accepted for backwards compatibility but only `"tensor"` is valid.

| Strategy | Description | Best For |
|---|---|---|
| **Tensor** | Splits weight tensors across ranks. All ranks compute every layer with partial tensors, synchronized via `all_sum` | Even memory distribution, models with many large layers |

### Pre-Sharding

When `APPLERUM_DISTRIBUTED_PRE_SHARD=true` (default), the coordinator:

1. Loads the full model
2. Shards weights to each rank
3. Saves per-rank weights to `~/.applerum/shards/`
4. Workers reload pre-sharded weights on subsequent runs (faster startup)

### Performance Characteristics

Tested with two M4 Mac Minis (64GB + 24GB) connected via Thunderbolt:

| Model | Setup | Time | Notes |
|---|---|---|---|
| Qwen2.5-14B-4bit (~8GB) | Standalone (64GB) | -- | Fits easily |
| Qwen2.5-14B-4bit (~8GB) | Distributed (WiFi) | 66.2s | ~300 tokens |
| Qwen2.5-14B-4bit (~8GB) | Distributed (Thunderbolt) | 46.9s | ~30% faster |
| Qwen2.5-32B-4bit (~18GB) | Standalone (64GB) | 28.4s | Fits on one machine |
| Qwen2.5-32B-4bit (~18GB) | Distributed (Thunderbolt) | 74.9s | ~9GB per shard |

**Key takeaways:**

- Distributed adds per-token latency from `all_sum` network synchronization
- For models that fit on a single machine, standalone is always faster
- Thunderbolt is ~30% faster than WiFi for distributed inference
- The value is enabling models that don't fit on one machine (e.g., 72B across two 64GB machines)

### Combining with Flash Inference

Flash and distributed can be combined for dense (non-MoE) models. When both are enabled, attention is distributed across ranks while each rank independently loads active MLP neurons from its local SSD. This provides:

- **Attention speedup** from distributed sharding (`all_sum` synchronization)
- **MLP speedup** from Flash sparsity (on-demand neuron loading)
- **Lower RAM per rank** — MLP weights (~2/3 of model) stay on SSD, attention weights are split across ranks

**Requirements:**
- Each machine must independently run `applerum flash prepare <model>`
- Head counts (`n_heads`, `n_kv_heads`) must be divisible by world size
- Flash-MoE models are not supported (expert weights cannot be sharded)
- Pre-sharding is automatically skipped

See the [Flash Inference](#llm-in-a-flash-experimental) section for preparation instructions.

### Limitations

- Only one model can be used (specified in hostfile, loaded at worker startup)
- The requested model must match the hostfile model
- VLM (vision-language) models are not supported
- Flash-MoE models are not supported in distributed mode (dense Flash models are supported)
- Prompt caching is disabled in distributed mode
- If the coordinator crashes mid-inference, workers hang indefinitely (MLX has no timeout on collective operations)
- All machines must have the model downloaded locally

---

## TurboQuant KV Cache Quantization (Experimental)

TurboQuant compresses the KV cache using the TurboQuant_mse algorithm ([arxiv 2504.19874](https://arxiv.org/abs/2504.19874)), reducing KV cache memory by ~4-8x. This allows longer context windows and more concurrent cache slots without increasing memory usage.

### Enabling

Add to your `.env` file or pass as environment variables:

```bash
# 4-bit quantization (~3.9x compression)
APPLERUM_KV_CACHE_QUANT=turboquant:4

# 2-bit quantization (~7.5x compression, lower quality)
APPLERUM_KV_CACHE_QUANT=turboquant:2
```

### How It Works

```
Input K/V vector
       │
       ▼
  Normalize (L2 norm, store norm separately)
       │
       ▼
  Rotate (per-layer orthogonal rotation matrix via QR decomposition)
       │
       ▼
  Quantize (nearest Lloyd-Max centroid per coordinate)
       │
       ▼
  Bit-pack indices (4-bit: 2 per byte, 2-bit: 4 per byte)
       │
       ▼
  Store: packed indices (uint8) + norms (float32)
```

On each attention step, the cache is dequantized: unpack indices, look up centroids, inverse-rotate, rescale by stored norms. This is O(n · head_dim²) per step due to the rotation matrix multiply.

### Compression Ratios

| Mode | Compression | Approx. Size |
|---|---|---|
| 4-bit | ~3.9x | ~26% of original |
| 2-bit | ~7.5x | ~13% of original |

### Constraints

- **Incompatible with disk cache offload** — cannot save/restore quantized cache state to disk
- **The compression is for the stored cache, not live generation.** While a request is generating, the cache also keeps a full-precision dequantized copy of the history, so that only the new token needs dequantizing each step. Live KV memory is therefore slightly *above* fp16. The copy is dropped once the cache is stored between turns, and that stored cache is what the ratios above describe. The pre-flight KV memory check charges the live footprint, so an over-long prompt gets a clean error instead of a Metal OOM.
- Head dimension must be divisible by the packing factor (2 for 4-bit, 4 for 2-bit)
- Works with hybrid models (e.g., Nemotron-H SSM+attention) — only attention layers are quantized
- Works transparently with prompt caching (KV cache reuse)
- Best gains on long sequences; rotation overhead dominates on short sequences
- Applies to vision models (e.g. Gemma 4) and to text models with the prompt cache disabled. Only plain full-attention layers are quantized: Gemma 4's sliding-window layers keep their own cache, and Qwen3.8-Flash-Next's sparse-attention cache is left unquantized. Speculative and distributed requests run unquantized.

### KVarN: Variance-Normalized KV Quantization

KVarN (issue #748; modeled on Huawei CSL's KVarN vLLM backend, Apache 2.0) targets the failure mode that matters for long reasoning: quantization error **accumulating across decode steps**, driven mostly by tokens whose **magnitudes** get crushed. MSE-optimal codebooks are biased toward shrinkage. TurboQuant's 2-bit reconstruction of a vector is noticeably shorter than the original, and that bias compounds every step.

```bash
# Headline config: 4-bit keys, 2-bit values
APPLERUM_KV_CACHE_QUANT=kvarn:k4v2

# Symmetric widths
APPLERUM_KV_CACHE_QUANT=kvarn:4
APPLERUM_KV_CACHE_QUANT=kvarn:2
```

Per token, per tile (the largest power of two ≤ 128 dividing `head_dim`):

```
Randomized Hadamard rotation (block-diagonal, seeded sign flips)
       │
       ▼
Subtract tile mean, divide by tile std  (variance normalization)
       │
       ▼
Nearest N(0,1) Lloyd-Max centroid per coordinate, bit-packed
       │
       ▼
Store: packed indices + float32 (mean, scale) per tile
```

`scale` is chosen so that the reconstructed tile has exactly the original centered norm, which means every token's L2 norm survives quantization. Keys and values take independent widths, since keys feed the softmax and are the more sensitive of the two.

The cache reuses TurboQuant's dequant side buffer (`KVarNKVCache` subclasses `TurboQuantKVCache`), so decode speed is on par with TurboQuant. Prompt caching, speculative trim, hybrid layouts, and all the constraints above apply unchanged. A layer whose head dim has no power-of-two tile ≥ 16 stays unquantized.

Compression at `head_dim=128`: `kvarn:4` ~3.6x, `kvarn:k4v2` ~4.6x, `kvarn:2` ~6.4x. The per-tile stats cost 8 bytes per 128 coordinates. Like TurboQuant, these ratios apply to the stored cache; live generation also holds the full-precision side buffer (see Constraints above).

Teacher-forced fidelity against an fp16 cache, on a greedy chain-of-thought trace (mean next-token KL; lower is better):

| Model | turboquant:4 | kvarn:4 | kvarn:k4v2 | turboquant:2 | kvarn:2 |
|---|---|---|---|---|---|
| Qwen3-4B-4bit (800 tok) | 0.052 | **0.041** | 0.078 | 3.12 | **1.12** |
| Qwen3.5-4B-4bit hybrid (500 tok) | 0.0033 | **0.0025** | 0.0097 | 0.037 | **0.025** |

Bench scenarios: `kvarn-k4v2`, `kvarn-2` (`applerum bench run --scenarios ...`).

---

## Flash-MoE Expert Offloading

Flash-MoE extends LLM in a Flash to Mixture-of-Experts models by keeping only the router and shared experts in RAM while loading routed expert weights from SSD on demand.

### Enabling

Add to your `.env` file or pass as environment variables:

```bash
APPLERUM_FLASH_MOE=true
APPLERUM_FLASH_MOE_CACHE_BUDGET_EXPERTS=48
APPLERUM_FLASH_MOE_IO_THREADS=32
```

### How It Works

```
Token arrives at MoE layer
         │
         ▼
  Router (gate) selects top-K experts  ← stays in RAM
         │
         ▼
  Check expert LRU cache (per-layer)
   ├─ Hit → Use cached expert weights
   └─ Miss → Load from SSD (parallel pread)
         │
         ▼
  Compute expert outputs (gather_mm / gather_qmm)
         │
         ▼
  Weight by router scores and sum
         │
         ▼
  Update LRU cache with used experts
```

- **Expert cache**: Thread-safe per-layer LRU with configurable budget (default 48 experts per layer)
- **Parallel I/O**: Expert weights loaded via parallel `pread()` on a thread pool
- **Supported architectures**: DeepSeek-V3, Kimi-K2.5, gpt-oss, Qwen3-Next MoE, MiniMax models

### Configuration

| Setting | Default | Description |
|---|---|---|
| `APPLERUM_FLASH_MOE` | `false` | Enable Flash-MoE |
| `APPLERUM_FLASH_MOE_CACHE_BUDGET_EXPERTS` | `48` | Experts cached per layer (LRU eviction) |
| `APPLERUM_FLASH_MOE_IO_THREADS` | `32` | Parallel I/O threads for expert loading |

### Constraints

- **NOT compatible with distributed inference** — expert weights cannot be correctly sharded across ranks (each rank would independently load experts, causing `all_sum` to produce incorrect results)
- Experts must be pre-bundled to SSD with layout metadata (`flash_moe_layout.json`)
- NVMe SSD strongly recommended for I/O throughput

### Edge0 latent-MoE packs

[Edge0](https://huggingface.co/Edge0) models such as `Edge0/Edge0-145B-q3k` are Qwen3.8-Flash-Next with every layer's routed experts rebuilt as *latent* experts: a shared per-group projection maps the hidden state down to a narrower width, the expert runs there, and a second shared projection maps the result back. They are published as a "strata pack" (raw expert records, a GGUF skeleton and a GGUF n-gram table), not as an MLX checkpoint.

applerum serves these packs directly:

```bash
applerum models pull Edge0/Edge0-145B-q3k
applerum chat Edge0/Edge0-145B-q3k
```

- **Conversion is automatic and in place.** After the download, applerum writes a `config.json`, the trunk and vision weights (`model-*.safetensors`, about 7 GiB), a tokenizer and a `flash_moe/` directory (about 4 GiB) into the pack's own directory. It takes about a minute.
- **Nothing is re-quantized.** The routed experts (`experts.bin`, 37 GiB) and the n-gram table (`ple-fp8.gguf`, 48 GiB) are read from the pack's files as they are; the trunk's 8-bit weights are repacked losslessly.
- **Flash-MoE is always on for these models** — `flash_moe: true` is not needed. `flash_moe_cache_budget_experts` and `flash_moe_io_threads` apply as usual; one cached expert is about 1.6 MB, so the default budget of 48 per layer is about 3.7 GiB.
- **Speculative decoding with the pack's draft head.** The pack's MTP head (`mtp/`) is converted too. When a text request runs without the prompt cache, it is decoded speculatively: the head proposes the next tokens and the model verifies them in one pass. The output is still the model's own; with sampling the output distribution is preserved. By default the prompt cache takes priority (see `APPLERUM_EDGE0_DRAFT_OVER_PROMPT_CACHE`).
- **Images and tool calls work** when the pack ships its vision projector (`mmproj-*.gguf`).

| Setting | Default | Description |
|---|---|---|
| `APPLERUM_EDGE0_PROJECTION_BITS` | `4` | Use the pack's 4- or 8-bit shared projections. 4-bit is what Edge0's own Metal build uses; 8-bit needs about 1.8 GiB more RAM and is slower. Changing it re-converts the pack on next load. |
| `APPLERUM_EDGE0_DRAFT_HEAD` | `true` | Load the pack's draft head and decode speculatively when a request is eligible. |
| `APPLERUM_EDGE0_DRAFT_OVER_PROMPT_CACHE` | `false` | Drafting and the prompt cache cannot share a request. By default the cache wins, so multi-turn chats re-read only the new tokens (measured: 22 tokens in 2 s instead of 1,362 in 23 s) and decode at the non-speculative rate. Set to `true` to draft on every eligible request and re-read the whole conversation each turn instead. |
| `APPLERUM_EDGE0_DRAFT_BLOCK_SIZE` | `3` | Tokens verified per model pass (one certain token plus this many minus one drafts). |

Measured on a 24 GB M5 with `Edge0/Edge0-145B-q3k`, default settings:

| | |
|---|---|
| Memory after load | about 10 GiB |
| Memory while generating | about 14.3 GiB |
| Decode, greedy | about 5.9 tokens/s; about 7 when drafting |
| Decode, default sampling, drafting | about 6.2 tokens/s |
| Prompt processing | about 48 tokens/s |

This is well below the figures Edge0 publishes for its own engine on larger machines. On 24 GB the limit is memory, not compute: about a third of expert lookups miss the cache and each miss is a 1.6 MB disk read. Raising `flash_moe_cache_budget_experts` only helps while total memory stays comfortably below what the machine has free — on this machine 64 was already slower than 48, and 96 ran out of GPU memory.

Limitations:

- Disk: the pack is 99 GiB and conversion adds about 10 GiB.
- Only `Q3_K` + `IQ4_NL` packs (the `-q3k` repositories) are supported, not the `-NVFP4` ones.
- A pack that ships only one of the two projection files is converted with that one, whatever `APPLERUM_EDGE0_PROJECTION_BITS` says (a warning is logged).
- Speculative decoding is skipped for requests that use the prompt cache (unless `APPLERUM_EDGE0_DRAFT_OVER_PROMPT_CACHE=true`), carry images, a JSON grammar/schema or an Anthropic thinking budget, or run with `kv_cache_quant`. While it is active, repetition penalty is not applied.
- Greedy output with the draft head is not guaranteed to be token-identical to output without it: verifying several tokens in one pass rounds differently from one-at-a-time decoding, which can flip a near-tie.
- The pack's `profile.bin` (a static ranking of "hot" experts) is not used. On recorded routing it predicted actual expert use barely better than chance, while the recency cache is close to the best a fixed set could do.
- Not compatible with distributed inference, LoRA adapters or `weight_quant`.

---

## Benchmarking

applerum includes a built-in benchmarking suite for measuring inference performance and running functional tests.

### Running Benchmarks

```bash
# Run all scenarios with default model
applerum bench run

# Run with a specific model
applerum bench run --model qwen3:8b

# Run specific scenarios only
applerum bench run --scenarios throughput,latency

# Override max tokens for all scenarios
applerum bench run --model qwen3:8b --max-tokens 200
```

Results are saved to `~/.applerum/bench/runs/` by default.

### Comparing Runs

```bash
# Compare two runs by timestamp
applerum bench compare 20260401T120000Z 20260402T150000Z

# Compare by path
applerum bench compare ~/.applerum/bench/runs/run1 ~/.applerum/bench/runs/run2
```

### Listing Past Runs

```bash
applerum bench list
```

---

## macOS Service Management

applerum can run as a macOS launchd service that starts automatically on login and restarts on crash.

### Install

```bash
applerum service install
```

This creates a launchd plist at `~/Library/LaunchAgents/com.dpalmqvist.applerum.plist` with:

- **RunAtLoad**: starts when the plist is loaded (and on login)
- **KeepAlive**: restarts if the process exits
- **Environment**: forwards all current `APPLERUM_*` environment variables
- **Logs**: writes to `~/.applerum/applerum.log`

### Check Status

```bash
applerum service status
```

Runs `launchctl list com.dpalmqvist.applerum` to show the service state.

### Uninstall

```bash
applerum service uninstall
```

Stops the service and removes the plist file.

### Viewing Logs

```bash
tail -f ~/.applerum/applerum.log
```

---

## Troubleshooting

### "Model not found" Errors

When you see `Model 'X' not found`, the model name isn't in the registry. Fix by:

1. **Add a mapping** to `~/.applerum/models.json`:
   ```json
   {"my-model:latest": "mlx-community/Model-Repo-Name"}
   ```

2. **Use a HuggingFace path directly**:
   ```bash
   curl http://localhost:11434/api/generate -d '{
     "model": "mlx-community/Qwen2.5-3B-Instruct-4bit",
     "prompt": "Hello"
   }'
   ```

### Metal GPU Crashes / Out of Memory

applerum checks Metal GPU memory after loading and rejects models that exceed `APPLERUM_MEMORY_LIMIT_FRACTION` (default: 75% of system RAM) with HTTP 503.

If you still experience issues:

1. **Use a smaller model** — try 4-bit quantized models instead of 8-bit or 16-bit
2. **Increase the limit** — `APPLERUM_MEMORY_LIMIT_FRACTION=0.85` if you have headroom
3. **Try flash inference** — enable LLM in a Flash for models that barely exceed memory (`APPLERUM_FLASH=true`)
4. **Free memory** — close other GPU-heavy applications
5. **Check logs** — `~/.applerum/applerum.log` if running as a service

### Model Won't Unload / Memory Pressure

Models stay loaded based on `APPLERUM_DEFAULT_KEEP_ALIVE`:

| Value | Behavior |
|---|---|
| `5m` (default) | Unload after 5 minutes idle |
| `0` | Unload immediately after use |
| `-1` | Never unload |

**Force unload:**

```bash
curl -X POST http://localhost:11434/api/unload -d '{"model": "llama3.2:latest"}'
```

**Check loaded models:**

```bash
curl http://localhost:11434/api/ps
```

The `active_refs` field shows active requests. Models with `active_refs > 0` cannot be unloaded.

### Context Window Limits

If responses are cut off:

1. Shorten your prompt — remove old messages from the conversation
2. Use a model with larger context (some support 32K+ tokens)
3. Check the model's documentation for its actual context limit

### Tool Calling Not Working

Tool calling requires:

1. A model with tool calling capability (Qwen 2.5+, Llama 3.1+, Mistral Nemo)
2. Tools passed in the request
3. A chat template that supports tools

If the template doesn't natively support tools, applerum falls back to injecting tool descriptions into the system message. Check the model's chat template on HuggingFace.

### Distributed Inference Issues

**Worker fails to connect to sideband:**
The worker retries for up to 120s. Check that the sideband server starts before uvicorn in the coordinator log:
```
Distributed coordinator listening on 0.0.0.0:32400
```

**Ring init hangs:**
Both coordinator and worker must call `mx.distributed.init()` within each other's ~31s retry window. Ensure `MLX_RANK` and `MLX_HOSTFILE` are set correctly.

**Worker shows `errno 32` (EPIPE):**
The coordinator crashed, breaking the ring socket. Check the coordinator log for the root cause (usually Metal GPU timeout or OOM).

**Model mismatch crash:**
The worker pre-loads the hostfile model. Requesting a different model via the API causes `all_sum` tensor shape mismatches. Always request the model specified in the hostfile.

**Metal GPU timeout on large models:**
After `model.shard()`, weights are automatically materialized before inference. If you still see timeouts, the model may be too large for available combined GPU memory.

### Inference Queue Timeout (HTTP 503)

If the server returns HTTP 503 with `Retry-After`, the inference lock is held by another request. This happens under high concurrency since applerum uses a single inference lock for Metal stability.

Solutions:
- Wait and retry (respect the `Retry-After` header)
- Increase `APPLERUM_INFERENCE_QUEUE_TIMEOUT` for longer waits
- Reduce concurrent requests

### Flash Inference Issues

**"Model not prepared for flash":**
Run `applerum flash prepare <model>` before enabling flash inference.

**Slow inference with flash:**
- Increase `APPLERUM_EXPERIMENTAL_FLASH_IO_THREADS` for faster SSD reads
- Increase `APPLERUM_EXPERIMENTAL_FLASH_CACHE_BUDGET_NEURONS` to keep more neurons in RAM
- Ensure you're using an NVMe SSD, not a SATA drive

**Inaccurate outputs with flash:**
- Lower `APPLERUM_FLASH_SPARSITY_THRESHOLD` to load more neurons per layer
- Increase `APPLERUM_FLASH_MIN_ACTIVE_NEURONS`
- Re-prepare the model with `--rank 256 --samples 512` for better predictors

---

## Model Compatibility

| Model Family | Chat | Tools | Thinking | Vision |
|---|---|---|---|---|
| Qwen 2.5 | Yes | Yes | No | No |
| Qwen 3 / 3.5 / 3.6 | Yes | Yes | Yes | Yes (3.5 VLM) |
| Llama 3.1 / 3.2 | Yes | Yes | No | No |
| Mistral / Nemo | Yes | Yes | No | No |
| DeepSeek (V3 / V3.2) | Yes | Yes | No | No |
| GLM-4.5 / 4.6 | Yes | Yes | No | No |
| MiniMax | Yes | Yes | No | No |
| gpt-oss (Harmony) | Yes | Yes | Yes | No |
| Gemma 2 / 3 | Yes | No | No | No |
| Gemma 4 | Yes | Yes | Yes | Yes |
| GigaChat 4 | Yes | Yes | Yes | No |
| Inkling 2 Mini | Yes | Yes | Yes | Yes |
| Step-3.5 | Yes | Yes | No | No |
| Phi 3 | Yes | No | No | No |
| LLaVA / other mlx-vlm VLMs | Yes | No | No | Yes |

Notes:

- **Tools** cover the native tool-call formats parsed by `engine/tool_parser.py` (see [Tool Call Parsing](#tool-call-parsing)); whether a given checkpoint actually emits them still depends on its chat template.
- **Thinking** is exposed for templates with a `<think>` channel (Qwen 3+), the gpt-oss Harmony `analysis` channel, and Gemma 4's `<|channel>thought` state machine.
- **GigaChat 4** (`ai-sage/GigaChat4-37B-A4B`) needs an MLX conversion, for example `Xylolabs/GigaChat4-37B-A4B-MLX-4bit` (22 GB). No mlx-lm release ships the architecture; applerum carries its own module, so nothing has to be copied into mlx-lm and the repo's bundled Python files are never executed. The MTP head and the DFlash2 drafter are not used.
- **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`, 20 GB) loads from the original checkpoint through mlx-vlm; no conversion is needed. Thinking is set by an effort level, not a switch. The per-model `reasoning_effort` in `models.json` takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` (the template's default is `high`). A request that switches thinking off (`think: false`, `reasoning_effort: "none"`) gets `none`, at which the model may still think briefly; a request can't pick another level. Thinking, text and tool calls arrive as separate fields on every API. `thinking.budget_tokens` is not enforced (the tokenizer has no think markers). Text chats reuse the KV cache between turns; requests with images prefill in full. The bundled draft head is not used. MLX conversions made with the mlx-lm pull request have not been tested.
- **Vision** is auto-detected from `config.json` and routed through mlx-vlm. Gemma 4 (VLM + tools + images) and LLaVA are verified end-to-end. Qwen 3.5 text towers with `linear_attention` deliberately route through mlx-lm instead — the mlx-vlm path crashes with a Metal stream error on that hybrid.

Check a model's chat template on HuggingFace to verify feature support. Models from the [mlx-community](https://huggingface.co/mlx-community) organization are pre-converted to MLX format and work best.

---

## File Reference

| Path | Purpose |
|---|---|
| `~/.applerum/` | Configuration root directory |
| `~/.applerum/models.json` | Model name -> HuggingFace path mappings |
| `~/.applerum/aliases.json` | Model aliases |
| `~/.applerum/models/` | Downloaded model files |
| `~/.applerum/mcp.json` | MCP server configuration (chat) |
| `~/.applerum/skills/` | Skill markdown files (chat) |
| `~/.applerum/plans/` | Conversation plans (chat) |
| `~/.applerum/cache/kv/` | Disk-based KV cache |
| `~/.applerum/bench/runs/` | Benchmark run results |
| `~/.applerum/shards/` | Pre-sharded model weights (distributed) |
| `~/.applerum/hostfile.json` | Distributed inference hosts |
| `~/.applerum/applerum.log` | Service logs |
| `~/.applerum/worker-*.log` | Distributed worker logs |
| `~/Library/LaunchAgents/com.dpalmqvist.applerum.plist` | launchd service definition |

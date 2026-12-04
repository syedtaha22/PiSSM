# PiSSM

Distributed CPU inference for state space models and transformers on clusters of small edge
devices such as the Raspberry Pi 5.

PiSSM runs language models with no GPU and little memory. A native engine written in C++
quantizes weights to 8 or 4 bits and runs them on NEON or AVX2 kernels. An orchestrator splits a
model that does not fit one device across several devices as a pipeline, and a web dashboard and
an HTTP API serve generation.

## Supported models

| Family | Architectures | Examples |
|--------|---------------|----------|
| State space | `mamba`, `falcon_mamba` | state-spaces/mamba-130m-hf, mamba-2.8b-hf, Falcon-Mamba |
| Transformer | `llama`, `mistral`, `qwen2` | TinyLlama, SmolLM2, Llama 3.x, Mistral 7B, Qwen2.5 |

Transformers use grouped-query attention, rotary embeddings (default, linear and Llama 3
scaling), attention biases and tied embeddings. A config the engine cannot run exactly, such as
an unsupported rotary scaling or partial rotary embeddings, is rejected with an error that names
the problem.

Weights load from safetensors files, either a single file or a sharded checkpoint, stored as
float32, float16 or bfloat16.

## Features

- **Quantization.** Weights are stored as `q8` (default), `q4`, `f16` or `f32`. A 130M parameter
  Mamba takes 145 MB as `q8` instead of 517 MB.
- **Weight cache.** Quantized weights are cached per layer and mapped read-only on later loads,
  which makes reloads fast and keeps weights reclaimable by the kernel.
- **Native kernels.** Integer dot products use NEON `sdot` on aarch64 and AVX2 on x86. The
  engine is compiled on the device that runs it, so it uses the widest instructions available.
- **No framework on the device.** Workers need Python, NumPy and a C++ compiler. PyTorch is not
  required.
- **Memory-aware dispatch.** The orchestrator estimates each shard's weights, session state and
  scratch memory and uses the fewest nodes that fit. Each shard is admitted by its worker only
  if it fits the worker's memory budget.
- **Worker-driven generation.** The first worker runs the whole token loop and streams tokens to
  the orchestrator, so a token costs no round trip to the orchestrator.
- **Prefix cache.** Workers keep the state of finished generations, so a chat that resends its
  history processes only the new tokens.
- **Pipelined prefill.** A long prompt is processed in chunks that move through the workers
  concurrently, so every worker computes at the same time.
- **Speculative decoding.** Repeated text such as code, lists and quotations is drafted from
  earlier tokens and verified in one pass over the weights. The output is identical to plain
  decoding for every sampler.
- **Small messages.** The last stage samples the next token itself, so a token id travels back
  instead of logits. Activations between stages can be sent as float16.
- **Failover.** If a worker is lost while serving, the orchestrator plans the model again on the
  remaining nodes and resumes the generation from the tokens produced so far.
- **Concurrent requests.** Each request is a session with its own state. Decode steps from
  different sessions are merged into one pass over the weights.
- **Sampling.** Temperature, top-k, top-p, min-p, repetition penalty, seeds and stop strings.
- **OpenAI-compatible API.** `/v1/completions` and `/v1/chat/completions` with streaming, using
  the model's own chat template, so existing client libraries and chat front ends can connect.
- **Validation and limits.** Checksummed activations, validated weight files, optional weight
  digests, request limits and memory admission control.
- **Operations.** Health probes, Prometheus metrics, graceful shutdown and session reclamation.

## Architecture

```mermaid
flowchart TB
    subgraph UserLayer["Clients"]
        WEB["Web dashboard"] ~~~ CLI["curl, scripts"]
    end

    UserLayer -->|"HTTP (FastAPI)"| ORCH

    subgraph ORCH["Orchestrator"]
        REG["Node registry<br/>(heartbeats)"]
        DISP["Dispatcher<br/>(memory aware)"]
        PIPE["Pipeline runner<br/>(sessions)"]
        REG ~~~ DISP ~~~ PIPE
    end

    ORCH -->|"Generate"| W1
    W1["Worker 1<br/>layers 0-23"] -->|"activations"| W2["Worker 2<br/>layers 24-47"]
    W2 -->|"sampled tokens"| W1
    W1 -->|"token stream"| ORCH
```

Each worker holds a contiguous range of layers in a native shard. The orchestrator sends the
request to the first worker, which runs the generation: it passes activations to the next
worker, the last worker samples a token and reports it back to the first worker, and the first
worker streams the tokens to the orchestrator. A model that fits one device runs on that device
alone with no network hop between tokens.

## Hardware

Designed for 6 Raspberry Pi 5 units with 4 GB RAM each on Gigabit Ethernet, and tested on
x86-64 Linux. Any aarch64 or x86-64 Linux machine with a C++ compiler works.

## Getting started

### Prerequisites

- Python 3.11 or later
- CMake and a C++17 compiler (on Raspberry Pi OS: `sudo apt install build-essential cmake`)
- Node.js 18 or later and npm, only to build the web dashboard

### Install

```bash
git clone https://github.com/syedtaha22/PiSSM.git
cd PiSSM

python3 -m venv .venv
source .venv/bin/activate

make setup
```

`make setup` generates the protocol stubs, installs the package and compiles the engine for the
machine it runs on. The compiled library is cached by a hash of the sources and the CPU's
feature flags. Add `make dashboard` to build the web dashboard.

### Try it on one machine

Create a small random model so nothing needs to be downloaded:

```bash
python scripts/make_synthetic_checkpoint.py mamba-tiny checkpoints/synth-mamba-tiny
```

Start an orchestrator and a worker:

```bash
python -m orchestrator.server
python -m worker.daemon --orchestrator 127.0.0.1:50051 --node-id local
```

Open `http://localhost:8080`, or use the API:

```bash
curl -s localhost:8080/models/synthetic-mamba-tiny/load -X POST
curl -s localhost:8080/infer -H 'Content-Type: application/json' \
    -d '{"model_name": "synthetic-mamba-tiny", "input": "hello", "max_new_tokens": 16}'
```

### Run a cluster

On the orchestrator machine:

```bash
python -m orchestrator.server
```

This listens on port 50051 (gRPC, for workers) and port 8080 (HTTP). On each worker:

```bash
python -m worker.daemon --orchestrator <orchestrator-ip>:50051 --node-id <name>
```

A node's address is detected automatically and a wired connection is preferred over Wi-Fi. Use
`--ip <address>` to choose one. Workers rejoin the cluster on their own after a restart.

### Model manifests

Every manifest in `manifests/` is registered when the orchestrator starts. A manifest only needs
a name and a checkpoint:

```yaml
name: tinyllama-1.1b
arch: llm-transformer     # mamba | llm-transformer | auto (default)
checkpoint: TinyLlama/TinyLlama-1.1B-Chat-v1.0   # repo id or local directory
quant: q8                 # f32 | f16 | q8 | q4 (default q8)
max_context: 2048         # longest sequence a session may reach
```

| Field | Meaning |
|-------|---------|
| `name` | Letters, digits, dots, dashes and underscores, up to 64 characters |
| `checkpoint` | Hugging Face repo id or local directory with `config.json` and weights |
| `arch` | Read from the config when `auto`. A mismatch is reported at load time |
| `tokenizer` | Repo id, file or directory. Defaults to the checkpoint's `tokenizer.json` |
| `quant` | Weight storage format |
| `max_context` | Context bound, capped by the model's own limit |
| `wire_dtype` | `f32` (default) or `f16` for activations between workers |
| `sha256` | Map from weight file name to the digest it must match |
| `layers`, `hidden_dim`, `state_dim` | Optional. Checked against the config when given |

### HTTP API

| Route | Purpose |
|-------|---------|
| `GET /nodes`, `GET /models`, `GET /topology` | Cluster state |
| `POST /models`, `DELETE /models/{name}` | Register or remove a manifest |
| `POST /models/{name}/load`, `/redistribute` | Load a model, or plan it again on the nodes |
| `GET /models/{name}/status` | `not_loaded`, `loading`, `ready` or `error` |
| `POST /infer` | Generate text, buffered or streamed as newline-delimited JSON |
| `POST /v1/completions`, `/v1/chat/completions`, `GET /v1/models` | OpenAI-compatible interface |
| `GET /cluster/health` | Memory, sessions and model state reported by each worker |
| `GET /health/live`, `/health/ready`, `/metrics` | Probes and Prometheus metrics |

A generation request accepts `max_new_tokens`, `temperature`, `top_k`,
`top_p`, `min_p`, `repetition_penalty`, `seed`, `stop`, `stream`, `speculate_k` (tokens to draft
ahead, 0 to 8, default 4) and `prefix_cache` (default true).

The OpenAI-compatible routes take the standard request fields (`model`, `messages` or `prompt`,
`max_tokens`, `temperature`, `top_p`, `stop`, `stream`, `seed`) plus `top_k`, `min_p`,
`repetition_penalty`, `speculate_k` and `prefix_cache`. One choice per request is supported,
and `logprobs` and the presence and frequency penalties are accepted but not applied. Point a
client at it with:

```bash
export OPENAI_BASE_URL=http://<orchestrator-ip>:8080/v1
export OPENAI_API_KEY=unused
```

## Documentation

- [docs/PERFORMANCE.md](docs/PERFORMANCE.md): engine design, memory model and measurements
- [docs/SRS.md](docs/SRS.md): requirements specification
- [CONTRIBUTING.md](CONTRIBUTING.md): working on PiSSM

---

## Development

### Stack

| Component | Technology |
|-----------|------------|
| Inference engine | C++17 with a C interface (AVX2, NEON), built with CMake |
| Weights | Memory-mapped safetensors, quantized on load |
| Inter-node | gRPC and Protocol Buffers |
| Orchestrator API | FastAPI and uvicorn |
| Tokenization | Hugging Face `tokenizers` |
| Web dashboard | React (Next.js) |
| Config | YAML |

### Dev setup

```bash
pip install -e ".[dev]"
make proto
make test
```

Install `pip install -e ".[reference]"` as well to run the tests that compare the engine with
the PyTorch reference implementations. Those tests are skipped when PyTorch is absent.

### Benchmarks

```bash
make bench MODEL=mamba-130m
```

This writes a synthetic checkpoint of a real model's shape and measures load time, resident
memory, prefill and decode throughput for each quantization. See `inference/synthetic.py` for
the model names. `scripts/benchmark_network.py` measures round-trip latency and throughput to a
running worker.

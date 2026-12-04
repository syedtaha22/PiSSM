# Software Requirements Specification
## Distributed SSM Inference System on Raspberry Pi Cluster

**Version:** 0.3  
**Status:** Draft  

---

## 1. Introduction

### 1.1 Purpose

This document specifies the requirements for a distributed inference system that runs State Space Models (SSMs) and compatible architectures across a cluster of Raspberry Pi 5 nodes. The system handles model sharding, node orchestration, fault tolerance, and user interaction through both a terminal UI and a web interface.

### 1.2 Scope

The system, referred to hereafter as **PiSSM**, enables a user to submit a trained model checkpoint and a manifest file, and have inference executed across the cluster transparently. The user is never required to write code or understand the sharding decisions. The system targets SSM architectures (S4, Mamba) as primary targets and smaller transformer-based LLMs as a secondary target where cluster memory permits.

PiSSM does not handle model training. It is purely an inference platform.

### 1.3 Definitions

| Term | Meaning |
|------|---------|
| Node | A single Raspberry Pi 5 unit in the cluster |
| Orchestrator | The node (or process) responsible for dispatch, topology management, and routing |
| Worker | Any node running the inference daemon and accepting work assignments |
| Manifest | A user-provided YAML file describing a model's architecture and checkpoint location |
| Shard | A contiguous group of model layers assigned to a single worker node |
| Pipeline parallel | Execution where each node processes a different layer group sequentially |
| Topology | The current assignment of model shards to worker nodes |

### 1.4 Constraints

- Hardware: 6x Raspberry Pi 5B, 4 GB RAM each, 20 GB SD storage each
- Network: Gigabit Ethernet (~125 MB/s inter-node bandwidth)
- Inference only: no training, no gradient computation
- No GPU: all computation runs on the CPU
- User-facing interfaces: Textual TUI and React WebUI
- Orchestration language: Python. Compute kernels: C, compiled on the device that runs them
- Inter-node communication: gRPC with Protocol Buffers

---

## 2. System Overview

### 2.1 Architecture

PiSSM follows a coordinator-worker architecture. One node is designated the orchestrator at startup (or elected if the primary fails). All other nodes run the worker daemon. The orchestrator exposes a FastAPI HTTP server consumed by both the TUI and WebUI. Workers expose gRPC endpoints consumed by the orchestrator.


```mermaid
flowchart TB

    subgraph UserLayer["User Layer"]
        TUI["Textual TUI"] ~~~ WEB["React WebUI"]
    end

    UserLayer --> |"HTTP (FastAPI)"| ORCH

    subgraph ORCH["Orchestrator Node"]
        REG["Node Registry<br/>(heartbeat)"] ~~~ DISP["Dispatch Engine"] ~~~ MODEL["Model Registry"]
    end

    ORCH -->|"gRPC"| W1
    ORCH -->|"gRPC"| W2
    ORCH -->|"gRPC"| W3

    W1["Worker 1 (daemon)"]
    W2["Worker 2 (daemon)"]
    W3["Worker 3 (daemon)"]
```


### 2.2 Model Support

PiSSM supports models conforming to the following architectures:

- **Mamba** (primary): SSM with selective state spaces, based on the Gu & Dao 2023 formulation,
  including the Falcon-Mamba variant
- **S4** (primary): Linear State Space Layers as described in Gu et al. 2021
- **Transformer LLMs** (secondary): the Llama family (Llama, Mistral, Qwen2, TinyLlama, SmolLM2)
  with grouped-query attention, rotary embeddings and attention biases, subject to cluster memory
  availability

A configuration that the engine cannot run exactly is rejected with an error that names the
unsupported feature.

Support for a new architecture requires implementing one engine kernel and one tensor mapping.
This is transparent to the user.

### 2.3 Model Manifest

Users describe their model using a YAML manifest. The system reads this file to select the correct loader and dispatch strategy.

```yaml
name: mamba-370m
checkpoint: state-spaces/mamba-370m-hf   # repo id or local directory
arch: mamba              # mamba | llm-transformer | auto (default)
quant: q8                # f32 | f16 | q8 | q4 (default q8)
max_context: 2048        # longest sequence a session may reach
wire_dtype: f32          # f32 | f16, activations between nodes
tokenizer: EleutherAI/gpt-neox-20b   # defaults to the checkpoint's tokenizer.json
sha256:                  # optional, weight file digests
  model.safetensors: 0123abcd...
```

The user provides the manifest and checkpoint. The architecture, layer count and dimensions are
read from the checkpoint's config. The system handles everything else.

---

## 3. Functional Requirements

### 3.1 Node Management

- **FR-NM-01:** Each worker node shall broadcast a heartbeat to the orchestrator at a configurable interval (default: 2 seconds).

- **FR-NM-02:** The orchestrator shall maintain a live node registry tracking each node's identity, available RAM, and last heartbeat timestamp.

- **FR-NM-03:** A node that misses three consecutive heartbeats shall be marked as unavailable and excluded from dispatch decisions.

- **FR-NM-04:** The orchestrator shall support listing all nodes with their current status via the TUI command `listn` and the WebUI dashboard.

- **FR-NM-05:** Nodes shall automatically rejoin the cluster upon restart without manual intervention.

### 3.2 Model Registry

- **FR-MR-01:** The system shall maintain a registry of submitted models, storing the manifest, checkpoint path, and compilation status.

- **FR-MR-02:** A user shall be able to submit a model via `compile <manifest.yaml>` (TUI) or the WebUI upload form.

- **FR-MR-03:** The system shall validate the manifest on submission, reporting clear errors for missing fields or unsupported architecture values.

- **FR-MR-04:** A user shall be able to list registered models via `ls models` (TUI) or the WebUI model list.

- **FR-MR-05:** A user shall be able to delete a registered model.

### 3.3 Dispatch Engine

- **FR-DE-01:** On receiving a run request, the orchestrator shall query available RAM across all live nodes.

- **FR-DE-02:** The dispatch engine shall apply the following rules in order:

  - **Rule 1 (Single node):** If the quantized model, its session state and its scratch memory fit within 80 percent of the available RAM of the node with the most free memory, assign it to that node. No sharding.
  - **Rule 2 (Layer parallel, K nodes):** Otherwise use the smallest K (K $\leq$ live nodes) for which the layers can be split into K contiguous groups that each fit their node, sized in proportion to node memory. Execute as a pipeline: node i receives activations from node i-1.
  - **Rule 3 (Quantization):** The weight format is chosen in the manifest. When the model does not fit, the error states which lower-precision formats would.
  - **Rule 4 (Rejection):** If no valid dispatch exists, return a clear error stating required versus available cluster memory.

- **FR-DE-03:** The dispatch decision and resulting topology shall be recorded and viewable by the user.

- **FR-DE-04:** The topology shall be inspectable and manually overridable via `vim topology.yaml` (TUI) or the topology editor (WebUI).

- **FR-DE-05:** The orchestrator shall compute shard assignments from the model's configuration alone. Each worker shall read only the weight data for the tensors its own assignment owns.

### 3.4 Inference Execution

- **FR-IE-01:** The system shall accept user input appropriate to the model's `input_type` (text prompt, numeric array, or audio file path).

- **FR-IE-02:** For text input, the system shall run the associated tokenizer before passing data to the first worker shard.

- **FR-IE-03:** For timeseries or audio input, the system shall normalize and chunk the input to the model's configured sequence length.

- **FR-IE-04:** Pipeline execution shall pass activations between worker nodes via gRPC. Each node processes its assigned shard and forwards output to the next.

- **FR-IE-05:** The final node shall sample the next token and return only its identifier to the first node, which streams the tokens to the orchestrator. The orchestrator returns text to the user interface.

- **FR-IE-06:** Inference latency (end-to-end) and per-node execution time shall be recorded for every request.

- **FR-IE-07:** A generation request shall accept sampling settings (temperature, top-k, top-p, min-p, repetition penalty, seed) and stop strings. A fixed seed shall make sampling repeatable.

- **FR-IE-08:** The system shall serve several generations at the same time. Each generation shall hold its own state on every node, and that state shall be released when the generation ends, fails or is abandoned.

- **FR-IE-09:** The result of a generation shall not depend on how its tokens are grouped into chunks or on which other generations share a forward pass.

- **FR-IE-10:** The system shall offer an OpenAI-compatible interface for completions and chat, building chat prompts from the model's own chat template.

- **FR-IE-11:** The first node shall run the token loop of a generation, so that no message to the orchestrator is needed per token.

- **FR-IE-12:** The system shall be able to draft several tokens ahead from repeated text and verify them in one pass. The generated tokens shall be identical to those of decoding one token at a time, for every sampler.

- **FR-IE-13:** A prompt that crosses several nodes shall be processed as chunks that move through the nodes concurrently.

- **FR-IE-14:** A node shall be able to keep the state of a finished generation, so that a later prompt with the same prefix processes only the tokens after it. The result shall be identical to processing the whole prompt, and a node that lost the state shall cause the generation to start over without it.

### 3.5 Fault Tolerance

- **FR-FT-01:** If a worker node becomes unavailable during an active inference request, the orchestrator shall detect the failure and abort the current request with an informative error.

- **FR-FT-02:** The orchestrator shall immediately attempt to re-dispatch the same request to remaining live nodes using the dispatch rules. If no valid dispatch exists, the error is surfaced to the user.

- **FR-FT-03:** The node registry shall be updated immediately upon failure detection. Subsequent requests will not be dispatched to the failed node.

- **FR-FT-04:** Recovery of a failed node shall be automatic upon reconnection.

### 3.5.1 Input validation and resource limits

- **FR-SEC-01:** Every message field received from another node or a client shall be validated before use, including tensor shape, size and checksum, token identifiers, sampling parameters and layer ranges.

- **FR-SEC-02:** Weights shall be read only from safetensors files whose headers are validated, and a manifest shall be able to pin a SHA-256 digest per weight file.

- **FR-SEC-03:** A worker shall admit a shard only if its estimated memory fits the worker's memory budget, and shall bound sessions, context length and message size.

### 3.6 TUI (Textual)

- **FR-TUI-01:** The TUI shall launch as a standalone terminal application and connect to the orchestrator's HTTP API.

- **FR-TUI-02:** The TUI shall support the following commands:

    | Command | Description |
    |---------|-------------|
    | `listn` | List all nodes with status and available RAM |
    | `ls models` | List registered models |
    | `compile <manifest.yaml>` | Submit a model manifest |
    | `run <model_name> "<input>"` | Run inference on a registered model |
    | `vim topology.yaml` | Open topology file in editor |
    | `status` | Show cluster summary |
    | `logs [node_id]` | Tail inference logs |

- **FR-TUI-03:** The TUI shall display a persistent status bar showing live node count and cluster RAM utilization.

- **FR-TUI-04:** The TUI shall display inference output and timing results inline after a `run` command completes.

### 3.7 WebUI

- **FR-WUI-01:** The WebUI shall be served by the orchestrator and accessible at `http://<orchestrator-ip>:8080` from any device on the local network.

- **FR-WUI-02:** The WebUI shall provide a dashboard showing node status, cluster RAM, and recent inference history.

- **FR-WUI-03:** The WebUI shall allow model submission via a file upload form accepting a manifest YAML and checkpoint file.

- **FR-WUI-04:** The WebUI shall provide an inference panel where the user selects a registered model, enters input, and views output.

- **FR-WUI-05:** The WebUI shall display the active topology visually, showing which model shards are assigned to which nodes.

- **FR-WUI-06:** The WebUI shall display per-request benchmark data (latency, throughput, memory usage per node).

### 3.8 Benchmarking

- **FR-BM-01:** The system shall record for every inference request: total latency, per-node execution time, activation transfer time between nodes, and peak memory usage per node.

- **FR-BM-02:** The system shall expose a benchmark mode where the same input is run N times and aggregate statistics (mean, p50, p95, p99 latency) are reported.

- **FR-BM-03:** Benchmark results shall be exportable as CSV.

---

## 4. Non-Functional Requirements

- **NFR-01 (Performance):** End-to-end inference latency for Mamba-130M on a single node shall be under 5 seconds for a 512-token input at steady state.

- **NFR-02 (Reliability):** The system shall handle single-node failure without crashing the orchestrator or other workers.

- **NFR-03 (Portability):** All software shall run on Raspberry Pi OS (64-bit, Debian Bookworm base) without modification.

- **NFR-04 (Usability):** A user unfamiliar with the system shall be able to submit and run a model within 10 minutes using the WebUI, given a valid manifest and checkpoint.

- **NFR-05 (Observability):** All inter-node gRPC calls shall be logged with timestamps. Logs shall be accessible from both the TUI and WebUI.

- **NFR-06 (Scalability):** Orchestrator memory usage while dispatching a model shall not scale with that model's size - only with the number of tensors and workers involved. A model too large to fit in a single node's RAM shall still be dispatchable, provided each individual shard fits its assigned node.

- **NFR-07 (Memory efficiency):** Weights shall be stored at no more than 1.1 bytes per parameter in the default format, and a worker shall not need a machine learning framework to run a model.

- **NFR-08 (Resource safety):** A shard shall never be started in a way that exceeds the worker's memory budget, and a forward pass that produces a non-finite value shall be aborted without affecting other sessions.

- **NFR-09 (Operability):** Each node shall expose liveness and readiness checks and metrics, shall drain in-flight work on shutdown, and shall reclaim idle sessions.

---

## 5. System Interfaces

### 5.1 User Interfaces

- Textual TUI: terminal-based, connects to orchestrator via HTTP
- React WebUI: browser-based, served by orchestrator FastAPI at port 8080

### 5.2 Inter-node Interface

gRPC with Protocol Buffers. Core service definitions:

- `NodeService`: heartbeat, status reporting
- `InferenceService`: load shard, run a pipeline step, stream a generation, end a session, report health
- `RegistryService`: model registration, topology queries

### 5.3 External Interfaces

- Native inference engine (C++ with a C interface): quantized forward passes on CPU
- Safetensors: weight files
- Hugging Face tokenizers: text tokenization

---

## 6. Phased Delivery

### Phase 1: Cluster Foundation and Mamba Inference
Node daemon, heartbeat registry, gRPC skeleton, Mamba-130M inference on a single node, basic TUI shell.

### Phase 2: Distributed Inference and Interfaces
Layer-parallel sharding across multiple nodes, dispatch engine (Rules 1-4), Textual TUI feature-complete, WebUI dashboard and inference panel.

### Phase 3: Fault Tolerance and S4 Support
Node failure detection and re-dispatch, S4 loader, topology editor, benchmark mode.

### Phase 4: LLM Support, Quantization, and Research
TinyLlama/Phi-2 inference (subject to memory), int8 quantization, dynamic dispatch research prototype, benchmark suite for paper, paper writing.

---

## 7. Out of Scope

- Model training of any kind
- Multi-cluster or WAN deployment
- Model fine-tuning or weight modification
- Authentication, encryption and access control

---

## 8. Changelog

- [2026-11-22] - Added FR-IE-11 to FR-IE-14 and restated FR-IE-05. Reason: the first node runs the token loop, drafts and verifies tokens, pipelines prefill and keeps prefix state.

- [2026-11-21] - Added FR-IE-07 to FR-IE-10, FR-SEC-01 to FR-SEC-03 and NFR-07 to NFR-09, and restated FR-DE-02, FR-DE-05, FR-IE-05, the manifest format and the model support list. Reason: the engine runs transformers as well as state space models, quantizes weights, samples on the last node, and the cluster needs input validation and resource guarantees.

- [2026-08-09] - Added FR-DE-05 (metadata-only shard planning) and NFR-06 (Scalability). Reason: formalizes the fix for two production bugs (orchestrator memory exhaustion and oversized gRPC messages during model load) as requirements, so they can't regress unnoticed.

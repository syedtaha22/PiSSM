# Performance

This document explains where PiSSM's speed and memory savings come from, how to estimate them
for a model, and how to measure them.

## Where the time goes

Generating one token reads every weight of the model once. On a CPU without a GPU that read is
limited by memory bandwidth, so the throughput of single-token decoding is close to

```
tokens per second  =  effective memory bandwidth / bytes of weights read per token
```

Prefill processes many tokens per weight read and is limited by arithmetic instead. PiSSM
attacks both limits: fewer bytes per weight for decode, and integer SIMD with weight reuse for
prefill.

## Weight storage

| Format | Bytes per weight | Layout | Use |
|--------|------------------|--------|-----|
| `f32` | 4 | float | Reference, exact |
| `f16` | 2 | half | Half the memory, same kernels as float |
| `q8` | 1.0625 | int8 blocks of 32 with a half scale | Default, close to lossless |
| `q4` | 0.5625 | 4-bit blocks of 32 with a half scale | Smallest, some quality loss |

Large matrices are quantized. Norm weights, biases, the Mamba `A` and `D` parameters and the
convolution kernel stay in float32 because they are small and sensitive. In `q4` mode the
embedding and language model head, the Mamba `x_proj` and the attention key and value
projections stay in `q8`, and the Mamba time-step projection stays in `f32`. A tied embedding
and head are stored once on a node that holds both.

Activations are quantized to int8 per block of 32 values at run time, so the inner loop is an
integer dot product with one floating point multiply per block.

## Kernels

- **Dot products.** AVX2 uses `maddubs` and `madd`. aarch64 uses `sdot` when the CPU has the
  dot-product extension, and widening multiplies otherwise. A portable C++ version is used on
  other hosts. The NEON code is checked against the C reference on every host through an intrinsics
  emulation (`engine/tests/`).
- **Weight reuse in prefill.** A weight block is loaded and unpacked once and applied to four
  activation rows. The one-row form used in decode accumulates in the same order, so a token's
  result does not depend on how many tokens share its call.
- **Threads.** A persistent pool splits matrix rows across threads. Idle threads spin for 60
  microseconds and then sleep, so back-to-back matrix products inside a token step do not pay
  for wake-ups and an idle process uses no CPU.
- **Vector math.** The exponential, softplus and SiLU used by the selective scan, the gating and
  attention softmax are vectorized polynomial approximations with relative error near 1e-7.
- **Compiled for the device.** The engine is built with the host's own instruction set, so a
  Raspberry Pi uses NEON with the dot-product extension and a modern x86 machine uses AVX2.

## State space layers

A Mamba layer keeps a convolution window and a recurrent state whose size does not depend on how
long the context is. A session costs `layers x (d_conv - 1 + d_state) x d_inner x 4` bytes. The
convolution and the selective scan run across channels in parallel, with the state dimension
vectorized. Long prompts are processed in chunks of 64 tokens that carry the state forward, so
scratch memory does not grow with prompt length.

## Transformer layers

The key and value cache is stored in half precision, per session, sized for the context bound
at creation: `2 x layers x kv_heads x context x head_dim x 2` bytes. Grouped-query attention
shares each key/value head among several query heads. Prefill and decode share the same kernel,
and the cache is filled as tokens arrive.

## Pipeline and network

- Only the last token's hidden state goes through the final norm and language model head, so
  prefill does not compute logits for every prompt position.
- The last stage samples the next token, so a token id returns to the orchestrator and logits
  never cross the network.
- Activations between stages can be sent as float16 (`wire_dtype: f16`), which halves the
  prefill transfer. A decode step transfers `d_model x 4` bytes.
- Channels are persistent with keepalive, so a step does not pay for a connection handshake.
- A model on one node returns its result in the same call, without a callback.
- Concurrent decode steps on a worker are merged into one forward call of up to 16 sessions, so
  the weights are read once for all of them. When other sessions have just finished a step and are
  likely to send the next one, the scheduler waits up to 4 ms (`--batch-window-ms`) for them, so
  streams that advance together stay merged. A single session is never delayed.

## Transport

A unary gRPC call between two Python processes on one machine takes about 0.36 ms for a small
message (median over 1000 calls), where a raw TCP echo takes about 0.02 ms. The design keeps
gRPC off the per-token path where it can: a model on one worker makes no network call per token,
and a pipeline of N workers makes N - 1 activation calls and one result call. Each carries a few
kilobytes at most, so a token costs about 0.4 ms of transport per hop against tens of
milliseconds of compute. Prompt activations travel in chunks of 64 tokens, which keeps every
message small and lets the stages work at the same time.

## Generation loop

The worker that owns the first shard runs the token loop itself and streams the tokens out
(`Generate`). A model on one worker therefore runs without any network call between tokens, and
a pipeline pays only the hop between its own workers. The last worker reports each sampled
token to the first worker through a callback service on that worker.

## Prefix cache

When a generation ends, each worker keeps a copy of the session state it holds, up to
`--snapshot-mb` (64 by default, at most 8 copies, least recently used dropped first). The first
worker also keeps the tokens the state covers. A later prompt that begins with those tokens
starts from the saved state on every worker and processes only the tokens after it, so a chat
that resends its history does not process the history again. A state space layer saves a
constant amount per session, and a transformer saves its key and value cache up to the saved
length. A state space model has only its latest state, so it needs all of a saved state's tokens
to begin the prompt. A transformer keeps every position, so it also reuses the part of a saved
state that the prompt shares (at least 8 tokens), which covers prompts that share a system
message and conversations that branch. The output is identical to processing the whole
prompt. A worker that no longer has the state answers with a miss and the generation starts
over without it. Saved states are dropped before a shard is refused for memory.

## Pipelined prefill

A prompt longer than 64 tokens that crosses several workers is split into chunks of 64 tokens.
The first worker sends each chunk on as soon as it has computed it and starts the next one, so
all workers compute at the same time on different chunks. Prompt processing then takes about the
time of one worker plus the time of one chunk per extra stage, instead of the time of all workers
one after another. The chunks of a session are queued in order on every worker, the last worker
skips the language model head until the final chunk, and a failure in any chunk is reported to the
first worker through the same result slot as the final chunk.

## Speculative decoding

When the last tokens match an earlier position in the prompt or the output, the tokens that
followed that position are drafted (up to 8) and checked together with the last confirmed token
in one forward pass. The model samples at every position with the requested sampler, and a
draft is kept only while it equals the token the model sampled before it, so the output equals
plain decoding for greedy and seeded sampling alike. State space layers record their state after
each token and the transformer keeps its position, so a rejected draft rolls back exactly. Drafts
are skipped when a repetition penalty is set, and back off after three misses in a row. The
benefit depends on how repetitive the text is, and a miss costs one extra position per
draft in a pass that is limited by memory bandwidth anyway.

## Loading

Checkpoints are memory-mapped and each tensor is quantized straight from the mapping, one at a
time. Peak memory while loading is the quantized shard plus page cache, which the kernel can
reclaim, instead of a second full copy of the weights.

## Weight cache

After the first load, quantized matrices are saved per layer under `PISSM_WEIGHT_CACHE`
(default `~/.cache/pissm/weights`, `off` disables). Later loads map those files read-only and
give the engine pointers into the mapping, so a reload reads about a quarter of the bytes,
skips quantization, and keeps the weights in the page cache where the kernel can drop them
under memory pressure instead of swapping. Files are keyed by the source files' sizes and
modification times, the config, the quantization and the engine version. Each matrix has a
CRC-32 that is checked before use, and a file that fails any check is rewritten from the
checkpoint. Per-layer files are reused by any layer range, which speeds up recovery after a
worker is lost. Reloading the 130M state space model as `q8` takes 0.07 s instead of 0.48 s.

## Quality

Measured against the PyTorch float32 models on real weights. The loss is the average negative
log-likelihood of 300 tokens of English text, scored token by token, and the table gives the
increase over PyTorch (lower is better).

| Model | `f16` | `q8` | `q4` |
|-------|-------|------|------|
| SmolLM2-135M (transformer) | 0.0000 | -0.0005 | +0.142 |
| mamba-130m (state space) | 0.0000 | +0.048 | +0.695 |

Greedy decoding with `f32` weights gives the same 24 tokens as PyTorch on both models. A
transformer in `q8` is indistinguishable from float, and one in `q4` loses a little. The state
space model is more sensitive. Keeping the activations in float roughly halves its `q8` loss
(+0.022), and most of the rest comes from the tied embedding and head, which stay in `q8`. Storing
them in `f16` lowers the `q8` loss to +0.011 but reads 36 MB more per token and decodes 27 percent
slower on the 130M model, so they stay in `q8`. The 4-bit loss is large. Use `f16` for a
state space model when quality matters more than the halved memory, and `q8` otherwise.

## Memory model

The dispatcher and each worker estimate a shard's memory as

```
weights  +  sessions x session state  +  scratch
```

where scratch is proportional to the prefill chunk (64 tokens) and the widest layer. The
estimate of the weights equals the bytes the engine holds exactly, which the test suite checks
for every architecture and quantization. A worker rejects a shard that does not fit its memory
budget, so a model is never started in a way that would push the node into swap.

## Measurements

Measured with `scripts/benchmark_engine.py` on synthetic checkpoints of the real models' shapes.
Machine: Intel Core i5-1035G1 (4 cores, 8 threads, AVX2), 7.5 GB RAM, shared with other
processes while measuring. Numbers are indicative and depend on the machine.

State space model, 130M parameters (24 layers, hidden size 768):

| Weights | Threads | Weight memory | Decode (tok/s) | Prefill, 128 tokens (tok/s) |
|---------|---------|---------------|----------------|------------------------------|
| f32 | 1 | 517 MB | 19 | 81 |
| q8 | 1 | 145 MB | 55 | 175 |
| q4 | 1 | 103 MB | 60 | 167 |
| f32 | 4 | 517 MB | 19 | 251 |
| q8 | 4 | 145 MB | 63 | 321 |
| q4 | 4 | 103 MB | 82 | 298 |

Transformer, 135M parameters (30 layers, hidden size 576, grouped-query attention):

| Weights | Threads | Weight memory | Decode (tok/s) | Prefill, 128 tokens (tok/s) |
|---------|---------|---------------|----------------|------------------------------|
| f16 | 1 | 269 MB | 51 | 94 |
| q8 | 1 | 143 MB | 87 | 197 |
| q4 | 1 | 93 MB | 84 | 179 |
| f16 | 4 | 269 MB | 61 | 252 |
| q8 | 4 | 143 MB | 100 | 454 |
| q4 | 4 | 93 MB | 166 | 407 |

Decode does not scale with threads on this machine because a single core already saturates the
memory bus. Prefill does scale.

### Prefix cache

Second turn of a conversation on the 135M transformer as `q8`, 2 engine threads: the first turn
has 361 prompt tokens and the second resends it with 52 tokens added.

| Second turn | Time to first token |
|-------------|---------------------|
| Whole prompt processed again | 1.48 s |
| From the saved state | 0.04 s |

### Pipelined prefill

Time to first token for a 361-token prompt on the 135M transformer as `q8`, one engine thread per
worker, workers as separate processes on the same machine:

| Workers | Time to first token |
|---------|---------------------|
| 1 | 1.95 s |
| 2 | 1.20 s |

### Speculative decoding

Transformer, 135M parameters as `q8`, 2 engine threads, greedy decoding of 48 tokens on one
worker, same machine. The tokens are identical with and without drafting.

| Text | Plain (tok/s) | Drafting (tok/s) | Drafts accepted |
|------|---------------|------------------|-----------------|
| Code with repeated structure | 34 | 60 | 22 of 44 |
| Prose that falls into a loop | 37 | 49 | 19 of 30 |

The 130M state space model as `q8` on two workers in one process gives the same tokens with
33 and 60 tok/s on the code prompt (35 of 49 drafts accepted) and 37 and 44 tok/s on the prose
prompt, which rolls its recurrent state back exactly after every rejected draft.

Text with no repetition gains nothing and loses little, because drafting backs off after
repeated misses.

### Concurrent requests

Aggregate throughput of one node serving several streaming requests at once, measured with
`scripts/load_test.py` against the 130M state space model as `q8` with 4 engine threads, on the
same machine:

| Concurrent requests | Throughput (tokens/s) |
|---------------------|-----------------------|
| 1 | 53 |
| 2 | 90 |
| 4 | 134 |
| 8 | 143 |

The 135M transformer as `q8` with 2 engine threads, streaming through the worker-driven
generation loop, 48 tokens per request:

| Concurrent requests | Throughput (tokens/s) |
|---------------------|-----------------------|
| 1 | 58 |
| 2 | 97 |
| 4 | 153 |
| 8 | 187 |

### Raspberry Pi 5 cluster

Four Raspberry Pi 5 boards (4 GB, four Cortex-A76 cores, CPU frequency governor `ondemand`,
weights on an SD card) on a gigabit ethernet switch. The orchestrator ran on one board, the
workers on three others as separate processes with 4 engine threads each, and every request
went through the HTTP API on the orchestrator's board. All models were `q8`. The number of
pipeline stages was set with `--memory-budget-mb`, so each row below ran with exactly that many
workers. Every pair of drafting and plain runs produced identical text.

Engine only, one board, real weights (`scripts/benchmark_engine.py`, 128-token prefill):

| Model | Weights | Threads | Decode (tok/s) | Prefill (tok/s) |
|-------|---------|---------|----------------|-----------------|
| mamba-130m q8 | 145 MB | 1 | 58 | 85 |
| mamba-130m q8 | 145 MB | 4 | 67 | 318 |
| mamba-130m q4 | 103 MB | 4 | 95 | 314 |
| mamba-370m q8 | 420 MB | 1 | 21 | 26 |
| mamba-370m q8 | 420 MB | 4 | 25 | 97 |
| mamba-370m q4 | 269 MB | 4 | 35 | 91 |
| mamba-1.4b q8 | 1545 MB | 4 | 6.8 | 25 |
| mamba-1.4b q4 | 941 MB | 4 | 10.0 | 24 |

Cluster, through the HTTP API. Decode is greedy with 64 new tokens. Cold first token is the time
to first token for a 367-token prompt (441 for TinyLlama), and saved state is the same time for
the second turn of a conversation, served from the prefix cache.
Concurrency is four simultaneous streams of 32 tokens:

| Model | Workers | Decode (tok/s) | Cold first token | Saved state | 4 streams (tok/s) |
|-------|---------|----------------|------------------|-------------|-------------------|
| mamba-130m | 1 | 68.9 | 1154 ms | 24 ms | 178 |
| mamba-130m | 2 | 57.4 | 722 ms | 27 ms | 165 |
| mamba-130m | 3 | 51.4 | 546 ms | 28 ms | 184 |
| mamba-370m | 1 | 21.4 | 4499 ms | 73 ms | 57 |
| mamba-370m | 2 | 22.8 | 2313 ms | 70 ms | 81 |
| mamba-370m | 3 | 19.3 | 1795 ms | 73 ms | 79 |
| mamba-1.4b | 1 | 6.95 | 16680 ms | 250 ms | 18 |
| mamba-1.4b | 2 | 6.54 | 8746 ms | 216 ms | 26 |
| mamba-1.4b | 3 | 6.46 | 6517 ms | 217 ms | 32 |
| SmolLM2-135M | 1 | 75.8 | 1375 ms | 34 ms | 215 |
| SmolLM2-135M | 2 | 62.5 | 799 ms | 36 ms | 191 |
| SmolLM2-135M | 3 | 54.3 | 632 ms | 36 ms | 191 |
| TinyLlama-1.1B | 1 | 9.32 | 12083 ms | 400 ms | 29 |
| TinyLlama-1.1B | 2 | 9.57 | 6627 ms | 349 ms | 38 |
| TinyLlama-1.1B | 3 | 9.07 | 4976 ms | 354 ms | 45 |

Speculative decoding on the same cluster, 48 new tokens, plain and then drafting (tok/s):

| Model | Workers | Code prompt | Prose prompt |
|-------|---------|-------------|--------------|
| mamba-130m | 1 | 55.3, 89.1 | 67.3, 79.7 |
| mamba-130m | 3 | 45.7, 78.6 | 52.0, 57.9 |
| SmolLM2-135M | 1 | 73.9, 104.8 | 74.4, 113.9 |
| SmolLM2-135M | 3 | 54.3, 82.1 | 56.6, 78.9 |
| TinyLlama-1.1B | 1 | 9.1, 14.6 | 8.8, 8.8 |
| TinyLlama-1.1B | 3 | 9.1, 16.1 | 9.2, 9.2 |
| mamba-370m | 1 | 17.1, 23.7 | 21.0, 21.7 |

A model that fits one board decodes fastest on one board, because each added stage costs a
network hop per token. More stages shorten the time to first token for long prompts, because
the chunks of a prompt are processed on different boards at the same time, and they let models
that exceed one board's memory run at all. 150 requests of 48 tokens on a two-stage cluster
with four at a time all completed, at 181 tok/s. When a worker was killed during a 400-token
generation, the orchestrator replanned on the remaining boards and the request still returned
all 400 tokens.

### A model larger than one board

Qwen2.5-3B-Instruct (36 layers, 6.2 GB checkpoint) needs about 3433 MB as `q8` with four
2048-token sessions. One Raspberry Pi 5 offers about 3 GB, so the orchestrator refuses it on a
single board and splits it across two without any memory budget. Same cluster as above. The
three-board `q8` row used `--memory-budget-mb 1800` to force the extra stage.

| Weights | Boards | Layers per board | Decode (tok/s) | Peak memory per board |
|---------|--------|------------------|----------------|-----------------------|
| q8 | 2 | 18, 18 | 3.54 | 1.8 GB |
| q8 | 3 | 12, 12, 12 | 3.34 | 1.0 to 1.3 GB |
| f16 | 3 | 12, 12, 12 | 1.66 | 1.8 to 2.4 GB |
| q4 | 1 | 36 | 5.66 | 1.9 GB |

Time to first token by prompt length, `q8`:

| Prompt tokens | 2 boards | 3 boards |
|---------------|----------|----------|
| 15 | 0.91 s | 0.85 s |
| 116 | 5.29 s | 4.39 s |
| 465 | 19.92 s | 13.63 s |
| 927 | 40.09 s | 28.83 s |

On two boards as `q8`:

- Four concurrent requests produce 11.0 tok/s in total against 3.5 for one, and 40 requests of
  32 tokens at four at a time all completed, at 10.4 tok/s.
- Speculative decoding raises the code prompt from 3.5 to 4.9 tok/s with identical text, and does
  not help the prose prompt.
- The second turn of a conversation reaches its first token in 0.4 s from the prefix cache,
  against 15.8 s for the whole 367-token prompt.
- A cold load, which quantizes from the checkpoint, takes about 142 s. A load from the weight
  cache takes about 35 s.
- With a worker killed during a 150-token generation and a third board standing by without a
  weight cache, the request returned all 150 tokens in 237 s.

Greedy output of eight short prompts, 32 tokens each, compared with `f16`: `q8` is identical on
3 and shares on average the first 59% of the characters, `q4` is identical on none and shares
24%. This is a small sample that indicates drift and does not measure accuracy.

The boards reported under-voltage and thermal throttling during these runs
(`vcgencmd get_throttled` returned `0xf0000`, and the SoC reached 79 C), so a board with an
adequate power supply and cooling may be faster.

### Estimating a target device

Decode speed is bounded by `bandwidth / weight bytes`. For a 130M parameter model stored as
`q8`, one token reads about 145 MB, so a device that sustains 4 GB/s decodes at most about 27
tokens per second, and the same model as `q4` (103 MB) about 39. Measure the weight streaming
speed of a device with `scripts/benchmark_engine.py --bandwidth`, or run the full benchmark on
the device directly.

## Loading large shards

Quantizing a large shard reads the checkpoint and writes the weight cache on the same storage,
which can stall a board with an SD card long enough to miss heartbeats. While a shard is loading,
the orchestrator tolerates 120 seconds of silence before it gives the worker up.

## Tuning

| Setting | Effect |
|---------|--------|
| `quant` | `q4` for the least memory and fastest decode, `q8` for quality near float |
| `--threads`, `PISSM_THREADS` | Engine threads per worker. Use all cores for prefill-heavy loads |
| `wire_dtype: f16` | Halves activation traffic between stages |
| `max_context` | Bounds session memory, which matters most for transformers |
| `--max-concurrent` | More concurrent sessions raise throughput and memory use |
| `--batch-window-ms` | Longer windows merge more steps, zero disables waiting |
| Fewer nodes | A model on one node avoids network hops, so the dispatcher uses as few as fit |

## Benchmarking

```bash
make bench MODEL=mamba-130m
python scripts/benchmark_engine.py CHECKPOINT --quant q8 q4 --threads 1 4 --csv out.csv
python scripts/benchmark_engine.py CHECKPOINT --torch-baseline
python scripts/benchmark_engine.py --bandwidth --threads 1 4
python scripts/benchmark_network.py --worker HOST:50052
python scripts/load_test.py --url http://HOST:8080 --model NAME --concurrency 4 --requests 40
python scripts/benchmark_generation.py --url http://HOST:8080 --model NAME
```

`scripts/benchmark_generation.py` measures speculative decoding and the prefix cache through
the HTTP API of a running cluster and checks that the outputs match. The `speculate_k` and
`prefix_cache` request fields switch each off.

`--torch-baseline` times the PyTorch implementation of the same checkpoint and needs the
`reference` extra.

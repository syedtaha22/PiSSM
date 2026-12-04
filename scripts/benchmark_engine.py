"""
Single-node engine benchmark.

Loads a checkpoint into one shard and measures load time, resident
memory, prefill throughput and steady-state decode throughput for each
requested quantization and thread count. With --torch-baseline it also
times the reference PyTorch implementation of the same checkpoint.

Usage:
    python scripts/benchmark_engine.py CHECKPOINT [--quant q8 q4] [--threads 1 4]
    python scripts/benchmark_engine.py --bandwidth --threads 1 4
"""

import argparse
import csv
import gc
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference import native
from inference.checkpoint import CheckpointSource
from inference.runtime import SamplingParams, Shard
from inference.spec import spec_from_config


def rss_mb() -> float:
    """
    Resident set size of this process.

    Returns
    -------
    float
        Megabytes.
    """
    return psutil.Process().memory_info().rss / 1e6


def bench_one(
    source, spec, quant: str, threads: int, prefill_lens, decode_steps: int
) -> dict:
    """
    Measure one quantization and thread count.

    Parameters
    ----------
    source : CheckpointSource
        The checkpoint.
    spec : ModelSpec
        The model spec.
    quant : str
        Weight quantization.
    threads : int
        Engine thread count.
    prefill_lens : list[int]
        Prompt lengths to time.
    decode_steps : int
        Number of single-token decode steps to time.

    Returns
    -------
    dict
        Measurements for one table row.
    """
    native.init_threads(threads)
    gc.collect()
    before = rss_mb()
    t0 = time.perf_counter()
    shard = Shard(spec, 0, spec.n_layers, quant)
    shard.load(source)
    load_s = time.perf_counter() - t0
    gc.collect()
    resident = rss_mb() - before

    rng = np.random.default_rng(0)
    max_ctx = max(prefill_lens) + decode_steps + 8
    row = {
        "quant": quant,
        "threads": threads,
        "load_s": round(load_s, 2),
        "weights_mb": round(shard.weight_bytes / 1e6, 1),
        "rss_mb": round(resident, 1),
    }
    for n in prefill_lens:
        ids = rng.integers(0, spec.vocab_size, n).astype(np.int32)
        times = []
        for _ in range(3):
            s = shard.new_session(max_ctx)
            t0 = time.perf_counter()
            shard.forward([(s, ids)])
            times.append(time.perf_counter() - t0)
            s.close()
        row[f"prefill{n}_tok_s"] = round(n / statistics.median(times), 1)

    s = shard.new_session(max_ctx)
    tok = shard.forward(
        [(s, rng.integers(0, spec.vocab_size, 16).astype(np.int32))]
    ).tokens
    step_times = []
    for _ in range(decode_steps):
        t0 = time.perf_counter()
        tok = shard.forward([(s, tok.copy())], sampling=[SamplingParams()]).tokens
        step_times.append(time.perf_counter() - t0)
    s.close()
    row["decode_tok_s"] = round(1.0 / statistics.median(step_times), 1)
    row["decode_ms_p95"] = round(
        sorted(step_times)[int(0.95 * len(step_times)) - 1] * 1e3, 2
    )
    row["peak_rss_mb"] = round(psutil.Process().memory_info().rss / 1e6, 1)
    shard.close()
    return row


def bench_torch(path: str, prefill_lens, decode_steps: int, threads: int) -> dict:
    """
    Time the reference PyTorch model.

    Parameters
    ----------
    path : str
        Checkpoint directory.
    prefill_lens : list[int]
        Prompt lengths to time.
    decode_steps : int
        Decode steps to time.
    threads : int
        PyTorch intra-op thread count.

    Returns
    -------
    dict
        Measurements for one table row.
    """
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(threads)
    gc.collect()
    before = rss_mb()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    load_s = time.perf_counter() - t0
    resident = rss_mb() - before
    vocab = model.config.vocab_size
    row = {
        "quant": "torch-f32",
        "threads": threads,
        "load_s": round(load_s, 2),
        "rss_mb": round(resident, 1),
    }
    with torch.no_grad():
        for n in prefill_lens:
            ids = torch.randint(0, vocab, (1, n))
            times = []
            for _ in range(2):
                t0 = time.perf_counter()
                model(ids)
                times.append(time.perf_counter() - t0)
            row[f"prefill{n}_tok_s"] = round(n / statistics.median(times), 1)
        ids = torch.randint(0, vocab, (1, 16))
        out = model(ids, use_cache=True)
        past = out.past_key_values
        tok = out.logits[:, -1:].argmax(-1)
        step_times = []
        for _ in range(min(decode_steps, 24)):
            t0 = time.perf_counter()
            out = model(tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            tok = out.logits[:, -1:].argmax(-1)
            step_times.append(time.perf_counter() - t0)
    row["decode_tok_s"] = round(1.0 / statistics.median(step_times), 1)
    return row


def bench_bandwidth(threads: int) -> None:
    """
    Measure how fast the engine streams weights for each storage format.

    Runs a large matrix-vector product, the operation that bounds decode
    speed, and prints the weight bytes read per second.

    Parameters
    ----------
    threads : int
        Engine thread count.
    """
    import ctypes

    native.init_threads(threads)
    lib = native.get_lib()
    for name, code in native.QUANT_NAMES.items():
        seconds = ctypes.c_double()
        nbytes = ctypes.c_double()
        lib.pissm_matvec_bench(
            code, 4096, 4096, 40, ctypes.byref(seconds), ctypes.byref(nbytes)
        )
        print(
            f"{name:>4}  {threads} thread(s)  {nbytes.value / seconds.value / 1e9:6.2f} GB/s"
        )


def main() -> None:
    """
    Parse arguments, run the benchmark and print a table.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--quant", nargs="+", default=["q8", "q4"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--prefill", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--decode-steps", type=int, default=48)
    parser.add_argument("--torch-baseline", action="store_true")
    parser.add_argument(
        "--bandwidth",
        action="store_true",
        help="Measure weight streaming speed for each format and exit if no checkpoint is given",
    )
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    if args.bandwidth:
        for threads in args.threads:
            bench_bandwidth(threads)
        if not args.checkpoint:
            return
    if not args.checkpoint:
        parser.error("a checkpoint is required unless only --bandwidth is given")

    source = CheckpointSource(args.checkpoint)
    spec = spec_from_config(source.config)
    print(
        f"engine kernels: {native.simd_name()}  model: {spec.family}  layers: {spec.n_layers}"
    )

    rows = []
    for threads in args.threads:
        for quant in args.quant:
            rows.append(
                bench_one(source, spec, quant, threads, args.prefill, args.decode_steps)
            )
            print(rows[-1], flush=True)
        if args.torch_baseline:
            rows.append(
                bench_torch(args.checkpoint, args.prefill, args.decode_steps, threads)
            )
            print(rows[-1], flush=True)

    if args.csv:
        keys = sorted({k for r in rows for k in r})
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

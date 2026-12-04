"""
Randomly initialized checkpoints with the shapes of real models.

Produces config.json, model.safetensors and a byte-level tokenizer.json
for benchmarking and tests without downloading weights. Values follow
the usual initialization scales, so activations stay finite, but the
model is not trained and its output is not meaningful text. Tensors are
generated and written one at a time, so memory use stays near the size
of the largest tensor.
"""

import json
import math
from pathlib import Path

import numpy as np

PRESETS = {
    "mamba-tiny": {
        "family": "mamba",
        "hidden": 64,
        "layers": 4,
        "state": 8,
        "conv": 4,
        "dt_rank": 4,
        "vocab": 256,
        "dtype": "F32",
    },
    "mamba-130m": {
        "family": "mamba",
        "hidden": 768,
        "layers": 24,
        "state": 16,
        "conv": 4,
        "dt_rank": 48,
        "vocab": 50280,
        "dtype": "F32",
    },
    "mamba-370m": {
        "family": "mamba",
        "hidden": 1024,
        "layers": 48,
        "state": 16,
        "conv": 4,
        "dt_rank": 64,
        "vocab": 50280,
        "dtype": "F32",
    },
    "mamba-1.4b": {
        "family": "mamba",
        "hidden": 2048,
        "layers": 48,
        "state": 16,
        "conv": 4,
        "dt_rank": 128,
        "vocab": 50280,
        "dtype": "F32",
    },
    "falcon-mamba-tiny": {
        "family": "falcon_mamba",
        "hidden": 64,
        "layers": 4,
        "state": 8,
        "conv": 4,
        "dt_rank": 4,
        "vocab": 256,
        "dtype": "F32",
    },
    "llama-tiny": {
        "family": "llama",
        "hidden": 64,
        "layers": 3,
        "heads": 4,
        "kv": 2,
        "ffn": 192,
        "vocab": 256,
        "theta": 10000.0,
        "tie": False,
        "dtype": "BF16",
    },
    "llama-135m": {
        "family": "llama",
        "hidden": 576,
        "layers": 30,
        "heads": 9,
        "kv": 3,
        "ffn": 1536,
        "vocab": 49152,
        "theta": 100000.0,
        "tie": True,
        "dtype": "BF16",
    },
    "tinyllama-1.1b": {
        "family": "llama",
        "hidden": 2048,
        "layers": 22,
        "heads": 32,
        "kv": 4,
        "ffn": 5632,
        "vocab": 32000,
        "theta": 10000.0,
        "tie": False,
        "dtype": "BF16",
    },
    "qwen2-tiny": {
        "family": "qwen2",
        "hidden": 64,
        "layers": 3,
        "heads": 4,
        "kv": 2,
        "ffn": 192,
        "vocab": 256,
        "theta": 1000000.0,
        "tie": True,
        "dtype": "BF16",
    },
}


def mamba_config(p: dict) -> dict:
    """
    Build a Mamba or Falcon-Mamba config.json.

    Parameters
    ----------
    p : dict
        Preset values.

    Returns
    -------
    dict
        The config.
    """
    cfg = {
        "model_type": p["family"],
        "hidden_size": p["hidden"],
        "intermediate_size": 2 * p["hidden"],
        "num_hidden_layers": p["layers"],
        "state_size": p["state"],
        "conv_kernel": p["conv"],
        "time_step_rank": p["dt_rank"],
        "vocab_size": p["vocab"],
        "layer_norm_epsilon": 1e-5,
        "use_bias": False,
        "use_conv_bias": True,
        "tie_word_embeddings": True,
        "eos_token_id": 0,
        "bos_token_id": 0,
    }
    if p["family"] == "falcon_mamba":
        cfg["mixer_rms_eps"] = 1e-6
    return cfg


def llama_config(p: dict) -> dict:
    """
    Build a Llama-family config.json.

    Parameters
    ----------
    p : dict
        Preset values.

    Returns
    -------
    dict
        The config.
    """
    return {
        "model_type": p["family"],
        "hidden_size": p["hidden"],
        "intermediate_size": p["ffn"],
        "num_hidden_layers": p["layers"],
        "num_attention_heads": p["heads"],
        "num_key_value_heads": p["kv"],
        "vocab_size": p["vocab"],
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "rope_theta": p["theta"],
        "tie_word_embeddings": p["tie"],
        "eos_token_id": 0,
    }


def mamba_tensors(p: dict):
    """
    Describe a Mamba checkpoint's tensors.

    Parameters
    ----------
    p : dict
        Preset values.

    Yields
    ------
    tuple[str, tuple[int, ...], callable]
        Name, shape and a function taking an rng and returning float32 data.
    """
    d, n, dtr, dc = p["hidden"], p["state"], p["dt_rank"], p["conv"]
    di = 2 * d

    def normal(std):
        return lambda rng, shape: rng.normal(0.0, std, shape).astype(np.float32)

    def const(v):
        return lambda rng, shape: np.full(shape, v, dtype=np.float32)

    def a_log(rng, shape):
        return np.log(np.tile(np.arange(1, n + 1, dtype=np.float32), (di, 1)))

    def dt_bias(rng, shape):
        dt = np.exp(rng.uniform(math.log(1e-3), math.log(1e-1), shape)).astype(
            np.float32
        )
        return dt + np.log(-np.expm1(-dt))

    yield "backbone.embeddings.weight", (p["vocab"], d), normal(0.02)
    for i in range(p["layers"]):
        b = f"backbone.layers.{i}."
        yield b + "norm.weight", (d,), const(1.0)
        yield b + "mixer.in_proj.weight", (2 * di, d), normal(d**-0.5)
        yield b + "mixer.conv1d.weight", (di, 1, dc), normal(dc**-0.5)
        yield b + "mixer.conv1d.bias", (di,), const(0.0)
        yield b + "mixer.x_proj.weight", (dtr + 2 * n, di), normal(di**-0.5)
        yield b + "mixer.dt_proj.weight", (di, dtr), normal(dtr**-0.5)
        yield b + "mixer.dt_proj.bias", (di,), dt_bias
        yield b + "mixer.A_log", (di, n), a_log
        yield b + "mixer.D", (di,), const(1.0)
        yield b + "mixer.out_proj.weight", (d, di), normal(
            di**-0.5 / math.sqrt(2 * p["layers"])
        )
    yield "backbone.norm_f.weight", (d,), const(1.0)


def llama_tensors(p: dict):
    """
    Describe a Llama-family checkpoint's tensors.

    Parameters
    ----------
    p : dict
        Preset values.

    Yields
    ------
    tuple[str, tuple[int, ...], callable]
        Name, shape and a function taking an rng and returning float32 data.
    """
    d, ffn = p["hidden"], p["ffn"]
    hd = d // p["heads"]
    qd, kd = p["heads"] * hd, p["kv"] * hd

    def normal(std):
        return lambda rng, shape: rng.normal(0.0, std, shape).astype(np.float32)

    def const(v):
        return lambda rng, shape: np.full(shape, v, dtype=np.float32)

    yield "model.embed_tokens.weight", (p["vocab"], d), normal(0.02)
    for i in range(p["layers"]):
        b = f"model.layers.{i}."
        yield b + "input_layernorm.weight", (d,), const(1.0)
        yield b + "self_attn.q_proj.weight", (qd, d), normal(d**-0.5)
        yield b + "self_attn.k_proj.weight", (kd, d), normal(d**-0.5)
        yield b + "self_attn.v_proj.weight", (kd, d), normal(d**-0.5)
        yield b + "self_attn.o_proj.weight", (d, qd), normal(qd**-0.5)
        if p["family"] == "qwen2":
            yield b + "self_attn.q_proj.bias", (qd,), normal(0.02)
            yield b + "self_attn.k_proj.bias", (kd,), normal(0.02)
            yield b + "self_attn.v_proj.bias", (kd,), normal(0.02)
        yield b + "post_attention_layernorm.weight", (d,), const(1.0)
        yield b + "mlp.gate_proj.weight", (ffn, d), normal(d**-0.5)
        yield b + "mlp.up_proj.weight", (ffn, d), normal(d**-0.5)
        yield b + "mlp.down_proj.weight", (d, ffn), normal(ffn**-0.5)
    yield "model.norm.weight", (d,), const(1.0)
    if not p["tie"]:
        yield "lm_head.weight", (p["vocab"], d), normal(0.02)


def write_checkpoint(
    preset: str, out_dir: Path, seed: int = 0, tokenizer: bool = True
) -> None:
    """
    Write a synthetic checkpoint.

    Parameters
    ----------
    preset : str
        Key of PRESETS.
    out_dir : pathlib.Path
        Output directory, created if needed.
    seed : int
        Random seed.
    tokenizer : bool
        Also write a byte-level tokenizer.json.
    """
    p = PRESETS[preset]
    mamba = p["family"] in ("mamba", "falcon_mamba")
    cfg = mamba_config(p) if mamba else llama_config(p)
    tensors = list((mamba_tensors if mamba else llama_tensors)(p))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    header = {}
    offset = 0
    for name, shape, _ in tensors:
        is_norm_or_small = len(shape) == 1 or name.endswith("A_log") or "conv1d" in name
        code = "F32" if (mamba or is_norm_or_small) else p["dtype"]
        width = 4 if code == "F32" else 2
        size = int(np.prod(shape)) * width
        header[name] = {
            "dtype": code,
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)

    rng = np.random.default_rng(seed)
    with open(out_dir / "model.safetensors", "wb") as f:
        f.write(len(blob).to_bytes(8, "little"))
        f.write(blob)
        for name, shape, gen in tensors:
            data = gen(rng, shape)
            code = header[name]["dtype"]
            if code == "BF16":
                data = (np.ascontiguousarray(data).view(np.uint32) >> 16).astype(
                    np.uint16
                )
            f.write(np.ascontiguousarray(data).tobytes())
            del data
    if tokenizer:
        write_byte_tokenizer(out_dir)


def write_byte_tokenizer(out_dir: Path) -> None:
    """
    Write a byte-level tokenizer.json that round-trips any text.

    Every byte is one token, so ids stay below 256 and fit any preset's
    vocabulary.

    Parameters
    ----------
    out_dir : pathlib.Path
        Directory to write tokenizer.json into.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(out_dir / "tokenizer.json"))
    template = (
        "{% for message in messages %}"
        "<|{{ message['role'] }}|>{{ message['content'] }}\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    config = {"chat_template": template, "bos_token": "", "eos_token": "<|end|>"}
    (out_dir / "tokenizer_config.json").write_text(json.dumps(config, indent=2) + "\n")

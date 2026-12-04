"""
Model specifications derived from Hugging Face style config files.

A ModelSpec is the architecture-neutral description the engine, the
dispatcher and the memory estimator all share. It is built from
config.json alone, so the orchestrator can plan a model without reading
any weights. The module also maps engine tensor slots to checkpoint
tensor names for each supported model family.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from inference import native

SUPPORTED_FAMILIES = ("mamba", "falcon_mamba", "llama", "mistral", "qwen2")

_ROPE_SUPPORTED = ("default", "linear", "llama3")

DEFAULT_MAX_CONTEXT = 2048


class UnsupportedModelError(ValueError):
    """
    Raised when a config describes a model the engine cannot run.
    """


@dataclass(frozen=True)
class ModelSpec:
    """
    Architecture-neutral model description.

    Parameters
    ----------
    arch : str
        Engine architecture: "mamba" or "llama".
    family : str
        The config's model_type, for example "falcon_mamba" or "qwen2".
    n_layers : int
        Total number of layers.
    d_model : int
        Hidden size.
    vocab_size : int
        Vocabulary size.
    norm_eps : float
        Epsilon of every RMSNorm.
    tie_embeddings : bool
        True if the language model head shares the embedding matrix.
    max_context : int
        Longest sequence the model supports without approximation.
    eos_token_ids : tuple[int, ...]
        Token ids that end generation.
    d_inner : int
        Mamba inner width.
    d_state : int
        Mamba state size per channel.
    d_conv : int
        Mamba convolution kernel width.
    dt_rank : int
        Mamba time-step projection rank.
    bcdt_norm : bool
        True for Falcon-Mamba, which normalizes B, C and the time step.
    mixer_eps : float
        Epsilon of that extra normalization.
    conv_bias : bool
        True if the convolution has a bias tensor.
    n_heads : int
        Attention head count.
    n_kv_heads : int
        Key/value head count.
    head_dim : int
        Per-head width.
    ffn_dim : int
        MLP intermediate width.
    qkv_bias : bool
        True if q, k and v projections have biases.
    o_bias : bool
        True if the attention output projection has a bias.
    rope_inv_freq : tuple[float, ...]
        Rotary inverse frequencies, head_dim / 2 values.
    """

    arch: str
    family: str
    n_layers: int
    d_model: int
    vocab_size: int
    norm_eps: float
    tie_embeddings: bool
    max_context: int
    eos_token_ids: tuple = ()
    d_inner: int = 0
    d_state: int = 0
    d_conv: int = 0
    dt_rank: int = 0
    bcdt_norm: bool = False
    mixer_eps: float = 1e-6
    conv_bias: bool = True
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    ffn_dim: int = 0
    qkv_bias: bool = False
    o_bias: bool = False
    rope_inv_freq: tuple = field(default=(), repr=False)

    def rope_array(self) -> np.ndarray:
        """
        Rotary inverse frequencies as a float32 array.

        Returns
        -------
        numpy.ndarray
            head_dim / 2 values.
        """
        return np.asarray(self.rope_inv_freq, dtype=np.float32)


def _rope_inv_freq(cfg: dict, head_dim: int) -> tuple:
    """
    Compute rotary inverse frequencies, including supported scalings.

    Parameters
    ----------
    cfg : dict
        The model config.
    head_dim : int
        Per-head width.

    Returns
    -------
    tuple[float, ...]
        head_dim / 2 inverse frequencies.

    Raises
    ------
    UnsupportedModelError
        If the config uses a rope variant the engine does not implement.
    """
    params = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    theta = float(params.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    rope_type = params.get("rope_type") or params.get("type") or "default"
    if rope_type not in _ROPE_SUPPORTED:
        raise UnsupportedModelError(
            f"rope type '{rope_type}' is not supported (supported: {_ROPE_SUPPORTED})"
        )
    if (
        float(
            cfg.get("partial_rotary_factor", params.get("partial_rotary_factor", 1.0))
        )
        != 1.0
    ):
        raise UnsupportedModelError("partial rotary embeddings are not supported")

    inv = 1.0 / theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    if rope_type == "linear":
        inv = inv / float(params["factor"])
    elif rope_type == "llama3":
        factor = float(params["factor"])
        low = float(params["low_freq_factor"])
        high = float(params["high_freq_factor"])
        old_len = float(params["original_max_position_embeddings"])
        low_wavelen = old_len / low
        high_wavelen = old_len / high
        wavelen = 2.0 * math.pi / inv
        scaled = np.where(wavelen > low_wavelen, inv / factor, inv)
        smooth = (old_len / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
        inv = np.where(medium, smoothed, scaled)
    return tuple(float(v) for v in inv)


def _eos_ids(cfg: dict) -> tuple:
    """
    Read end-of-sequence token ids from a config.

    Parameters
    ----------
    cfg : dict
        The model config.

    Returns
    -------
    tuple[int, ...]
        Zero or more token ids.
    """
    eos = cfg.get("eos_token_id")
    if eos is None:
        return ()
    if isinstance(eos, (list, tuple)):
        return tuple(int(e) for e in eos)
    return (int(eos),)


def spec_from_config(cfg: dict) -> ModelSpec:
    """
    Build a ModelSpec from a parsed config.json.

    Parameters
    ----------
    cfg : dict
        The model's config.json contents.

    Returns
    -------
    ModelSpec
        The validated specification.

    Raises
    ------
    UnsupportedModelError
        If the family or a feature of the config is not supported.
    """
    family = cfg.get("model_type")
    if family not in SUPPORTED_FAMILIES:
        raise UnsupportedModelError(
            f"model_type '{family}' is not supported (supported: {SUPPORTED_FAMILIES})"
        )
    d_model = int(cfg["hidden_size"])
    vocab = int(cfg["vocab_size"])

    if family in ("mamba", "falcon_mamba"):
        if cfg.get("use_bias"):
            raise UnsupportedModelError("mamba projections with bias are not supported")
        dt_rank = cfg.get("time_step_rank", "auto")
        dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        d_inner = int(
            cfg.get("intermediate_size") or int(cfg.get("expand", 2) * d_model)
        )
        return ModelSpec(
            arch="mamba",
            family=family,
            n_layers=int(cfg["num_hidden_layers"]),
            d_model=d_model,
            vocab_size=vocab,
            norm_eps=float(cfg.get("layer_norm_epsilon", 1e-5)),
            tie_embeddings=bool(cfg.get("tie_word_embeddings", True)),
            max_context=0,
            eos_token_ids=_eos_ids(cfg),
            d_inner=d_inner,
            d_state=int(cfg["state_size"]),
            d_conv=int(cfg["conv_kernel"]),
            dt_rank=dt_rank,
            bcdt_norm=family == "falcon_mamba",
            mixer_eps=float(cfg.get("mixer_rms_eps", 1e-6)),
            conv_bias=bool(cfg.get("use_conv_bias", True)),
        )

    n_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg.get("head_dim") or d_model // n_heads)
    if cfg.get("mlp_bias"):
        raise UnsupportedModelError("MLP biases are not supported")
    max_pos = int(cfg.get("max_position_embeddings", DEFAULT_MAX_CONTEXT))
    window = cfg.get("sliding_window")
    if window and (family == "mistral" or cfg.get("use_sliding_window")):
        max_pos = min(max_pos, int(window))
    attn_bias = bool(cfg.get("attention_bias", False))
    return ModelSpec(
        arch="llama",
        family=family,
        n_layers=int(cfg["num_hidden_layers"]),
        d_model=d_model,
        vocab_size=vocab,
        norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        tie_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        max_context=max_pos,
        eos_token_ids=_eos_ids(cfg),
        n_heads=n_heads,
        n_kv_heads=int(cfg.get("num_key_value_heads") or n_heads),
        head_dim=head_dim,
        ffn_dim=int(cfg["intermediate_size"]),
        qkv_bias=True if family == "qwen2" else attn_bias,
        o_bias=False if family == "qwen2" else attn_bias,
        rope_inv_freq=_rope_inv_freq(cfg, head_dim),
    )


@dataclass(frozen=True)
class TensorBinding:
    """
    One engine tensor slot and the checkpoint names that can fill it.

    Parameters
    ----------
    slot : str
        Engine slot name, a key of inference.native.SLOT.
    layer : int
        Global layer index, or zero for global slots.
    names : tuple[str, ...]
        Candidate checkpoint tensor names, tried in order.
    optional_zero : bool
        True if a missing tensor means "all zeros" (a bias that the
        checkpoint omits).
    shape : tuple[int, ...]
        Expected shape, with 1-D tensors as a single dimension.
    """

    slot: str
    layer: int
    names: tuple
    shape: tuple
    optional_zero: bool = False


def _mamba_bindings(spec: ModelSpec, i: int) -> list:
    """
    Tensor bindings for one Mamba layer.

    Parameters
    ----------
    spec : ModelSpec
        The model spec.
    i : int
        Global layer index.

    Returns
    -------
    list[TensorBinding]
        Bindings for every tensor the layer owns.
    """
    p = f"backbone.layers.{i}."
    di, n, dtr, d, dc = (
        spec.d_inner,
        spec.d_state,
        spec.dt_rank,
        spec.d_model,
        spec.d_conv,
    )
    return [
        TensorBinding("norm", i, (p + "norm.weight",), (d,)),
        TensorBinding("in_proj", i, (p + "mixer.in_proj.weight",), (2 * di, d)),
        TensorBinding("conv_w", i, (p + "mixer.conv1d.weight",), (di, 1, dc)),
        TensorBinding(
            "conv_b",
            i,
            (p + "mixer.conv1d.bias",),
            (di,),
            optional_zero=not spec.conv_bias,
        ),
        TensorBinding("x_proj", i, (p + "mixer.x_proj.weight",), (dtr + 2 * n, di)),
        TensorBinding("dt_w", i, (p + "mixer.dt_proj.weight",), (di, dtr)),
        TensorBinding("dt_b", i, (p + "mixer.dt_proj.bias",), (di,)),
        TensorBinding("a_log", i, (p + "mixer.A_log",), (di, n)),
        TensorBinding("d", i, (p + "mixer.D",), (di,)),
        TensorBinding("out_proj", i, (p + "mixer.out_proj.weight",), (d, di)),
    ]


def _llama_bindings(spec: ModelSpec, i: int) -> list:
    """
    Tensor bindings for one Llama-family layer.

    Parameters
    ----------
    spec : ModelSpec
        The model spec.
    i : int
        Global layer index.

    Returns
    -------
    list[TensorBinding]
        Bindings for every tensor the layer owns.
    """
    p = f"model.layers.{i}."
    d, ffn = spec.d_model, spec.ffn_dim
    qd = spec.n_heads * spec.head_dim
    kd = spec.n_kv_heads * spec.head_dim
    out = [
        TensorBinding("norm", i, (p + "input_layernorm.weight",), (d,)),
        TensorBinding("wq", i, (p + "self_attn.q_proj.weight",), (qd, d)),
        TensorBinding("wk", i, (p + "self_attn.k_proj.weight",), (kd, d)),
        TensorBinding("wv", i, (p + "self_attn.v_proj.weight",), (kd, d)),
        TensorBinding("wo", i, (p + "self_attn.o_proj.weight",), (d, qd)),
        TensorBinding("ffn_norm", i, (p + "post_attention_layernorm.weight",), (d,)),
        TensorBinding("gate", i, (p + "mlp.gate_proj.weight",), (ffn, d)),
        TensorBinding("up", i, (p + "mlp.up_proj.weight",), (ffn, d)),
        TensorBinding("down", i, (p + "mlp.down_proj.weight",), (d, ffn)),
    ]
    if spec.qkv_bias:
        out += [
            TensorBinding("bq", i, (p + "self_attn.q_proj.bias",), (qd,)),
            TensorBinding("bk", i, (p + "self_attn.k_proj.bias",), (kd,)),
            TensorBinding("bv", i, (p + "self_attn.v_proj.bias",), (kd,)),
        ]
    if spec.o_bias:
        out.append(TensorBinding("bo", i, (p + "self_attn.o_proj.bias",), (d,)))
    return out


def tensor_bindings(
    spec: ModelSpec, layer_start: int, layer_end: int, is_first: bool, is_last: bool
) -> list:
    """
    List every tensor a shard needs.

    Parameters
    ----------
    spec : ModelSpec
        The model spec.
    layer_start : int
        First layer of the shard (inclusive).
    layer_end : int
        Last layer of the shard (exclusive).
    is_first : bool
        True if the shard owns the embedding.
    is_last : bool
        True if the shard owns the final norm and language model head.

    Returns
    -------
    list[TensorBinding]
        Bindings in load order. A tied language model head on a shard
        that does not own the embedding is bound to the embedding
        tensor's name.

    Raises
    ------
    ValueError
        If the layer range is invalid.
    """
    if not 0 <= layer_start < layer_end <= spec.n_layers:
        raise ValueError(
            f"invalid layer range [{layer_start}, {layer_end}) for {spec.n_layers} layers"
        )
    mamba = spec.arch == "mamba"
    embed_names = (
        ("backbone.embeddings.weight", "backbone.embedding.weight")
        if mamba
        else ("model.embed_tokens.weight",)
    )
    norm_name = "backbone.norm_f.weight" if mamba else "model.norm.weight"
    head_names = ("lm_head.weight",) + (embed_names if spec.tie_embeddings else ())
    out = []
    if is_first:
        out.append(
            TensorBinding("embed", 0, embed_names, (spec.vocab_size, spec.d_model))
        )
    if not mamba:
        out.append(TensorBinding("rope_freq", 0, (), (spec.head_dim // 2,)))
    for i in range(layer_start, layer_end):
        out += _mamba_bindings(spec, i) if mamba else _llama_bindings(spec, i)
    if is_last:
        out.append(TensorBinding("norm_f", 0, (norm_name,), (spec.d_model,)))
        if not (is_first and spec.tie_embeddings):
            out.append(
                TensorBinding("lm_head", 0, head_names, (spec.vocab_size, spec.d_model))
            )
    return out


# --- memory estimation ---------------------------------------------------

_BYTES_PER_WEIGHT = {"f32": 4.0, "f16": 2.0, "q8": 34.0 / 32.0, "q4": 18.0 / 32.0}

MATRIX_SLOTS = frozenset(
    (
        "embed",
        "lm_head",
        "in_proj",
        "x_proj",
        "dt_w",
        "out_proj",
        "wq",
        "wk",
        "wv",
        "wo",
        "gate",
        "up",
        "down",
    )
)


def _matrix_quant(quant: str, slot: str) -> str:
    """
    Storage format the engine uses for a matrix slot.

    Parameters
    ----------
    quant : str
        Requested quantization: "f32", "f16", "q8" or "q4".
    slot : str
        Slot name.

    Returns
    -------
    str
        The format actually used for that slot.
    """
    if quant in ("f32", "f16"):
        return quant
    if slot in ("embed", "lm_head", "x_proj", "wk", "wv"):
        return "q8"
    if slot == "dt_w":
        return "f32"
    return quant


def estimate_shard_bytes(
    spec: ModelSpec,
    quant: str,
    layer_start: int,
    layer_end: int,
    is_first: bool,
    is_last: bool,
    max_context: int,
    max_chunk: int = 64,
    max_sessions: int = 1,
) -> dict:
    """
    Estimate a shard's resident memory without loading it.

    Parameters
    ----------
    spec : ModelSpec
        The model spec.
    quant : str
        Weight quantization: "f32", "f16", "q8" or "q4".
    layer_start : int
        First layer (inclusive).
    layer_end : int
        Last layer (exclusive).
    is_first : bool
        True if the shard owns the embedding.
    is_last : bool
        True if the shard owns the final norm and head.
    max_context : int
        Per-session context bound.
    max_chunk : int
        Engine prefill chunk size, which sizes scratch buffers.
    max_sessions : int
        Concurrent sessions to provision.

    Returns
    -------
    dict
        Byte counts under "weights", "sessions", "scratch" and "total".
    """
    weights = 0.0
    for b in tensor_bindings(spec, layer_start, layer_end, is_first, is_last):
        n = 1
        for s in b.shape:
            n *= s
        if b.slot in MATRIX_SLOTS:
            fmt = _matrix_quant(quant, b.slot)
            if fmt in ("q8", "q4") and b.shape[1] % 32 != 0:
                fmt = "f32"
            weights += n * _BYTES_PER_WEIGHT[fmt]
        else:
            weights += n * 4.0
    n_local = layer_end - layer_start
    if spec.arch == "mamba":
        per_session = n_local * (
            (spec.d_conv - 1) * spec.d_inner * 4 + spec.d_inner * spec.d_state * 4
        )
        widest = max(spec.d_inner, spec.d_model)
        scratch = (
            max_chunk
            * (2 * spec.d_model + 5 * spec.d_inner + spec.dt_rank + 2 * spec.d_state)
            * 4
        )
    else:
        per_session = 2 * n_local * spec.n_kv_heads * max_context * spec.head_dim * 2
        widest = max(spec.n_heads * spec.head_dim, spec.ffn_dim)
        scratch = (
            max_chunk
            * (
                2 * spec.d_model
                + 2 * spec.n_heads * spec.head_dim
                + 2 * spec.n_kv_heads * spec.head_dim
                + 2 * spec.ffn_dim
            )
            * 4
        )
    scratch += max_chunk * (widest // 32 + 1) * 36
    if is_last:
        scratch += 16 * (spec.vocab_size + spec.d_model) * 4
    sessions = per_session * max_sessions
    return {
        "weights": int(weights),
        "sessions": int(sessions),
        "scratch": int(scratch),
        "total": int(weights + sessions + scratch),
    }


def slot_id(name: str) -> int:
    """
    Numeric engine slot id for a slot name.

    Parameters
    ----------
    name : str
        Slot name.

    Returns
    -------
    int
        The id understood by the engine.
    """
    return native.SLOT[name]

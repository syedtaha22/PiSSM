"""
Tests for model specs, tensor bindings and memory estimation.

Covers config parsing for every supported family, rejection of
unsupported features, rope scaling, the tensor lists a shard needs, and
agreement between the memory estimate and the engine's real footprint.
"""

import json
import math

import numpy as np
import pytest

from inference.checkpoint import CheckpointSource
from inference.runtime import Shard
from inference.spec import (
    UnsupportedModelError,
    estimate_shard_bytes,
    spec_from_config,
    tensor_bindings,
)

LLAMA_CFG = {
    "model_type": "llama",
    "hidden_size": 64,
    "intermediate_size": 192,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 1000,
    "max_position_embeddings": 4096,
    "rope_theta": 10000.0,
    "eos_token_id": [2, 3],
}


class TestFamilies:
    """
    Parsing each supported config.
    """

    def test_mamba(self, mamba_dir):
        """
        A Mamba config maps to the mamba engine with derived sizes.
        """
        spec = spec_from_config(json.loads((mamba_dir / "config.json").read_text()))

        assert spec.arch == "mamba"
        assert spec.d_inner == 2 * spec.d_model
        assert not spec.bcdt_norm
        assert spec.tie_embeddings

    def test_falcon_mamba_enables_bcdt_norm(self, falcon_dir):
        """
        Falcon-Mamba turns on the extra B, C and time-step normalization.
        """
        spec = spec_from_config(json.loads((falcon_dir / "config.json").read_text()))

        assert spec.family == "falcon_mamba"
        assert spec.bcdt_norm

    def test_llama_with_gqa_and_multiple_eos(self):
        """
        Llama keeps grouped-query heads and a list of eos ids.
        """
        spec = spec_from_config(LLAMA_CFG)

        assert (spec.n_heads, spec.n_kv_heads, spec.head_dim) == (4, 2, 16)
        assert spec.eos_token_ids == (2, 3)
        assert len(spec.rope_inv_freq) == 8

    def test_qwen2_has_qkv_bias_only(self):
        """
        Qwen2 uses q, k, v biases and no output bias.
        """
        spec = spec_from_config({**LLAMA_CFG, "model_type": "qwen2"})

        assert spec.qkv_bias and not spec.o_bias

    def test_attention_bias_flag_for_llama(self):
        """
        Llama's attention_bias flag enables all four projection biases.
        """
        spec = spec_from_config({**LLAMA_CFG, "attention_bias": True})

        assert spec.qkv_bias and spec.o_bias

    def test_mistral_context_is_capped_by_sliding_window(self):
        """
        A sliding window caps the usable context, so full attention stays exact.
        """
        spec = spec_from_config(
            {**LLAMA_CFG, "model_type": "mistral", "sliding_window": 512}
        )

        assert spec.max_context == 512

    def test_auto_time_step_rank(self, mamba_dir):
        """
        time_step_rank "auto" resolves to ceil(hidden / 16).
        """
        cfg = json.loads((mamba_dir / "config.json").read_text())
        cfg["time_step_rank"] = "auto"

        assert spec_from_config(cfg).dt_rank == math.ceil(cfg["hidden_size"] / 16)

    def test_rope_parameters_key_is_understood(self):
        """
        The newer rope_parameters layout provides theta.
        """
        cfg = {k: v for k, v in LLAMA_CFG.items() if k != "rope_theta"}
        cfg["rope_parameters"] = {"rope_type": "default", "rope_theta": 500000.0}

        spec = spec_from_config(cfg)

        assert spec.rope_inv_freq[1] == pytest.approx(500000.0 ** (-2 / 16))


class TestRejections:
    """
    Configs the engine cannot run exactly.
    """

    def test_unknown_family(self):
        """
        An unsupported model_type is refused.
        """
        with pytest.raises(UnsupportedModelError, match="not supported"):
            spec_from_config({**LLAMA_CFG, "model_type": "gpt2"})

    def test_mamba_with_biases(self, mamba_dir):
        """
        Mamba with projection biases is refused.
        """
        cfg = json.loads((mamba_dir / "config.json").read_text())
        cfg["use_bias"] = True

        with pytest.raises(UnsupportedModelError, match="bias"):
            spec_from_config(cfg)

    def test_unsupported_rope_type(self):
        """
        A rope scaling the engine does not implement is refused, not approximated.
        """
        cfg = {**LLAMA_CFG, "rope_scaling": {"rope_type": "yarn", "factor": 4.0}}

        with pytest.raises(UnsupportedModelError, match="yarn"):
            spec_from_config(cfg)

    def test_partial_rotary(self):
        """
        Partial rotary embeddings are refused.
        """
        with pytest.raises(UnsupportedModelError, match="partial"):
            spec_from_config({**LLAMA_CFG, "partial_rotary_factor": 0.5})

    def test_mlp_bias(self):
        """
        MLP biases are refused.
        """
        with pytest.raises(UnsupportedModelError, match="MLP"):
            spec_from_config({**LLAMA_CFG, "mlp_bias": True})


class TestRopeScaling:
    """
    Supported rope scalings.
    """

    def test_linear_divides_frequencies(self):
        """
        Linear scaling divides every frequency by the factor.
        """
        base = spec_from_config(LLAMA_CFG).rope_array()
        scaled = spec_from_config(
            {**LLAMA_CFG, "rope_scaling": {"rope_type": "linear", "factor": 4.0}}
        ).rope_array()

        assert np.allclose(scaled, base / 4.0)

    def test_llama3_leaves_high_frequencies_and_scales_low_ones(self):
        """
        Llama 3 scaling keeps fast frequencies and slows the slowest.
        """
        params = {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        }
        base = spec_from_config({**LLAMA_CFG, "head_dim": 128}).rope_array()
        scaled = spec_from_config(
            {**LLAMA_CFG, "head_dim": 128, "rope_scaling": params}
        ).rope_array()

        assert scaled[0] == pytest.approx(base[0])
        assert scaled[-1] == pytest.approx(base[-1] / 8.0)


class TestBindings:
    """
    Tensor lists for shards.
    """

    def test_middle_shard_has_no_embedding_or_head(self):
        """
        A shard in the middle of the model owns only layer tensors.
        """
        spec = spec_from_config(LLAMA_CFG)
        slots = {b.slot for b in tensor_bindings(spec, 1, 2, False, False)}

        assert "embed" not in slots and "lm_head" not in slots and "norm_f" not in slots
        assert "wq" in slots

    def test_untied_last_shard_needs_head_tensor(self):
        """
        When the head is not tied, the last shard binds lm_head.weight.
        """
        spec = spec_from_config(LLAMA_CFG)
        head = [
            b for b in tensor_bindings(spec, 2, 3, False, True) if b.slot == "lm_head"
        ]

        assert head[0].names == ("lm_head.weight",)

    def test_tied_last_shard_reads_the_embedding(self):
        """
        A tied head on a shard without the embedding reads the embedding tensor.
        """
        spec = spec_from_config({**LLAMA_CFG, "tie_word_embeddings": True})
        head = [
            b for b in tensor_bindings(spec, 2, 3, False, True) if b.slot == "lm_head"
        ]

        assert "model.embed_tokens.weight" in head[0].names

    def test_single_shard_does_not_bind_a_tied_head(self):
        """
        When one shard has both ends and the head is tied, it is shared in the engine.
        """
        spec = spec_from_config({**LLAMA_CFG, "tie_word_embeddings": True})

        assert "lm_head" not in {
            b.slot for b in tensor_bindings(spec, 0, 3, True, True)
        }

    @pytest.mark.parametrize("start,end", [(-1, 2), (2, 2), (0, 9), (3, 1)])
    def test_invalid_layer_ranges(self, start, end):
        """
        Out-of-range or empty layer ranges raise ValueError.

        Parameters
        ----------
        start : int
            First layer.
        end : int
            Last layer (exclusive).
        """
        with pytest.raises(ValueError, match="invalid layer range"):
            tensor_bindings(spec_from_config(LLAMA_CFG), start, end, False, False)


@pytest.mark.parametrize("quant", ["f32", "f16", "q8", "q4"])
@pytest.mark.parametrize(
    "fixture", ["mamba_dir", "llama_dir", "qwen2_dir", "falcon_dir"]
)
def test_estimate_matches_engine_weight_bytes(request, fixture, quant):
    """
    The planner's weight estimate equals what the engine actually holds.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Used to look up the checkpoint fixture.
    fixture : str
        Checkpoint fixture name.
    quant : str
        Quantization to build the shard with.
    """
    source = CheckpointSource(str(request.getfixturevalue(fixture)))
    spec = spec_from_config(source.config)
    shard = Shard(spec, 0, spec.n_layers, quant)
    shard.load(source)
    try:
        estimate = estimate_shard_bytes(spec, quant, 0, spec.n_layers, True, True, 128)
        assert estimate["weights"] == shard.weight_bytes
    finally:
        shard.close()

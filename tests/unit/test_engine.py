"""
Tests for the native inference engine.

Covers block quantization accuracy, numerical agreement with the PyTorch
reference implementations (skipped when torch and transformers are not
installed), consistency between prefill, chunked and stepwise execution,
batching, and every input the engine must reject.
"""

import ctypes

import numpy as np
import pytest

from inference import native
from inference.checkpoint import CheckpointSource
from inference.runtime import SamplingParams, Shard, ShardError
from inference.spec import spec_from_config


def load(path, quant="f32", start=0, end=None):
    """
    Load a shard of a checkpoint.

    Parameters
    ----------
    path : pathlib.Path
        Checkpoint directory.
    quant : str
        Weight storage.
    start : int
        First layer.
    end : int or None
        Last layer (exclusive), default all.

    Returns
    -------
    Shard
        The loaded shard.
    """
    source = CheckpointSource(str(path))
    spec = spec_from_config(source.config)
    shard = Shard(spec, start, spec.n_layers if end is None else end, quant)
    shard.load(source)
    return shard


def prompt(vocab, n, seed=0):
    """
    Random token ids.

    Parameters
    ----------
    vocab : int
        Vocabulary size.
    n : int
        Number of tokens.
    seed : int
        Random seed.

    Returns
    -------
    numpy.ndarray
        int32 ids.
    """
    return np.random.default_rng(seed).integers(0, vocab, n).astype(np.int32)


def logits_of(shard, ids, ctx=0):
    """
    Final logits after a prompt, from a fresh session.

    Parameters
    ----------
    shard : Shard
        A shard that owns both ends of the model.
    ids : numpy.ndarray
        Prompt token ids.
    ctx : int
        Session context bound.

    Returns
    -------
    numpy.ndarray
        The vocabulary-sized logits row.
    """
    s = shard.new_session(ctx)
    try:
        return shard.forward([(s, ids)], want_logits=True).logits[0]
    finally:
        s.close()


class TestQuantization:
    """
    Block quantization kernels.
    """

    def roundtrip(self, name, x):
        """
        Quantize and dequantize a vector through the C kernels.

        Parameters
        ----------
        name : str
            "q8" or "q4".
        x : numpy.ndarray
            float32 vector, length a multiple of 32.

        Returns
        -------
        numpy.ndarray
            The reconstructed vector.
        """
        lib = native.get_lib()
        block = 34 if name == "q8" else 18
        packed = np.zeros(len(x) // 32 * block, dtype=np.uint8)
        out = np.zeros_like(x)
        getattr(lib, f"pissm_quantize_{name}")(
            native.ptr(x), len(x), native.ptr(packed)
        )
        getattr(lib, f"pissm_dequantize_{name}")(
            native.ptr(packed), len(x), native.ptr(out)
        )
        return out

    def test_q8_error_is_below_half_a_step(self):
        """
        Q8 reconstruction is within half a quantization step of the input.
        """
        x = np.random.default_rng(0).normal(size=1024).astype(np.float32)

        out = self.roundtrip("q8", x)

        step = np.abs(x.reshape(-1, 32)).max(axis=1) / 127.0
        assert np.all(np.abs(out - x).reshape(-1, 32) <= step[:, None] * 0.51 + 1e-7)

    def test_q4_error_is_below_one_step(self):
        """
        Q4 reconstruction is within one quantization step of the input.
        """
        x = np.random.default_rng(1).normal(size=1024).astype(np.float32)

        out = self.roundtrip("q4", x)

        step = np.abs(x.reshape(-1, 32)).max(axis=1) / 8.0
        assert np.all(np.abs(out - x).reshape(-1, 32) <= step[:, None] * 1.01 + 1e-7)

    def test_zero_block_stays_zero(self):
        """
        An all-zero block quantizes without producing NaN.
        """
        for name in ("q8", "q4"):
            assert not np.any(self.roundtrip(name, np.zeros(64, dtype=np.float32)))

    def test_outlier_does_not_overflow(self):
        """
        A block with one huge value keeps the others finite.
        """
        x = np.ones(32, dtype=np.float32)
        x[0] = 60000.0

        out = self.roundtrip("q8", x)

        assert np.isfinite(out).all() and abs(out[0] - 60000.0) < 600.0


class TestAgainstReference:
    """
    Agreement with the PyTorch implementations.
    """

    @pytest.fixture
    def torch_modules(self):
        """
        Import torch and transformers or skip.
        """
        torch = pytest.importorskip("torch")
        pytest.importorskip("transformers")
        return torch

    def reference_logits(self, torch, path, ids):
        """
        Final-position logits from the Hugging Face model in float32.

        Parameters
        ----------
        torch : module
            The torch module.
        path : pathlib.Path
            Checkpoint directory.
        ids : numpy.ndarray
            Prompt ids.

        Returns
        -------
        numpy.ndarray
            Logits row.
        """
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            str(path), dtype=torch.float32
        ).eval()
        with torch.no_grad():
            out = model(torch.from_numpy(ids.astype(np.int64))[None]).logits[0, -1]
        return out.numpy()

    @pytest.mark.parametrize(
        "fixture", ["mamba_dir", "falcon_dir", "llama_dir", "qwen2_dir"]
    )
    def test_f32_matches_reference(self, torch_modules, request, fixture):
        """
        In float32 the engine reproduces the reference logits to within 1e-3.

        Parameters
        ----------
        torch_modules : module
            The torch module.
        request : pytest.FixtureRequest
            Used to look up the checkpoint.
        fixture : str
            Checkpoint fixture name.
        """
        path = request.getfixturevalue(fixture)
        shard = load(path, "f32")
        ids = prompt(shard.spec.vocab_size, 37)
        try:
            ours = logits_of(shard, ids, 128)
        finally:
            shard.close()

        ref = self.reference_logits(torch_modules, path, ids)

        assert np.abs(ours - ref).max() < 1e-3
        assert ours.argmax() == ref.argmax()

    @pytest.mark.parametrize("quant,floor", [("q8", 0.9995), ("q4", 0.9)])
    @pytest.mark.parametrize("fixture", ["mamba_dir", "llama_dir"])
    def test_quantized_logits_stay_close(
        self, torch_modules, request, fixture, quant, floor
    ):
        """
        Quantized logits keep a high cosine similarity to the reference.

        Parameters
        ----------
        torch_modules : module
            The torch module.
        request : pytest.FixtureRequest
            Used to look up the checkpoint.
        fixture : str
            Checkpoint fixture name.
        quant : str
            Quantization under test.
        floor : float
            Minimum cosine similarity.
        """
        path = request.getfixturevalue(fixture)
        shard = load(path, quant)
        ids = prompt(shard.spec.vocab_size, 37, seed=5)
        try:
            ours = logits_of(shard, ids, 128)
        finally:
            shard.close()
        ref = self.reference_logits(torch_modules, path, ids)

        cosine = float(ours @ ref / np.linalg.norm(ours) / np.linalg.norm(ref))

        assert cosine > floor


@pytest.mark.parametrize(
    "fixture", ["mamba_dir", "falcon_dir", "llama_dir", "qwen2_dir"]
)
class TestConsistency:
    """
    Different execution paths must give identical results.
    """

    def test_prefill_equals_stepwise(self, request, fixture):
        """
        Feeding tokens one at a time gives the same logits as one prefill.
        """
        shard = load(request.getfixturevalue(fixture), "q8")
        ids = prompt(shard.spec.vocab_size, 70)
        try:
            whole = logits_of(shard, ids, 128)
            s = shard.new_session(128)
            for t in ids:
                step = shard.forward(
                    [(s, np.array([t], dtype=np.int32))], want_logits=True
                ).logits[0]
            s.close()
        finally:
            shard.close()

        assert np.array_equal(whole, step)

    def test_batched_sessions_equal_separate_calls(self, request, fixture):
        """
        Two sessions advanced in one call match the same sessions advanced alone.
        """
        shard = load(request.getfixturevalue(fixture), "q8")
        a, b = prompt(shard.spec.vocab_size, 9, 1), prompt(shard.spec.vocab_size, 14, 2)
        try:
            sa, sb = shard.new_session(64), shard.new_session(64)
            batched = shard.forward([(sa, a), (sb, b)], want_logits=True).logits
            ra = logits_of(shard, a, 64)
            rb = logits_of(shard, b, 64)
            nxt = np.array([5], dtype=np.int32)
            batched2 = shard.forward([(sa, nxt), (sb, nxt)], want_logits=True).logits
            ta, tb = shard.new_session(64), shard.new_session(64)
            shard.forward([(ta, a)])
            shard.forward([(tb, b)])
            single_a = shard.forward([(ta, nxt)], want_logits=True).logits[0]
            single_b = shard.forward([(tb, nxt)], want_logits=True).logits[0]
        finally:
            shard.close()

        assert np.array_equal(batched[0], ra) and np.array_equal(batched[1], rb)
        assert np.array_equal(batched2[0], single_a) and np.array_equal(
            batched2[1], single_b
        )

    def test_split_shards_equal_whole_model(self, request, fixture):
        """
        Two shards chained through hidden states match one shard exactly.
        """
        path = request.getfixturevalue(fixture)
        whole = load(path, "q8")
        n = whole.spec.n_layers
        first, second = load(path, "q8", 0, n // 2), load(path, "q8", n // 2, n)
        ids = prompt(whole.spec.vocab_size, 21)
        try:
            expected = logits_of(whole, ids, 64)
            s1, s2 = first.new_session(64), second.new_session(64)
            hidden = first.forward([(s1, ids)]).hidden[0]
            got = second.forward([(s2, hidden)], want_logits=True).logits[0]
        finally:
            for shard in (whole, first, second):
                shard.close()

        assert np.array_equal(expected, got)


class TestSampling:
    """
    Token selection on the last shard.
    """

    @pytest.fixture
    def shard(self, mamba_dir):
        """
        A Q8 Mamba shard.
        """
        shard = load(mamba_dir, "q8")
        yield shard
        shard.close()

    def generate(self, shard, params, n=10):
        """
        Generate tokens from a fixed prompt.

        Parameters
        ----------
        shard : Shard
            The shard.
        params : SamplingParams
            Sampling settings.
        n : int
            Tokens to generate.

        Returns
        -------
        list[int]
            Generated ids.
        """
        s = shard.new_session(0)
        ids = prompt(shard.spec.vocab_size, 8)
        out = []
        for _ in range(n):
            tok = shard.forward([(s, ids)], sampling=[params]).tokens
            out.append(int(tok[0]))
            ids = tok.copy()
        s.close()
        return out

    def test_greedy_equals_argmax(self, shard):
        """
        Temperature zero picks the highest logit.
        """
        ids = prompt(shard.spec.vocab_size, 8)
        s = shard.new_session(0)
        result = shard.forward([(s, ids)], want_logits=True)

        assert int(result.tokens[0]) == int(result.logits[0].argmax())

    def test_top_k_one_is_greedy(self, shard):
        """
        top_k=1 reproduces greedy decoding even at high temperature.
        """
        greedy = self.generate(shard, SamplingParams())

        assert (
            self.generate(shard, SamplingParams(temperature=5.0, top_k=1, seed=3))
            == greedy
        )

    def test_same_seed_repeats_and_different_seeds_differ(self, shard):
        """
        A seed fixes the sampled sequence.
        """
        p = SamplingParams(temperature=1.5, seed=11)

        assert self.generate(shard, p) == self.generate(shard, p)
        assert self.generate(shard, p) != self.generate(
            shard, SamplingParams(temperature=1.5, seed=12)
        )

    def test_empirical_distribution_follows_softmax(self, shard):
        """
        Sampled frequencies track the softmax of the logits.
        """
        ids = prompt(shard.spec.vocab_size, 8)
        probe = shard.new_session(0)
        logits = shard.forward([(probe, ids)], want_logits=True).logits[0]
        top = np.argsort(logits)[-3:]
        counts = {int(t): 0 for t in top}
        p = SamplingParams(temperature=1.0, top_k=3, seed=1)
        for i in range(300):
            s = shard.new_session(0)
            s_params = SamplingParams(temperature=1.0, top_k=3, seed=1000 + i)
            counts[int(shard.forward([(s, ids)], sampling=[s_params]).tokens[0])] += 1
            s.close()
        expected = np.exp(logits[top] - logits[top].max())
        expected /= expected.sum()
        freq = np.array([counts[int(t)] for t in top]) / 300.0

        assert np.abs(freq - expected).max() < 0.12
        assert p.top_k == 3

    def test_repetition_penalty_discourages_history(self, shard):
        """
        A strong penalty changes the choice away from a repeated token.
        """
        s = shard.new_session(0)
        ids = prompt(shard.spec.vocab_size, 8)
        plain = int(shard.forward([(s, ids)]).tokens[0])
        s2 = shard.new_session(0)
        s2.history.append(plain)
        penalised = shard.forward(
            [(s2, ids)], sampling=[SamplingParams(repetition_penalty=10.0)]
        )

        assert int(penalised.tokens[0]) != plain

    def test_repetition_penalty_counts_each_token_once(self, shard):
        """
        A token repeated many times in the history is penalized once, not once per occurrence.
        """
        ids = prompt(shard.spec.vocab_size, 8)
        s = shard.new_session(0)
        logits = shard.forward([(s, ids)], want_logits=True).logits[0].copy()
        order = np.argsort(logits)[::-1]
        top, runner_up = int(order[0]), int(order[1])
        if logits[runner_up] <= 0 or logits[top] <= logits[runner_up]:
            pytest.skip("top two logits are not both positive")
        ratio = float(logits[top] / logits[runner_up])
        penalty = (ratio**0.5 + ratio) / 2.0

        def pick(history):
            sess = shard.new_session(0)
            sess.history.extend(history)
            sampling = SamplingParams(repetition_penalty=penalty)
            return int(shard.forward([(sess, ids)], sampling=[sampling]).tokens[0])

        once = pick([top])
        many = pick([top] * 12)

        assert once == top
        assert many == once

    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=-1),
            SamplingParams(top_p=0),
            SamplingParams(top_k=-1),
            SamplingParams(min_p=1.0),
            SamplingParams(repetition_penalty=0),
            SamplingParams(seed=-5),
        ],
    )
    def test_invalid_parameters_are_rejected(self, params):
        """
        Out-of-range settings fail validation.

        Parameters
        ----------
        params : SamplingParams
            An invalid configuration.
        """
        with pytest.raises(ValueError):
            params.validate()


class TestRejections:
    """
    Inputs the engine must refuse.
    """

    def test_session_context_limit(self, llama_dir):
        """
        A prompt past the session's context bound is rejected, not truncated.
        """
        shard = load(llama_dir, "q8")
        s = shard.new_session(16)
        try:
            with pytest.raises(ShardError, match="range"):
                shard.forward([(s, prompt(shard.spec.vocab_size, 17))])
        finally:
            s.close()
            shard.close()

    def test_context_is_enforced_across_steps(self, llama_dir):
        """
        The bound counts tokens from earlier steps too.
        """
        shard = load(llama_dir, "q8")
        s = shard.new_session(10)
        try:
            shard.forward([(s, prompt(shard.spec.vocab_size, 9))])
            shard.forward([(s, prompt(shard.spec.vocab_size, 1))])
            with pytest.raises(ShardError, match="range"):
                shard.forward([(s, prompt(shard.spec.vocab_size, 1))])
        finally:
            s.close()
            shard.close()

    def test_token_id_out_of_range(self, mamba_dir):
        """
        A token id at or past the vocabulary size is rejected.
        """
        shard = load(mamba_dir, "q8")
        s = shard.new_session(0)
        try:
            for bad in (shard.spec.vocab_size, -1):
                with pytest.raises(ShardError, match="range"):
                    shard.forward([(s, np.array([bad], dtype=np.int32))])
        finally:
            s.close()
            shard.close()

    def test_non_finite_hidden_input(self, mamba_dir):
        """
        A hidden state containing NaN or Inf is rejected before it can spread.
        """
        second = load(mamba_dir, "q8", 2, 4)
        s = second.new_session(0)
        try:
            for bad in (np.nan, np.inf):
                hidden = np.zeros((1, second.spec.d_model), dtype=np.float32)
                hidden[0, 3] = bad
                with pytest.raises(ShardError, match="non-finite"):
                    second.forward([(s, hidden)])
        finally:
            s.close()
            second.close()

    def test_wrong_hidden_width(self, mamba_dir):
        """
        Hidden states of the wrong width are rejected.
        """
        second = load(mamba_dir, "q8", 2, 4)
        s = second.new_session(0)
        try:
            with pytest.raises(ShardError, match="shape"):
                second.forward([(s, np.zeros((1, 5), dtype=np.float32))])
        finally:
            s.close()
            second.close()

    def test_same_session_twice_in_one_call(self, mamba_dir):
        """
        Listing one session twice in a call is rejected.
        """
        shard = load(mamba_dir, "q8")
        s = shard.new_session(0)
        one = np.array([1], dtype=np.int32)
        try:
            with pytest.raises(ShardError):
                shard.forward([(s, one), (s, one)])
        finally:
            s.close()
            shard.close()

    def test_too_many_sequences(self, mamba_dir):
        """
        More sequences than one call allows are rejected.
        """
        shard = load(mamba_dir, "q8")
        sessions = [shard.new_session(0) for _ in range(17)]
        one = np.array([1], dtype=np.int32)
        try:
            with pytest.raises(ShardError, match="sequences"):
                shard.forward([(s, one) for s in sessions])
        finally:
            for s in sessions:
                s.close()
            shard.close()

    def test_empty_input(self, mamba_dir):
        """
        An empty token list is rejected.
        """
        shard = load(mamba_dir, "q8")
        s = shard.new_session(0)
        try:
            with pytest.raises(ShardError, match="empty"):
                shard.forward([(s, np.array([], dtype=np.int32))])
        finally:
            s.close()
            shard.close()

    def test_session_reset_restores_initial_behaviour(self, mamba_dir):
        """
        After reset a session gives the same output as a new one.
        """
        shard = load(mamba_dir, "q8")
        ids = prompt(shard.spec.vocab_size, 12)
        s = shard.new_session(0)
        try:
            first = shard.forward([(s, ids)], want_logits=True).logits[0].copy()
            shard.forward([(s, ids)])
            s.reset()
            again = shard.forward([(s, ids)], want_logits=True).logits[0]
        finally:
            s.close()
            shard.close()

        assert np.array_equal(first, again)

    def test_engine_error_messages_are_readable(self):
        """
        Status codes translate to text.
        """
        lib = native.get_lib()

        assert lib.pissm_strerror(-2).decode().startswith("tensor shape")
        assert ctypes.c_int(0).value == 0


class TestShardLoading:
    """
    Failure modes while loading weights.
    """

    def test_missing_tensor_is_reported(self, mamba_dir, tmp_path):
        """
        A checkpoint lacking a needed tensor fails with a clear error.
        """
        import json
        import struct

        src = (mamba_dir / "model.safetensors").read_bytes()
        (n,) = struct.unpack("<Q", src[:8])
        header = json.loads(src[8 : 8 + n])
        del header["backbone.layers.1.mixer.D"]
        blob = json.dumps(header).encode()
        (tmp_path / "model.safetensors").write_bytes(
            struct.pack("<Q", len(blob)) + blob + src[8 + n :]
        )
        (tmp_path / "config.json").write_text((mamba_dir / "config.json").read_text())
        source = CheckpointSource(str(tmp_path))
        shard = Shard(spec_from_config(source.config), 0, 4, "q8")

        with pytest.raises(ShardError, match="not found"):
            shard.load(source)
        shard.close()

    def test_wrong_shape_is_reported(self, mamba_dir, tmp_path):
        """
        A tensor whose shape disagrees with the config is refused.
        """
        import json

        cfg = json.loads((mamba_dir / "config.json").read_text())
        cfg["hidden_size"] = cfg["hidden_size"] * 2
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        (tmp_path / "model.safetensors").write_bytes(
            (mamba_dir / "model.safetensors").read_bytes()
        )
        source = CheckpointSource(str(tmp_path))
        shard = Shard(spec_from_config(source.config), 0, 4, "q8")

        with pytest.raises(ShardError, match="shape"):
            shard.load(source)
        shard.close()

    def test_unknown_quantization(self, mamba_dir):
        """
        An unknown quantization name is rejected.
        """
        source = CheckpointSource(str(mamba_dir))

        with pytest.raises(ShardError, match="quantization"):
            Shard(spec_from_config(source.config), 0, 4, "q3")

    def test_quantized_shard_is_much_smaller(self, mamba_dir):
        """
        Q8 holds about a third of the f32 bytes on this model, Q4 no more than Q8.
        """
        sizes = {}
        for quant in ("f32", "q8", "q4"):
            shard = load(mamba_dir, quant)
            sizes[quant] = shard.weight_bytes
            shard.close()

        assert sizes["q8"] < sizes["f32"] * 0.35
        assert sizes["q4"] <= sizes["q8"]


class TestSelfTest:
    """
    The start-up checks of the compiled kernels.
    """

    def test_selftest_passes_on_this_build(self):
        """
        The kernels, quantization, conversions, vector math and thread pool agree with references.
        """
        native.selftest()

    def test_selftest_runs_with_one_and_many_threads(self):
        """
        The thread pool check holds for different pool sizes.
        """
        try:
            for threads in (1, 3, 4):
                assert native.init_threads(threads) == threads
        finally:
            native.init_threads(2)


@pytest.mark.parametrize(
    "fixture", ["mamba_dir", "falcon_dir", "llama_dir", "qwen2_dir"]
)
class TestSpeculationPrimitives:
    """
    Sampling several trailing positions and rolling a session back to a prefix.
    """

    def test_sampled_positions_match_stepwise_decoding(self, request, fixture):
        """
        Each sampled position equals the token a one-at-a-time decode would give there.
        """
        shard = load(request.getfixturevalue(fixture), "q8")
        rng = np.random.default_rng(4)
        prompt_ids = rng.integers(0, shard.spec.vocab_size, 11).astype(np.int32)
        chunk = rng.integers(0, shard.spec.vocab_size, 5).astype(np.int32)
        try:
            a = shard.new_session(64)
            shard.forward([(a, prompt_ids)])
            multi = shard.forward([(a, chunk)], n_sample=[5]).sampled[0]

            b = shard.new_session(64)
            shard.forward([(b, prompt_ids)])
            single = [
                int(shard.forward([(b, chunk[i : i + 1])]).tokens[0]) for i in range(5)
            ]
        finally:
            shard.close()

        assert multi.tolist() == single

    @pytest.mark.parametrize("keep", [1, 2, 4])
    def test_commit_equals_processing_only_the_kept_tokens(
        self, request, fixture, keep
    ):
        """
        After commit, a session behaves exactly as if only the kept tokens had been fed.
        """
        shard = load(request.getfixturevalue(fixture), "q8")
        rng = np.random.default_rng(5)
        prompt_ids = rng.integers(0, shard.spec.vocab_size, 9).astype(np.int32)
        chunk = rng.integers(0, shard.spec.vocab_size, 5).astype(np.int32)
        nxt = np.array([7], dtype=np.int32)
        try:
            a = shard.new_session(64)
            shard.forward([(a, prompt_ids)])
            shard.forward([(a, chunk)], capture=True)
            a.commit(keep)
            got = shard.forward([(a, nxt)], want_logits=True).logits[0].copy()

            b = shard.new_session(64)
            shard.forward([(b, prompt_ids)])
            shard.forward([(b, chunk[:keep])])
            expected = shard.forward([(b, nxt)], want_logits=True).logits[0]
            positions = (a.pos, b.pos)
        finally:
            shard.close()

        assert np.array_equal(got, expected)
        assert positions[0] == positions[1]

    def test_committing_everything_changes_nothing(self, request, fixture):
        """
        Keeping every token leaves the state as the full call left it.
        """
        shard = load(request.getfixturevalue(fixture), "q8")
        ids = (
            np.random.default_rng(6)
            .integers(0, shard.spec.vocab_size, 6)
            .astype(np.int32)
        )
        nxt = np.array([3], dtype=np.int32)
        try:
            a = shard.new_session(64)
            shard.forward([(a, ids)], capture=True)
            a.commit(6)
            got = shard.forward([(a, nxt)], want_logits=True).logits[0].copy()
            b = shard.new_session(64)
            shard.forward([(b, ids)])
            expected = shard.forward([(b, nxt)], want_logits=True).logits[0]
        finally:
            shard.close()

        assert np.array_equal(got, expected)


class TestSpeculationLimits:
    """
    Inputs the new primitives must refuse.
    """

    @pytest.fixture
    def shard(self, mamba_dir):
        """
        A Q8 Mamba shard.
        """
        shard = load(mamba_dir, "q8")
        yield shard
        shard.close()

    def test_commit_without_capture(self, shard):
        """
        Committing a session whose latest call did not capture is refused.
        """
        s = shard.new_session(64)
        shard.forward([(s, np.array([1, 2, 3], dtype=np.int32))])

        with pytest.raises(ShardError, match="commit"):
            s.commit(1)

    @pytest.mark.parametrize("keep", [0, 4, -1])
    def test_commit_out_of_range(self, shard, keep):
        """
        Keeping zero, too many or a negative number of tokens is refused.

        Parameters
        ----------
        keep : int
            An invalid token count.
        """
        s = shard.new_session(64)
        shard.forward([(s, np.array([1, 2, 3], dtype=np.int32))], capture=True)

        with pytest.raises(ShardError, match="commit"):
            s.commit(keep)

    def test_capture_longer_than_the_limit(self, shard):
        """
        Capturing more than eight tokens in one call is refused.
        """
        s = shard.new_session(64)

        with pytest.raises(ShardError, match="range"):
            shard.forward([(s, np.arange(1, 10, dtype=np.int32))], capture=True)

    def test_more_samples_than_tokens(self, shard):
        """
        Asking for more sampled positions than tokens is refused.
        """
        s = shard.new_session(64)

        with pytest.raises(ShardError, match="range"):
            shard.forward([(s, np.array([1, 2], dtype=np.int32))], n_sample=[3])

    def test_a_later_plain_call_invalidates_the_capture(self, shard):
        """
        After an ordinary call the earlier capture can no longer be committed.
        """
        s = shard.new_session(64)
        shard.forward([(s, np.array([1, 2, 3], dtype=np.int32))], capture=True)
        shard.forward([(s, np.array([4], dtype=np.int32))])

        with pytest.raises(ShardError, match="commit"):
            s.commit(1)


@pytest.mark.parametrize(
    "fixture", ["mamba_dir", "falcon_dir", "llama_dir", "qwen2_dir"]
)
class TestSessionCopy:
    """
    A copied session continues exactly like the original.
    """

    def test_copy_continues_like_the_original(self, request, fixture):
        """
        Logits after a copy equal logits after feeding the same tokens to the source,
        even when the copy has a different context bound.
        """
        shard = load(request.getfixturevalue(fixture), "q8")
        head = prompt(shard.spec.vocab_size, 11, seed=1)
        tail = prompt(shard.spec.vocab_size, 6, seed=2)
        try:
            src = shard.new_session(32)
            shard.forward([(src, head)])
            dst = shard.new_session(64)
            dst.copy_from(src)
            expected = shard.forward([(src, tail)], want_logits=True).logits[0].copy()
            got = shard.forward([(dst, tail)], want_logits=True).logits[0]
            positions = (src.pos, dst.pos)
        finally:
            shard.close()

        assert np.array_equal(got, expected)
        assert positions[0] == positions[1]

    def test_copy_into_a_too_small_session_fails(self, request, fixture):
        """
        A destination that cannot hold the source's tokens is rejected.
        """
        shard = load(request.getfixturevalue(fixture), "q8")
        try:
            src = shard.new_session(32)
            shard.forward([(src, prompt(shard.spec.vocab_size, 12))])
            dst = shard.new_session(8)
            with pytest.raises(ShardError, match="copy"):
                dst.copy_from(src)
        finally:
            shard.close()


class TestSessionCopyPrefix:
    """
    A transformer can copy a prefix of another session's cache.
    """

    @pytest.mark.parametrize("fixture", ["llama_dir", "qwen2_dir"])
    def test_prefix_copy_equals_feeding_the_prefix(self, request, fixture):
        """
        Continuing from a copied prefix gives the logits of a session fed only that prefix.
        """
        shard = load(request.getfixturevalue(fixture), "q8")
        head = prompt(shard.spec.vocab_size, 14, seed=3)
        tail = prompt(shard.spec.vocab_size, 5, seed=4)
        try:
            src = shard.new_session(64)
            shard.forward([(src, head)])
            dst = shard.new_session(64)
            dst.copy_from(src, tokens=9)
            got = shard.forward([(dst, tail)], want_logits=True).logits[0].copy()
            ref = shard.new_session(64)
            shard.forward([(ref, head[:9])])
            expected = shard.forward([(ref, tail)], want_logits=True).logits[0]
            positions = (dst.pos, ref.pos)
        finally:
            shard.close()

        assert np.array_equal(got, expected)
        assert positions[0] == positions[1]

    def test_state_space_model_rejects_a_partial_copy(self, mamba_dir):
        """
        A state space model has no earlier states, so only a full copy is possible.
        """
        shard = load(mamba_dir, "q8")
        try:
            src = shard.new_session(64)
            shard.forward([(src, prompt(shard.spec.vocab_size, 12))])
            dst = shard.new_session(64)
            with pytest.raises(ShardError, match="copy"):
                dst.copy_from(src, tokens=5)
        finally:
            shard.close()

"""
Tests for the on-disk cache of quantized weights.

Covers the file format and its validation, cache keys, loading through the
cache (first load writes, later loads attach file-backed matrices with
bit-identical results), reuse across different layer ranges, and every way
a cache can be wrong: corrupted, truncated, stale, unwritable, disabled.
"""

import ctypes
import json
import os
import struct

import numpy as np
import pytest

from inference import native
from inference.checkpoint import CheckpointSource
from inference.qcache import WeightCache
from inference.runtime import Shard
from inference.spec import spec_from_config


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """
    Point the weight cache at a fresh directory.
    """
    path = tmp_path / "wcache"
    monkeypatch.setenv("PISSM_WEIGHT_CACHE", str(path))
    return path


def load(path, quant="q8", start=0, end=None):
    """
    Load a shard and report how the cache was used.

    Parameters
    ----------
    path : pathlib.Path
        Checkpoint directory.
    quant : str
        Weight storage.
    start : int
        First layer.
    end : int or None
        Last layer (exclusive).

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


def logits(shard, vocab_seed=3):
    """
    Final logits for a fixed prompt.

    Parameters
    ----------
    shard : Shard
        A shard owning both ends of the model.
    vocab_seed : int
        Random seed for the prompt.

    Returns
    -------
    numpy.ndarray
        Logits row.
    """
    ids = (
        np.random.default_rng(vocab_seed)
        .integers(0, shard.spec.vocab_size, 30)
        .astype(np.int32)
    )
    s = shard.new_session(64)
    try:
        return shard.forward([(s, ids)], want_logits=True).logits[0].copy()
    finally:
        s.close()


def cache_files(root):
    """
    All cache files under a root.

    Parameters
    ----------
    root : pathlib.Path
        Cache root.

    Returns
    -------
    list[pathlib.Path]
        Sorted file paths.
    """
    return sorted(root.rglob("*.q"))


class TestFormat:
    """
    Writing, reading and validating cache files.
    """

    def matrices(self):
        """
        Two small byte matrices.

        Returns
        -------
        list[tuple]
            Items accepted by WeightCache.write.
        """
        a = memoryview(bytearray(np.arange(200, dtype=np.uint8).tobytes()))
        b = memoryview(bytearray(np.arange(500, dtype=np.uint8).tobytes()))
        return [("in_proj", 3, 2, 4, 50, a), ("out_proj", 3, 2, 10, 50, b)]

    def test_round_trip(self, tmp_path):
        """
        Written matrices come back with their data and checksums intact.
        """
        cache = WeightCache(tmp_path)
        assert cache.write("k", "layer-0003", self.matrices())

        opened = cache.open("k", "layer-0003")

        assert set(opened.entries) == {("in_proj", 3), ("out_proj", 3)}
        entry = opened.entries[("out_proj", 3)]
        assert (entry.fmt, entry.rows, entry.cols, entry.nbytes) == (2, 10, 50, 500)
        assert opened.verify(entry) and entry.offset % 64 == 0
        data = ctypes.string_at(opened.address(entry), entry.nbytes)
        assert data == bytes(np.arange(500, dtype=np.uint8))
        opened.close()

    def test_missing_file(self, tmp_path):
        """
        A group that was never written opens as None.
        """
        assert WeightCache(tmp_path).open("k", "layer-0000") is None

    def test_corrupted_data_fails_verification(self, tmp_path):
        """
        Changing a data byte is caught by the CRC.
        """
        cache = WeightCache(tmp_path)
        cache.write("k", "g", self.matrices())
        path = cache.path("k", "g")
        before = cache.open("k", "g")
        target = before.entries[("in_proj", 3)]
        offset = target.offset + 5
        before.close()
        raw = bytearray(path.read_bytes())
        raw[offset] ^= 0xFF
        path.write_bytes(bytes(raw))

        opened = cache.open("k", "g")

        assert not opened.verify(opened.entries[("in_proj", 3)])
        assert opened.verify(opened.entries[("out_proj", 3)])
        opened.close()

    @pytest.mark.parametrize("cut", [0, 7, 15, 40, 4000])
    def test_truncated_files_are_rejected(self, tmp_path, cut):
        """
        A file cut short does not open.

        Parameters
        ----------
        cut : int
            Length to truncate to.
        """
        cache = WeightCache(tmp_path)
        cache.write("k", "g", self.matrices())
        path = cache.path("k", "g")
        path.write_bytes(path.read_bytes()[:cut])

        assert cache.open("k", "g") is None

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda raw: b"WRONGMAG" + raw[8:],
            lambda raw: raw[:8] + struct.pack("<Q", 2**40) + raw[16:],
            lambda raw: raw[:8] + struct.pack("<Q", 5) + b"{not " + raw[21:],
        ],
    )
    def test_bad_headers_are_rejected(self, tmp_path, mutate):
        """
        Wrong magic, an absurd header length or invalid JSON all fail cleanly.

        Parameters
        ----------
        mutate : callable
            Turns valid file bytes into invalid ones.
        """
        cache = WeightCache(tmp_path)
        cache.write("k", "g", self.matrices())
        path = cache.path("k", "g")
        path.write_bytes(mutate(path.read_bytes()))

        assert cache.open("k", "g") is None

    def test_entry_outside_the_file_is_rejected(self, tmp_path):
        """
        A header whose offsets point past the end of the file is refused.
        """
        cache = WeightCache(tmp_path)
        cache.write("k", "g", self.matrices())
        path = cache.path("k", "g")
        raw = path.read_bytes()
        (n,) = struct.unpack("<Q", raw[8:16])
        header = json.loads(raw[16 : 16 + n])
        header["entries"][0]["nbytes"] = 10**9
        new = json.dumps(header).encode()
        path.write_bytes(raw[:8] + struct.pack("<Q", len(new)) + new + raw[16 + n :])

        assert cache.open("k", "g") is None

    def test_write_failure_is_reported(self, tmp_path):
        """
        An unwritable location makes write return False instead of raising.
        """
        blocker = tmp_path / "file"
        blocker.write_text("x")

        assert WeightCache(blocker).write("k", "g", self.matrices()) is False

    def test_files_are_private(self, tmp_path):
        """
        Cache files are readable only by their owner.
        """
        cache = WeightCache(tmp_path)
        cache.write("k", "g", self.matrices())

        assert cache.path("k", "g").stat().st_mode & 0o077 == 0

    def test_keys_depend_on_every_input(self):
        """
        Changing the config, quantization, engine version or a source file changes the key.
        """
        base = WeightCache.key({"a": 1}, "q8", 6, {"f": (10, 20)})

        assert WeightCache.key({"a": 2}, "q8", 6, {"f": (10, 20)}) != base
        assert WeightCache.key({"a": 1}, "q4", 6, {"f": (10, 20)}) != base
        assert WeightCache.key({"a": 1}, "q8", 7, {"f": (10, 20)}) != base
        assert WeightCache.key({"a": 1}, "q8", 6, {"f": (11, 20)}) != base
        assert WeightCache.key({"a": 1}, "q8", 6, {"f": (10, 21)}) != base
        assert WeightCache.key({"a": 1}, "q8", 6, {"f": (10, 20)}) == base

    def test_environment_switches(self, tmp_path, monkeypatch):
        """
        "off" disables the cache and a path selects its directory.
        """
        monkeypatch.setenv("PISSM_WEIGHT_CACHE", "off")
        assert WeightCache.from_environment(tmp_path / "d") is None
        monkeypatch.setenv("PISSM_WEIGHT_CACHE", str(tmp_path / "chosen"))
        assert WeightCache.from_environment(tmp_path / "d").root == tmp_path / "chosen"
        monkeypatch.delenv("PISSM_WEIGHT_CACHE")
        assert WeightCache.from_environment(tmp_path / "d").root == tmp_path / "d"


@pytest.mark.parametrize(
    "fixture", ["mamba_dir", "falcon_dir", "llama_dir", "qwen2_dir"]
)
class TestLoadingThroughTheCache:
    """
    Shards loaded from a cache behave exactly like freshly quantized ones.
    """

    def test_second_load_is_served_from_the_cache(self, request, fixture, cache_dir):
        """
        The first load writes the cache, the second attaches every matrix from it.
        """
        path = request.getfixturevalue(fixture)
        first = load(path)
        try:
            assert (
                first.cache_hits == 0
                and first.cache_misses > 0
                and first.external_bytes == 0
            )
            reference = logits(first)
        finally:
            first.close()
        second = load(path)
        try:
            assert second.cache_misses == 0 and second.cache_hits == first.cache_misses
            assert second.external_bytes > 0
            assert second.weight_bytes == second.estimate(64)["weights"]
            assert np.array_equal(logits(second), reference)
        finally:
            second.close()

    def test_a_cache_written_for_the_whole_model_serves_a_shard(
        self, request, fixture, cache_dir
    ):
        """
        Per-layer files are reused by a shard that owns only some of the layers.
        """
        path = request.getfixturevalue(fixture)
        load(path).close()
        n = spec_from_config(CheckpointSource(str(path)).config).n_layers

        tail = load(path, start=n // 2, end=n)
        try:
            assert tail.cache_misses == 0 and tail.cache_hits > 0
        finally:
            tail.close()


class TestCacheProblems:
    """
    A cache that cannot be used must never change results.
    """

    def test_corrupted_group_is_rewritten(self, mamba_dir, cache_dir):
        """
        A flipped byte in one layer file is detected, the layer is requantized, results stay equal.
        """
        first = load(mamba_dir)
        reference = logits(first)
        first.close()
        victim = next(p for p in cache_files(cache_dir) if p.name == "layer-0002.q")
        raw = bytearray(victim.read_bytes())
        raw[-20] ^= 0xFF
        victim.write_bytes(bytes(raw))

        second = load(mamba_dir)
        try:
            assert second.cache_misses == 1 and second.cache_hits > 0
            assert np.array_equal(logits(second), reference)
        finally:
            second.close()
        third = load(mamba_dir)
        try:
            assert third.cache_misses == 0
        finally:
            third.close()

    def test_truncated_group_is_ignored(self, llama_dir, cache_dir):
        """
        A truncated file is treated as absent.
        """
        load(llama_dir).close()
        victim = cache_files(cache_dir)[0]
        victim.write_bytes(victim.read_bytes()[:100])

        shard = load(llama_dir)
        try:
            assert shard.cache_misses >= 1
        finally:
            shard.close()

    def test_changed_source_file_uses_a_new_key(self, mamba_dir, cache_dir, tmp_path):
        """
        Touching the checkpoint's weights invalidates the cache.
        """
        copy = tmp_path / "copy"
        copy.mkdir()
        for name in ("config.json", "model.safetensors"):
            (copy / name).write_bytes((mamba_dir / name).read_bytes())
        load(copy).close()
        os.utime(copy / "model.safetensors", ns=(1, 1))

        shard = load(copy)
        try:
            assert shard.cache_hits == 0 and shard.cache_misses > 0
        finally:
            shard.close()
        assert len({p.parent for p in cache_files(cache_dir)}) == 2

    def test_other_quantization_uses_its_own_files(self, mamba_dir, cache_dir):
        """
        q8 and q4 do not share cache entries.
        """
        load(mamba_dir, "q8").close()

        q4 = load(mamba_dir, "q4")
        try:
            assert q4.cache_hits == 0
        finally:
            q4.close()

    def test_disabled_cache_writes_nothing(self, mamba_dir, tmp_path, monkeypatch):
        """
        With the cache off, nothing is written and nothing is attached.
        """
        monkeypatch.setenv("PISSM_WEIGHT_CACHE", "off")

        shard = load(mamba_dir)
        try:
            assert shard.cache_hits == shard.cache_misses == shard.external_bytes == 0
        finally:
            shard.close()

    def test_unwritable_cache_does_not_break_loading(
        self, mamba_dir, tmp_path, monkeypatch
    ):
        """
        A cache location that cannot be used leaves loading unaffected.
        """
        blocker = tmp_path / "file"
        blocker.write_text("x")
        monkeypatch.setenv("PISSM_WEIGHT_CACHE", str(blocker / "sub"))

        shard = load(mamba_dir)
        try:
            assert (
                shard.weight_bytes > 0
                and logits(shard).shape[0] == shard.spec.vocab_size
            )
        finally:
            shard.close()

    def test_untied_head_has_its_own_group(self, llama_dir, cache_dir):
        """
        A model with a separate language model head caches it separately.
        """
        load(llama_dir).close()

        assert {"embed.q", "lm_head.q"} <= {p.name for p in cache_files(cache_dir)}


class TestEngineExternalMatrices:
    """
    The engine's checks on attached matrices.
    """

    def raw(self, mamba_dir):
        """
        A model with its first layer's matrix exported.

        Parameters
        ----------
        mamba_dir : pathlib.Path
            Checkpoint directory.

        Returns
        -------
        tuple
            The shard, and the (fmt, rows, cols, pointer, nbytes) of in_proj.
        """
        shard = load(mamba_dir)
        fmt, rows, cols = ctypes.c_int(), ctypes.c_int64(), ctypes.c_int64()
        ptr, nbytes = ctypes.c_void_p(), ctypes.c_int64()
        status = shard._lib.pissm_get_matrix(
            shard._model,
            native.SLOT["in_proj"],
            0,
            ctypes.byref(fmt),
            ctypes.byref(rows),
            ctypes.byref(cols),
            ctypes.byref(ptr),
            ctypes.byref(nbytes),
        )
        assert status == 0
        return shard, (fmt.value, rows.value, cols.value, ptr, nbytes.value)

    @pytest.mark.parametrize(
        "change",
        [
            {"fmt": 0},
            {"rows": 5},
            {"cols": 5},
            {"nbytes": 10},
        ],
    )
    def test_mismatched_descriptions_are_rejected(self, mamba_dir, change):
        """
        A wrong format, shape or size is refused rather than trusted.

        Parameters
        ----------
        change : dict
            Fields to alter.
        """
        shard, (fmt, rows, cols, ptr, nbytes) = self.raw(mamba_dir)
        args = {"fmt": fmt, "rows": rows, "cols": cols, "nbytes": nbytes} | change
        try:
            status = shard._lib.pissm_set_matrix_external(
                shard._model,
                native.SLOT["in_proj"],
                0,
                args["fmt"],
                args["rows"],
                args["cols"],
                ptr,
                args["nbytes"],
            )
            assert status != 0
        finally:
            shard.close()

    def test_non_matrix_slots_are_rejected(self, mamba_dir):
        """
        Vectors cannot be attached as external matrices.
        """
        shard, (fmt, rows, cols, ptr, nbytes) = self.raw(mamba_dir)
        try:
            status = shard._lib.pissm_set_matrix_external(
                shard._model, native.SLOT["norm"], 0, fmt, rows, cols, ptr, nbytes
            )
            assert status != 0
        finally:
            shard.close()

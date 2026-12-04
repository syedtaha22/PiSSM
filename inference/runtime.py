"""
Shard execution on the native engine.

A Shard owns the weights of a contiguous layer range (plus the embedding
on the first shard and the final norm and head on the last) and runs
forward passes for any number of Sessions. A Session holds one
request's recurrent state or key/value cache. Forward calls over
several sessions share a single pass over the weights.
"""

import ctypes
import logging
import threading
from dataclasses import dataclass, field

import numpy as np

from inference import native
from inference.checkpoint import CheckpointError, CheckpointSource
from inference.qcache import WeightCache
from inference.safetensors_io import SafetensorsError, SafetensorsFile
from inference.spec import (
    MATRIX_SLOTS,
    ModelSpec,
    estimate_shard_bytes,
    slot_id,
    tensor_bindings,
)

logger = logging.getLogger(__name__)

_SRC_CODES = {"F32": native.SRC_F32, "F16": native.SRC_F16, "BF16": native.SRC_BF16}

MAX_SEQS_PER_CALL = 16

# The engine's thread pool runs one parallel region at a time, so every
# call that uses it is serialized across all shards in the process.
_ENGINE_LOCK = threading.Lock()


class ShardError(RuntimeError):
    """
    Raised when a shard cannot be built or a forward pass fails.
    """


@dataclass
class SamplingParams:
    """
    Token selection settings, applied by the shard that owns the head.

    Parameters
    ----------
    temperature : float
        Zero selects the most likely token.
    top_k : int
        Keep only the k most likely tokens. Zero disables.
    top_p : float
        Nucleus threshold. One disables.
    min_p : float
        Drop tokens below this fraction of the best probability.
    repetition_penalty : float
        Values above one discourage tokens already in the history.
    seed : int
        Generator seed. Zero selects a fixed default.
    """

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    seed: int = 0

    def validate(self) -> None:
        """
        Check that every value is in range.

        Raises
        ------
        ValueError
            If a value is out of range.
        """
        if not 0.0 <= self.temperature <= 10.0:
            raise ValueError("temperature must be between 0 and 10")
        if not 0 <= self.top_k <= 100000:
            raise ValueError("top_k must be between 0 and 100000")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if not 0.0 <= self.min_p < 1.0:
            raise ValueError("min_p must be in [0, 1)")
        if not 0.0 < self.repetition_penalty <= 10.0:
            raise ValueError("repetition_penalty must be in (0, 10]")
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a non-negative 63-bit integer")


@dataclass
class ForwardResult:
    """
    Output of one forward call.

    Parameters
    ----------
    hidden : list[numpy.ndarray]
        Per-sequence float32 hidden states, shape (n_tokens, d_model),
        for shards that are not last. Empty for the last shard.
    tokens : numpy.ndarray or None
        One sampled token id per sequence for the last shard.
    logits : numpy.ndarray or None
        Final logits per sequence, shape (n_seqs, vocab), when requested.
    sampled : list[numpy.ndarray]
        On the last shard, the tokens sampled for each sequence's trailing
        positions, one array per sequence. tokens holds the last of each.
    """

    hidden: list = field(default_factory=list)
    tokens: np.ndarray | None = None
    logits: np.ndarray | None = None
    sampled: list = field(default_factory=list)


class Session:
    """
    Per-request state on one shard.

    Parameters
    ----------
    shard : Shard
        The owning shard.
    max_ctx : int
        Context bound, in tokens.

    Raises
    ------
    ShardError
        If the state cannot be allocated.
    """

    def __init__(self, shard: "Shard", max_ctx: int) -> None:
        self._shard = shard
        self.max_ctx = max_ctx
        status = ctypes.c_int()
        self._ptr = shard._lib.pissm_session_new(
            shard._model, max_ctx, ctypes.byref(status)
        )
        if not self._ptr:
            raise ShardError(f"session allocation failed ({status.value})")
        self.history: list = []
        self._history_mark = 0

    def extend_history(self, tokens, capture: bool = False) -> None:
        """
        Record tokens the repetition penalty should see.

        Parameters
        ----------
        tokens : iterable[int]
            Token ids about to be consumed.
        capture : bool
            True if they are consumed by a call that keeps per-token state, so
            commit() can drop the ones it rolls back.
        """
        if capture:
            self._history_mark = len(self.history)
        self.history.extend(int(t) for t in tokens)

    def copy_from(self, other: "Session", tokens: int = 0) -> None:
        """
        Replace this session's state with a copy of another session's.

        Parameters
        ----------
        other : Session
            A session of the same shard. Its sampler state is not copied.
        tokens : int
            Tokens of the other session to copy, zero for all of them. Only a
            transformer can copy fewer than the other session has consumed.

        Raises
        ------
        ShardError
            If this session's context bound cannot hold the other's tokens.
        """
        status = self._shard._lib.pissm_session_copy(self._ptr, other._ptr, tokens)
        if status != 0:
            raise ShardError(f"session copy failed: {self._shard._error(status)}")
        self.history = list(other.history[: tokens or len(other.history)])

    @property
    def pos(self) -> int:
        """
        Number of tokens this session has consumed.

        Returns
        -------
        int
            Current position.
        """
        return self._shard._lib.pissm_session_pos(self._ptr)

    @property
    def nbytes(self) -> int:
        """
        Bytes of state reserved for the session.

        Returns
        -------
        int
            State size in bytes.
        """
        return self._shard.session_bytes(self.max_ctx)

    def commit(self, keep_tokens: int) -> None:
        """
        Roll back to the first tokens of the latest call made with capture.

        Parameters
        ----------
        keep_tokens : int
            Tokens of that call to keep, from 1 to its length.

        Raises
        ------
        ShardError
            If no captured call exists or keep_tokens is out of range.
        """
        status = self._shard._lib.pissm_session_commit(self._ptr, keep_tokens)
        if status != 0:
            raise ShardError(f"commit failed: {self._shard._error(status)}")
        del self.history[self._history_mark + keep_tokens :]

    def reset(self) -> None:
        """
        Return the session to its initial state.
        """
        self._shard._lib.pissm_session_reset(self._ptr)
        self.history.clear()

    def close(self) -> None:
        """
        Free the session's state. Safe to call more than once.
        """
        if self._ptr:
            self._shard._lib.pissm_session_free(self._ptr)
            self._ptr = None


class Shard:
    """
    A loaded slice of a model.

    Parameters
    ----------
    spec : ModelSpec
        The model specification.
    layer_start : int
        First layer (inclusive).
    layer_end : int
        Last layer (exclusive).
    quant : str
        Weight storage: "f32", "f16", "q8" or "q4".
    max_chunk : int
        Prefill chunk size in tokens, which bounds scratch memory.

    Raises
    ------
    ShardError
        If the engine rejects the configuration.
    """

    def __init__(
        self,
        spec: ModelSpec,
        layer_start: int,
        layer_end: int,
        quant: str = "q8",
        max_chunk: int = 64,
    ) -> None:
        if quant not in native.QUANT_NAMES:
            raise ShardError(f"unknown quantization '{quant}'")
        self.spec = spec
        self.layer_start = layer_start
        self.layer_end = layer_end
        self.is_first = layer_start == 0
        self.is_last = layer_end == spec.n_layers
        self.quant = quant
        self._lib = native.get_lib()
        self._model = None
        self._cache_groups: list = []
        self.cache_hits = 0
        self.cache_misses = 0

        cfg = native.Config()
        cfg.arch = native.ARCH_MAMBA if spec.arch == "mamba" else native.ARCH_LLAMA
        cfg.layer_start = layer_start
        cfg.layer_end = layer_end
        cfg.is_first = int(self.is_first)
        cfg.is_last = int(self.is_last)
        cfg.n_layers_total = spec.n_layers
        cfg.d_model = spec.d_model
        cfg.vocab = spec.vocab_size
        cfg.quant = native.QUANT_NAMES[quant]
        cfg.max_chunk = max_chunk
        cfg.norm_eps = spec.norm_eps
        cfg.tie_lm_head = int(spec.tie_embeddings)
        if spec.arch == "mamba":
            cfg.d_inner = spec.d_inner
            cfg.d_state = spec.d_state
            cfg.d_conv = spec.d_conv
            cfg.dt_rank = spec.dt_rank
            cfg.bcdt_norm = int(spec.bcdt_norm)
            cfg.mixer_eps = spec.mixer_eps
        else:
            cfg.n_heads = spec.n_heads
            cfg.n_kv_heads = spec.n_kv_heads
            cfg.head_dim = spec.head_dim
            cfg.ffn_dim = spec.ffn_dim
            cfg.qkv_bias = int(spec.qkv_bias)
            cfg.o_bias = int(spec.o_bias)
        status = ctypes.c_int()
        self._model = self._lib.pissm_model_new(ctypes.byref(cfg), ctypes.byref(status))
        if not self._model:
            raise ShardError(
                f"engine rejected the shard configuration: {self._error(status.value)}"
            )

    # --- helpers -------------------------------------------------------

    def _error(self, status: int) -> str:
        """
        Text of an engine status code.

        Parameters
        ----------
        status : int
            Engine status code.

        Returns
        -------
        str
            Human-readable description.
        """
        return f"{self._lib.pissm_strerror(status).decode()} ({status})"

    def _set(self, binding, array: np.ndarray, dtype_code: str) -> None:
        """
        Hand one tensor to the engine.

        Parameters
        ----------
        binding : TensorBinding
            The slot being filled.
        array : numpy.ndarray
            The tensor data.
        dtype_code : str
            Safetensors dtype of the array.
        """
        arr = np.ascontiguousarray(array)
        shape = arr.shape
        if binding.slot == "conv_w":
            rows, cols = shape[0], int(np.prod(shape[1:]))
        elif len(shape) == 1:
            rows, cols = 1, shape[0]
        else:
            rows, cols = shape
        with _ENGINE_LOCK:
            status = self._lib.pissm_set_tensor(
                self._model,
                slot_id(binding.slot),
                binding.layer,
                _SRC_CODES[dtype_code],
                native.ptr(arr),
                rows,
                cols,
            )
        if status != 0:
            raise ShardError(
                f"loading {binding.slot} layer {binding.layer}: {self._error(status)}"
            )

    # --- loading -------------------------------------------------------

    def load(self, source: CheckpointSource) -> None:
        """
        Load and quantize this shard's tensors from a checkpoint.

        Tensors are read through memory maps one at a time, so peak
        memory is the quantized shard plus reclaimable page cache.

        Parameters
        ----------
        source : CheckpointSource
            The resolved checkpoint.

        Raises
        ------
        ShardError
            If a tensor is missing, has the wrong shape, or the engine
            rejects it.
        """
        spec = self.spec
        bindings = tensor_bindings(
            spec, self.layer_start, self.layer_end, self.is_first, self.is_last
        )

        resolved = []
        for b in bindings:
            if b.slot == "rope_freq":
                resolved.append((b, None))
                continue
            name = next((n for n in b.names if n in source.weight_map), None)
            if name is None:
                if b.optional_zero:
                    resolved.append((b, None))
                    continue
                raise ShardError(
                    f"tensor for {b.slot} layer {b.layer} not found (tried {b.names})"
                )
            resolved.append((b, name))

        cache = WeightCache.from_environment(native.cache_dir() / "weights")
        cache_key = None
        served: set = set()
        matrix_items = [
            (b, n) for b, n in resolved if n is not None and b.slot in MATRIX_SLOTS
        ]
        if cache is not None and matrix_items:
            cache_key = self._cache_key(cache, source, matrix_items)
            if cache_key is not None:
                served = self._attach_cached(cache, cache_key, matrix_items)

        by_file: dict = {}
        for b, name in resolved:
            if name is not None and (b.slot, b.layer) not in served:
                by_file.setdefault(source.weight_map[name], []).append((b, name))

        try:
            for filename in sorted(by_file):
                path = source.path_for(filename)
                with SafetensorsFile(path) as sf:
                    for b, name in by_file[filename]:
                        if name not in sf.tensors:
                            raise ShardError(
                                f"{name} listed in the index but absent from {filename}"
                            )
                        arr, code = sf.tensor(name)
                        if tuple(arr.shape) != tuple(b.shape):
                            raise ShardError(
                                f"{name} has shape {tuple(arr.shape)}, expected {tuple(b.shape)}"
                            )
                        self._set(b, arr, code)
                        del arr
        except (CheckpointError, SafetensorsError) as err:
            raise ShardError(str(err)) from err

        if cache is not None and cache_key is not None:
            self._store_cached(cache, cache_key, matrix_items, served)

        for b, name in resolved:
            if b.slot == "rope_freq":
                self._set(b, spec.rope_array(), "F32")
            elif name is None:
                self._set(b, np.zeros(b.shape, dtype=np.float32), "F32")

        if self.is_first and self.is_last and spec.tie_embeddings:
            status = self._lib.pissm_tie_lm_head(self._model)
            if status != 0:
                raise ShardError(f"tying the head failed: {self._error(status)}")

        msg = ctypes.create_string_buffer(256)
        status = self._lib.pissm_model_check(self._model, msg, 256)
        if status != 0:
            raise ShardError(f"shard incomplete: {msg.value.decode()}")

    # --- weight cache --------------------------------------------------

    def _cache_ident(self, binding) -> tuple:
        """
        Cache file name and entry name for a matrix binding.

        A language model head tied to the embedding is stored as the
        embedding, so the first and last shards share one file.

        Parameters
        ----------
        binding : TensorBinding
            A matrix binding.

        Returns
        -------
        tuple[str, str]
            The group (file) name and the entry's slot name.
        """
        if binding.slot == "lm_head" and self.spec.tie_embeddings:
            return "embed", "embed"
        if binding.slot in ("embed", "lm_head"):
            return binding.slot, binding.slot
        return f"layer-{binding.layer:04d}", binding.slot

    def _cache_key(
        self, cache: WeightCache, source: CheckpointSource, items: list
    ) -> str | None:
        """
        Cache key for this checkpoint, or None if the files are not all local.

        Parameters
        ----------
        cache : WeightCache
            The cache.
        source : CheckpointSource
            The checkpoint.
        items : list[tuple]
            Matrix bindings with their checkpoint tensor names.

        Returns
        -------
        str or None
            The key.
        """
        files = {source.weight_map[name] for _, name in items}
        signatures = {f: source.signature(f) for f in files}
        if any(sig is None for sig in signatures.values()):
            return None
        return cache.key(source.config, self.quant, native.engine_id(), signatures)

    def _attach_cached(self, cache: WeightCache, key: str, items: list) -> set:
        """
        Attach every matrix group whose cache file is present and intact.

        Parameters
        ----------
        cache : WeightCache
            The cache.
        key : str
            Cache key.
        items : list[tuple]
            Matrix bindings with their checkpoint tensor names.

        Returns
        -------
        set[tuple]
            (slot, layer) pairs now served from the cache.
        """
        groups: dict = {}
        for b, _ in items:
            groups.setdefault(self._cache_ident(b)[0], []).append(b)
        served: set = set()
        for group, bindings in groups.items():
            opened = cache.open(key, group)
            if opened is None:
                self.cache_misses += 1
                continue
            entries = [
                opened.entries.get((self._cache_ident(b)[1], b.layer)) for b in bindings
            ]
            intact = all(
                e is not None
                and (e.rows, e.cols) == (b.shape[0], b.shape[1])
                and opened.verify(e)
                for b, e in zip(bindings, entries)
            )
            if not intact:
                self.cache_misses += 1
                opened.close()
                continue
            attached = True
            with _ENGINE_LOCK:
                for b, e in zip(bindings, entries):
                    status = self._lib.pissm_set_matrix_external(
                        self._model,
                        slot_id(b.slot),
                        b.layer,
                        e.fmt,
                        e.rows,
                        e.cols,
                        ctypes.c_void_p(opened.address(e)),
                        e.nbytes,
                    )
                    if status != 0:
                        attached = False
                        break
            if attached:
                self.cache_hits += 1
                self._cache_groups.append(opened)
                served.update((b.slot, b.layer) for b in bindings)
            else:
                self.cache_misses += 1
                opened.close()
        return served

    def _store_cached(
        self, cache: WeightCache, key: str, items: list, served: set
    ) -> None:
        """
        Write the matrix groups that were quantized from the checkpoint.

        Parameters
        ----------
        cache : WeightCache
            The cache.
        key : str
            Cache key.
        items : list[tuple]
            Matrix bindings with their checkpoint tensor names.
        served : set[tuple]
            (slot, layer) pairs that came from the cache and need no write.
        """
        groups: dict = {}
        for b, _ in items:
            if (b.slot, b.layer) not in served:
                groups.setdefault(self._cache_ident(b)[0], []).append(b)
        for group, bindings in groups.items():
            matrices = []
            for b in bindings:
                fmt = ctypes.c_int()
                rows = ctypes.c_int64()
                cols = ctypes.c_int64()
                ptr = ctypes.c_void_p()
                nbytes = ctypes.c_int64()
                status = self._lib.pissm_get_matrix(
                    self._model,
                    slot_id(b.slot),
                    b.layer,
                    ctypes.byref(fmt),
                    ctypes.byref(rows),
                    ctypes.byref(cols),
                    ctypes.byref(ptr),
                    ctypes.byref(nbytes),
                )
                if status != 0:
                    matrices = []
                    break
                data = memoryview(
                    (ctypes.c_char * nbytes.value).from_address(ptr.value)
                )
                matrices.append(
                    (b.slot, b.layer, fmt.value, rows.value, cols.value, data)
                )
            if matrices:
                cache.write(key, group, matrices)

    @property
    def external_bytes(self) -> int:
        """
        Bytes of weights held in file-backed cache mappings.

        Returns
        -------
        int
            Size of weights attached from the cache.
        """
        return int(self._lib.pissm_model_external_bytes(self._model))

    # --- accounting ----------------------------------------------------

    @property
    def weight_bytes(self) -> int:
        """
        Bytes held by the shard's weights.

        Returns
        -------
        int
            Resident weight size.
        """
        return int(self._lib.pissm_model_weight_bytes(self._model))

    def session_bytes(self, max_ctx: int) -> int:
        """
        Bytes one session of the given context bound reserves.

        Parameters
        ----------
        max_ctx : int
            Context bound in tokens.

        Returns
        -------
        int
            Session state size.
        """
        return int(self._lib.pissm_session_bytes(self._model, max_ctx))

    def estimate(self, max_context: int, max_sessions: int = 1) -> dict:
        """
        Estimated memory for this shard's configuration.

        Parameters
        ----------
        max_context : int
            Per-session context bound.
        max_sessions : int
            Concurrent sessions to provision.

        Returns
        -------
        dict
            Byte counts as returned by estimate_shard_bytes.
        """
        return estimate_shard_bytes(
            self.spec,
            self.quant,
            self.layer_start,
            self.layer_end,
            self.is_first,
            self.is_last,
            max_context,
            max_sessions=max_sessions,
        )

    # --- execution -----------------------------------------------------

    def new_session(self, max_ctx: int) -> Session:
        """
        Allocate a session.

        Parameters
        ----------
        max_ctx : int
            Context bound in tokens.

        Returns
        -------
        Session
            A fresh session.
        """
        return Session(self, max_ctx)

    def forward(
        self,
        items: list,
        sampling: list | None = None,
        want_logits: bool = False,
        n_sample: list | None = None,
        capture: bool = False,
    ) -> ForwardResult:
        """
        Run sequences through the shard.

        Parameters
        ----------
        items : list[tuple[Session, numpy.ndarray]]
            One entry per sequence. The array is int32 token ids of
            shape (n,) on the first shard, float32 hidden states of
            shape (n, d_model) otherwise.
        sampling : list[SamplingParams] or None
            Per-sequence sampling for the last shard. None is greedy.
        want_logits : bool
            Also return the final logits (last shard only).
        n_sample : list[int] or None
            Per-sequence number of trailing positions to sample on the last
            shard. None samples one position per sequence and a negative value
            samples none, which skips the language model head.
        capture : bool or list[bool]
            Keep per-token state so Session.commit() can roll back to any
            prefix of this call, for every sequence or per sequence. At most
            8 tokens per sequence.

        Returns
        -------
        ForwardResult
            Hidden states, or sampled tokens on the last shard.

        Raises
        ------
        ShardError
            If inputs are malformed or the engine reports an error. A
            session that raised during the pass should be discarded.
        """
        n = len(items)
        if not 1 <= n <= MAX_SEQS_PER_CALL:
            raise ShardError(f"between 1 and {MAX_SEQS_PER_CALL} sequences per call")
        d = self.spec.d_model
        lens = []
        parts = []
        for _, arr in items:
            if self.is_first:
                a = np.ascontiguousarray(arr, dtype=np.int32).reshape(-1)
            else:
                a = np.ascontiguousarray(arr, dtype=np.float32)
                if a.ndim != 2 or a.shape[1] != d:
                    raise ShardError(
                        f"hidden input must have shape (n, {d}), got {a.shape}"
                    )
            if a.shape[0] < 1:
                raise ShardError("empty input")
            lens.append(a.shape[0])
            parts.append(a)
        flat = parts[0] if n == 1 else np.concatenate(parts, axis=0)
        total = sum(lens)

        if self.is_last and self.is_first:
            # The penalty sees every token before the one being sampled. A
            # last shard that is not first gets them from the worker.
            for i, (sess, arr) in enumerate(items):
                sess.extend_history(
                    np.asarray(arr).reshape(-1),
                    capture[i] if isinstance(capture, list) else capture,
                )

        seqs = (native.Seq * n)()
        keep = []
        for i, (sess, _) in enumerate(items):
            seqs[i].session = sess._ptr
            seqs[i].n_tokens = lens[i]
            seqs[i].want_logits_copy = int(want_logits)
            seqs[i].n_sample = n_sample[i] if n_sample else 0
            seqs[i].capture = int(capture[i] if isinstance(capture, list) else capture)
            if self.is_last and sampling is not None and sampling[i] is not None:
                sp = sampling[i]
                hist = np.asarray(sess.history[-256:], dtype=np.int32)
                keep.append(hist)
                s = native.Sampling()
                s.temperature = sp.temperature
                s.top_p = sp.top_p
                s.repetition_penalty = sp.repetition_penalty
                s.min_p = sp.min_p
                s.top_k = sp.top_k
                s.n_history = len(hist)
                s.history = (
                    hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    if len(hist)
                    else None
                )
                s.seed = sp.seed
                keep.append(s)
                seqs[i].sampling = ctypes.cast(ctypes.byref(s), ctypes.c_void_p)

        hidden = None
        tokens = None
        logits = None
        if self.is_last:
            counts = [(max(0, n_sample[i]) if n_sample else 1) for i in range(n)]
            tokens = np.zeros(max(1, sum(counts)), dtype=np.int32)
            if want_logits:
                logits = np.zeros((n, self.spec.vocab_size), dtype=np.float32)
        else:
            hidden = np.empty((total, d), dtype=np.float32)

        with _ENGINE_LOCK:
            status = self._lib.pissm_forward(
                self._model,
                seqs,
                n,
                native.ptr(flat),
                native.ptr(hidden) if hidden is not None else None,
                native.ptr(tokens) if tokens is not None else None,
                native.ptr(logits) if logits is not None else None,
            )
        if status != 0:
            raise ShardError(f"forward failed: {self._error(status)}")

        if self.is_last:
            sampled, start = [], 0
            for count in counts:
                sampled.append(tokens[start : start + count].copy())
                start += count
            last = np.array([a[-1] if len(a) else 0 for a in sampled], dtype=np.int32)
            return ForwardResult(tokens=last, logits=logits, sampled=sampled)
        out = []
        offset = 0
        for length in lens:
            out.append(hidden[offset : offset + length])
            offset += length
        return ForwardResult(hidden=out)

    def close(self) -> None:
        """
        Free the shard's weights. Sessions must be closed first.
        """
        if self._model:
            self._lib.pissm_model_free(self._model)
            self._model = None
        for group in self._cache_groups:
            group.close()
        self._cache_groups = []

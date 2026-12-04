"""
ctypes binding for the PiSSM C inference engine.

The engine is compiled for the machine it runs on, so the shared library
is built on first use from the sources in engine/ and cached next to a
hash of those sources. PISSM_ENGINE_LIB overrides the location with a
prebuilt library.
"""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

ABI_VERSION = 10

ARCH_MAMBA = 1
ARCH_LLAMA = 2

SRC_F32 = 0
SRC_F16 = 1
SRC_BF16 = 2

Q_F32 = 0
Q_F16 = 1
Q_Q8 = 2
Q_Q4 = 3

QUANT_NAMES = {"f32": Q_F32, "f16": Q_F16, "q8": Q_Q8, "q4": Q_Q4}

SLOT = {
    "embed": 0,
    "norm_f": 1,
    "lm_head": 2,
    "rope_freq": 3,
    "norm": 10,
    "in_proj": 20,
    "conv_w": 21,
    "conv_b": 22,
    "x_proj": 23,
    "dt_w": 24,
    "dt_b": 25,
    "a_log": 26,
    "d": 27,
    "out_proj": 28,
    "wq": 40,
    "wk": 41,
    "wv": 42,
    "wo": 43,
    "bq": 44,
    "bk": 45,
    "bv": 46,
    "bo": 47,
    "ffn_norm": 48,
    "gate": 49,
    "up": 50,
    "down": 51,
}

_ENGINE_DIR = Path(__file__).resolve().parent.parent / "engine"

_lib = None
_lib_lock = threading.Lock()


class EngineError(RuntimeError):
    """
    Raised when the native engine reports an error or cannot be loaded.
    """


class Config(ctypes.Structure):
    """
    Mirror of pissm_config.
    """

    _fields_ = [
        ("arch", ctypes.c_int32),
        ("layer_start", ctypes.c_int32),
        ("layer_end", ctypes.c_int32),
        ("is_first", ctypes.c_int32),
        ("is_last", ctypes.c_int32),
        ("n_layers_total", ctypes.c_int32),
        ("d_model", ctypes.c_int32),
        ("vocab", ctypes.c_int32),
        ("quant", ctypes.c_int32),
        ("max_chunk", ctypes.c_int32),
        ("d_inner", ctypes.c_int32),
        ("d_state", ctypes.c_int32),
        ("d_conv", ctypes.c_int32),
        ("dt_rank", ctypes.c_int32),
        ("bcdt_norm", ctypes.c_int32),
        ("mixer_eps", ctypes.c_float),
        ("n_heads", ctypes.c_int32),
        ("n_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("ffn_dim", ctypes.c_int32),
        ("qkv_bias", ctypes.c_int32),
        ("o_bias", ctypes.c_int32),
        ("tie_lm_head", ctypes.c_int32),
        ("reserved0", ctypes.c_int32),
        ("norm_eps", ctypes.c_float),
        ("reserved1", ctypes.c_float),
    ]


class Sampling(ctypes.Structure):
    """
    Mirror of pissm_sampling.
    """

    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("n_history", ctypes.c_int32),
        ("history", ctypes.POINTER(ctypes.c_int32)),
        ("seed", ctypes.c_uint64),
    ]


class Seq(ctypes.Structure):
    """
    Mirror of pissm_seq.
    """

    _fields_ = [
        ("session", ctypes.c_void_p),
        ("n_tokens", ctypes.c_int32),
        ("want_logits_copy", ctypes.c_int32),
        ("sampling", ctypes.c_void_p),
        ("n_sample", ctypes.c_int32),
        ("capture", ctypes.c_int32),
    ]


def _sources_digest() -> str:
    """
    Hash the engine sources and the build host's CPU identity.

    Returns
    -------
    str
        Hex digest used to name the cached build.
    """
    h = hashlib.sha256()
    for path in sorted(_ENGINE_DIR.rglob("*")):
        if path.suffix in (".cpp", ".hpp", ".h") or path.name == "CMakeLists.txt":
            h.update(str(path.relative_to(_ENGINE_DIR)).encode())
            h.update(path.read_bytes())
    h.update(os.uname().machine.encode())
    try:
        with open("/proc/cpuinfo", "rb") as f:
            for line in f:
                if line.startswith((b"flags", b"Features", b"model name", b"CPU part")):
                    h.update(line)
                    break
    except OSError:
        pass
    return h.hexdigest()[:16]


def cache_dir() -> Path:
    """
    Directory that holds compiled engine libraries.

    Returns
    -------
    pathlib.Path
        PISSM_CACHE_DIR if set, otherwise ~/.cache/pissm.
    """
    base = os.environ.get("PISSM_CACHE_DIR")
    return Path(base) if base else Path.home() / ".cache" / "pissm"


def _prune_old_builds(current: Path, keep: int = 2) -> None:
    """
    Delete engine builds that are no longer current.

    Parameters
    ----------
    current : pathlib.Path
        The build just made, which is always kept.
    keep : int
        How many builds to keep in total, newest first.
    """
    builds = sorted(
        (p for p in current.parent.glob("engine-*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in builds[keep:]:
        if old != current:
            shutil.rmtree(old, ignore_errors=True)


@functools.cache
def engine_id() -> str:
    """
    Identify the engine's code, so data derived from it can be invalidated when it changes.

    Returns
    -------
    str
        The ABI version and a digest of the engine sources.
    """
    return f"{ABI_VERSION}-{_sources_digest()}"


def build_library() -> Path:
    """
    Compile the engine for this machine if no current build is cached.

    Returns
    -------
    pathlib.Path
        Path of the shared library.

    Raises
    ------
    EngineError
        If CMake or a C++ compiler is missing, or compilation fails.
    """
    out_dir = cache_dir() / f"engine-{_sources_digest()}"
    lib = out_dir / "libpissm.so"
    if lib.exists():
        return lib
    cxx = os.environ.get("CXX", "c++")
    if shutil.which("cmake") is None or shutil.which(cxx) is None:
        raise EngineError(
            "building the PiSSM engine needs CMake and a C++17 compiler "
            "(on Raspberry Pi OS: sudo apt install build-essential cmake)"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    build_dir = out_dir / "build"
    jobs = os.environ.get("PISSM_BUILD_JOBS", "2")
    configure = subprocess.run(
        [
            "cmake",
            "-S",
            str(_ENGINE_DIR),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DPISSM_BUILD_TESTS=OFF",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    result = configure
    if configure.returncode == 0:
        result = subprocess.run(
            ["cmake", "--build", str(build_dir), "--parallel", jobs],
            capture_output=True,
            text=True,
            check=False,
        )
    built = build_dir / "libpissm.so"
    if result.returncode == 0 and built.exists():
        shutil.copy2(built, lib)
        shutil.rmtree(build_dir, ignore_errors=True)
    if result.returncode != 0 or not lib.exists():
        raise EngineError(
            f"engine build failed:\n{(result.stderr or result.stdout)[-2000:]}"
        )
    _prune_old_builds(out_dir)
    return lib


def _declare(lib: ctypes.CDLL) -> None:
    """
    Attach argument and return types to every exported function.

    Parameters
    ----------
    lib : ctypes.CDLL
        The loaded engine library.
    """
    c = ctypes
    vp = c.c_void_p
    lib.pissm_abi_version.restype = c.c_int
    lib.pissm_simd_name.restype = c.c_char_p
    lib.pissm_strerror.restype = c.c_char_p
    lib.pissm_strerror.argtypes = [c.c_int]
    lib.pissm_selftest.argtypes = [c.c_char_p, c.c_size_t]
    lib.pissm_selftest.restype = c.c_int
    lib.pissm_init.argtypes = [c.c_int]
    lib.pissm_init.restype = c.c_int
    lib.pissm_threads.restype = c.c_int
    lib.pissm_model_new.argtypes = [c.POINTER(Config), c.POINTER(c.c_int)]
    lib.pissm_model_new.restype = vp
    lib.pissm_model_free.argtypes = [vp]
    lib.pissm_set_tensor.argtypes = [
        vp,
        c.c_int,
        c.c_int,
        c.c_int,
        vp,
        c.c_int64,
        c.c_int64,
    ]
    lib.pissm_set_tensor.restype = c.c_int
    lib.pissm_get_matrix.argtypes = [
        vp,
        c.c_int,
        c.c_int,
        c.POINTER(c.c_int),
        c.POINTER(c.c_int64),
        c.POINTER(c.c_int64),
        c.POINTER(vp),
        c.POINTER(c.c_int64),
    ]
    lib.pissm_get_matrix.restype = c.c_int
    lib.pissm_set_matrix_external.argtypes = [
        vp,
        c.c_int,
        c.c_int,
        c.c_int,
        c.c_int64,
        c.c_int64,
        vp,
        c.c_int64,
    ]
    lib.pissm_set_matrix_external.restype = c.c_int
    lib.pissm_model_external_bytes.argtypes = [vp]
    lib.pissm_model_external_bytes.restype = c.c_int64
    lib.pissm_tie_lm_head.argtypes = [vp]
    lib.pissm_tie_lm_head.restype = c.c_int
    lib.pissm_model_check.argtypes = [vp, c.c_char_p, c.c_size_t]
    lib.pissm_model_check.restype = c.c_int
    lib.pissm_model_weight_bytes.argtypes = [vp]
    lib.pissm_model_weight_bytes.restype = c.c_int64
    lib.pissm_session_bytes.argtypes = [vp, c.c_int32]
    lib.pissm_session_bytes.restype = c.c_int64
    lib.pissm_session_new.argtypes = [vp, c.c_int32, c.POINTER(c.c_int)]
    lib.pissm_session_new.restype = vp
    lib.pissm_session_free.argtypes = [vp]
    lib.pissm_session_reset.argtypes = [vp]
    lib.pissm_session_pos.argtypes = [vp]
    lib.pissm_session_pos.restype = c.c_int32
    lib.pissm_session_commit.argtypes = [vp, c.c_int32]
    lib.pissm_session_commit.restype = c.c_int
    lib.pissm_session_copy.argtypes = [vp, vp, c.c_int32]
    lib.pissm_session_copy.restype = c.c_int
    lib.pissm_forward.argtypes = [
        vp,
        c.POINTER(Seq),
        c.c_int,
        vp,
        vp,
        vp,
        vp,
    ]
    lib.pissm_forward.restype = c.c_int
    lib.pissm_quantize_q8.argtypes = [vp, c.c_int64, vp]
    lib.pissm_dequantize_q8.argtypes = [vp, c.c_int64, vp]
    lib.pissm_quantize_q4.argtypes = [vp, c.c_int64, vp]
    lib.pissm_dequantize_q4.argtypes = [vp, c.c_int64, vp]
    lib.pissm_matvec_bench.argtypes = [
        c.c_int,
        c.c_int64,
        c.c_int64,
        c.c_int,
        c.POINTER(c.c_double),
        c.POINTER(c.c_double),
    ]


def get_lib() -> ctypes.CDLL:
    """
    Load the engine library, building it first when needed.

    Returns
    -------
    ctypes.CDLL
        The loaded library with every function declared.

    Raises
    ------
    EngineError
        If the library cannot be built or its ABI version is wrong.
    """
    global _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        override = os.environ.get("PISSM_ENGINE_LIB")
        path = Path(override) if override else build_library()
        lib = ctypes.CDLL(str(path))
        _declare(lib)
        if lib.pissm_abi_version() != ABI_VERSION:
            raise EngineError(
                f"engine ABI {lib.pissm_abi_version()} does not match expected {ABI_VERSION}"
            )
        _lib = lib
        return lib


def init_threads(n_threads: int = 0) -> int:
    """
    Start the engine's thread pool.

    Parameters
    ----------
    n_threads : int
        Worker thread count including the caller. Zero selects the
        number of online CPUs, or PISSM_THREADS when set.

    Returns
    -------
    int
        The thread count in effect.
    """
    lib = get_lib()
    if n_threads <= 0:
        n_threads = int(os.environ.get("PISSM_THREADS", "0"))
    lib.pissm_init(n_threads)
    selftest()
    return lib.pissm_threads()


def selftest() -> None:
    """
    Run the engine's start-up checks.

    Compares the compiled kernels and the thread pool with portable
    reference code, so a build that is wrong for this CPU is caught before
    any request is served.

    Raises
    ------
    EngineError
        If a check fails.
    """
    message = ctypes.create_string_buffer(256)
    failures = get_lib().pissm_selftest(message, len(message))
    if failures:
        raise EngineError(f"engine self-test failed: {message.value.decode()}")


def simd_name() -> str:
    """
    Name of the SIMD kernel set the engine was compiled with.

    Returns
    -------
    str
        For example "avx2+fma" or "neon+dotprod".
    """
    return get_lib().pissm_simd_name().decode()


def check(status: int, what: str) -> None:
    """
    Raise EngineError for a non-zero engine status.

    Parameters
    ----------
    status : int
        Return value of an engine call.
    what : str
        Short description of the failed operation.

    Raises
    ------
    EngineError
        If status is not zero.
    """
    if status != 0:
        message = get_lib().pissm_strerror(status).decode()
        raise EngineError(f"{what}: {message} ({status})")


def ptr(array: np.ndarray) -> ctypes.c_void_p:
    """
    Address of a contiguous numpy array.

    Parameters
    ----------
    array : numpy.ndarray
        The array to expose.

    Returns
    -------
    ctypes.c_void_p
        Pointer to the array's first element.
    """
    return ctypes.c_void_p(array.ctypes.data)

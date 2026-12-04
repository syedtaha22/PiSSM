"""
Shared state of a worker: limits, per-model bookkeeping and constants.
"""

import collections
import logging
import queue
import threading
from dataclasses import dataclass, field

import grpc
import numpy as np
import psutil

from cluster import tensors
from inference.runtime import (
    SamplingParams,
    Session,
    Shard,
)

logger = logging.getLogger(__name__)

MAX_CONFIG_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_CONTEXT = 4096
HARD_MAX_CONTEXT = 1 << 20
HARD_MAX_SESSIONS = 256
CALLBACK_RETRIES = 3
RECENT_ACTIVITY_S = 0.05
MAX_SNAPSHOTS = 8
MIN_REUSE_TOKENS = 8
SNAPSHOT_MISS = "snapshot-miss"
MAX_DECODE_TOKENS = 9
MAX_BATCH_SAMPLES = 32
MB = 1024 * 1024


@dataclass
class WorkerLimits:
    """
    Resource limits enforced by a worker.

    Parameters
    ----------
    memory_budget_mb : int
        Most memory shards and sessions may reserve. Zero selects 80
        percent of physical RAM.
    session_ttl_s : float
        Idle time after which a session is reclaimed.
    max_context : int
        Largest context a session may request.
    max_sessions : int
        Largest session count a shard may be given.
    snapshot_mb : int
        Memory for saved session states that later generations with the same prompt prefix
        start from, per worker. Zero disables saving.
    max_generations : int
        Most Generate streams served at once. Each holds an RPC thread, so the
        server needs more threads than this to keep serving the rest.
    allow_download : bool
        Permit repo-id checkpoints to be fetched from the network.
    batch_window_ms : float
        How long the scheduler waits for further decode steps when other
        sessions are likely to submit one, so that their steps share one
        pass over the weights. Zero disables waiting.
    """

    memory_budget_mb: int = 0
    session_ttl_s: float = 300.0
    max_context: int = DEFAULT_MAX_CONTEXT
    max_sessions: int = 32
    max_generations: int = 32
    snapshot_mb: int = 64
    allow_download: bool = True
    batch_window_ms: float = 4.0


@dataclass
class Entry:
    """
    A session and its bookkeeping.
    """

    session: Session
    last_used: float
    queued: int = 0
    end_requested: bool = False

    @property
    def in_flight(self) -> bool:
        """
        Whether any step of this session is queued or running.
        """
        return self.queued > 0


@dataclass
class Snapshot:
    """
    A saved session state that a later generation can start from.
    """

    session: Session
    n_tokens: int
    nbytes: int
    tokens: np.ndarray | None = None


@dataclass
class Step:
    """
    One queued pipeline step.
    """

    request: object
    entry: Entry
    array: np.ndarray
    sampling: SamplingParams
    enqueued: float
    inline: threading.Event | None = None
    inline_result: object = None


@dataclass
class Model:
    """
    State of one loaded (or loading) model on this worker.
    """

    name: str
    request: object
    state: str = "loading"
    error: str = ""
    shard: Shard | None = None
    max_context: int = DEFAULT_MAX_CONTEXT
    max_sessions: int = 1
    wire_dtype: int = tensors.WIRE_F32
    reserved: int = 0
    sessions: dict = field(default_factory=dict)
    pending: queue.Queue = field(default_factory=queue.Queue)
    held: list = field(default_factory=list)
    snapshots: collections.OrderedDict = field(default_factory=collections.OrderedDict)
    thread: threading.Thread | None = None
    stopping: bool = False
    steps: int = 0
    tokens: int = 0
    lock: threading.RLock = field(default_factory=threading.RLock)


def rss_mb() -> int:
    """
    Resident memory of this process.

    Returns
    -------
    int
        Megabytes.
    """
    return int(psutil.Process().memory_info().rss // MB)


def format_error(err: Exception) -> str:
    """
    One-line description of an exception.

    Parameters
    ----------
    err : Exception
        The exception.

    Returns
    -------
    str
        A single-line message.
    """
    if isinstance(err, grpc.RpcError) and hasattr(err, "code"):
        return f"{err.code().name}: {err.details()}"
    return " ".join(str(err).split()) or type(err).__name__

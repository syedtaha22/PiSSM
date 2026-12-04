"""
Pipeline execution from the orchestrator's side.

PipelineRunner loads a dispatch plan onto its workers and drives
generation: the prompt goes to the first worker, each following token is
one small step, and the last worker's sampled token comes back through
PipelineCallbackService (or inline for a one-worker plan). Several
generations may run at once, each as its own session. A failure on any
hop, or a worker that stops heartbeating, aborts the generation at once
and frees its state on every node.
"""

import logging
import secrets
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import grpc

from cluster import tensors
from cluster.channels import ChannelPool
from cluster.results import LIVENESS_POLL_S, ResultStore
from inference.runtime import SamplingParams
from orchestrator.dispatch import DispatchPlan
from orchestrator.node_registry import NodeRegistry
from proto.generated import inference_pb2 as pb
from proto.generated import inference_pb2_grpc

logger = logging.getLogger(__name__)

DEFAULT_STEP_TIMEOUT_S = 60.0
DEFAULT_LOAD_TIMEOUT_S = 900.0
# A board that is reading and writing a large shard can stall long enough to miss
# heartbeats, so a loading worker is only given up after being silent for this long.
LOAD_STALL_GRACE_S = 120.0


class PipelineError(Exception):
    """
    Raised when a pipeline step or load fails.
    """


@dataclass
class ShardReadyResult:
    """
    A worker's report of how its shard load ended.

    Parameters
    ----------
    node_id : str
        The reporting worker.
    success : bool
        True if the shard loaded.
    error_message : str
        Failure description, empty on success.
    memory_used_mb : int
        Weight memory held by the shard.
    layers_loaded : int
        Number of layers loaded.
    """

    node_id: str
    success: bool
    error_message: str = ""
    memory_used_mb: int = 0
    layers_loaded: int = 0


@dataclass
class GenerationParams:
    """
    Settings for one generation.

    Parameters
    ----------
    max_new_tokens : int
        Most tokens to generate.
    sampling : SamplingParams
        Token selection settings.
    stop_token_ids : tuple[int, ...]
        Token ids that end generation. The stop token is not yielded.
    timeout_s : float
        Overall time budget for the whole generation.
    speculate_k : int
        Most tokens to draft ahead per step, zero to disable.
    prefix_cache : bool
        Start from the saved state of an earlier generation that shares a prefix with the
        prompt, and save the state of this one. Chat conversations that resend their history
        then skip processing it again.
    """

    max_new_tokens: int = 64
    sampling: SamplingParams = field(default_factory=SamplingParams)
    stop_token_ids: tuple = ()
    timeout_s: float = 300.0
    speculate_k: int = 4
    prefix_cache: bool = True


@dataclass
class GenerationStep:
    """
    One generated token and its timing.

    Parameters
    ----------
    token_id : int
        The sampled token.
    step_ms : float
        Wall time of the step as seen by the orchestrator.
    node_latencies_ms : list[float]
        Compute time per pipeline stage.
    node_peak_memory_mb : list[int]
        Resident memory per stage.
    """

    token_id: int
    step_ms: float
    node_latencies_ms: list
    node_peak_memory_mb: list


class PipelineCallbackServicer(inference_pb2_grpc.PipelineCallbackServiceServicer):
    """
    Receives step results and load reports from workers.

    Parameters
    ----------
    result_store : ResultStore
        Store that waiting threads block on.
    """

    def __init__(self, result_store: ResultStore) -> None:
        self._store = result_store

    def DeliverResult(self, request, context):
        """
        Store the outcome of one pipeline step.

        Parameters
        ----------
        request : pissm.DeliverResultRequest
            The result.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.DeliverResultResponse
            acknowledged is False if nobody is waiting for the result.
        """
        found = self._store.deliver(request.request_id, request.result)
        if not found:
            logger.warning(
                "result for unknown or expired request %s", request.request_id
            )
        return pb.DeliverResultResponse(acknowledged=found)

    def ReportShardReady(self, request, context):
        """
        Store a worker's load outcome.

        Parameters
        ----------
        request : pissm.ShardReadyRequest
            The report.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.ShardReadyResponse
            acknowledged is False if no load is waiting for this worker.
        """
        result = ShardReadyResult(
            node_id=request.node_id,
            success=request.success,
            error_message=request.error_message,
            memory_used_mb=request.memory_used_mb,
            layers_loaded=request.layers_loaded,
        )
        key = shard_ready_key(request.model_name, request.node_id)
        return pb.ShardReadyResponse(acknowledged=self._store.deliver(key, result))


def shard_ready_key(model_name: str, node_id: str) -> str:
    """
    ResultStore key for a worker's load report.

    Parameters
    ----------
    model_name : str
        The model.
    node_id : str
        The worker.

    Returns
    -------
    str
        A key unique to this model and node.
    """
    return f"shard:{model_name}:{node_id}"


class PipelineRunner:
    """
    Loads a plan onto workers and runs generations across it.

    Parameters
    ----------
    plan : DispatchPlan
        The shard topology.
    config_json : bytes
        The model's config.json, sent to every worker.
    manifest : ModelManifest
        The model's manifest, for quantization, context and digests.
    callback_address : str
        Address of this orchestrator's PipelineCallbackService.
    result_store : ResultStore
        Store shared with the callback servicer.
    pool : ChannelPool
        Persistent channels to workers.
    registry : NodeRegistry or None
        Used to notice workers that stop heartbeating mid-generation.
    load_timeout_s : float
        Longest wait for all shards to load.
    max_sessions : int
        Sessions each worker is asked to provision.
    on_generation : callable or None
        Called with the number of drafted tokens, accepted tokens and prompt tokens served
        from a saved state when a generation finishes.
    """

    def __init__(
        self,
        plan: DispatchPlan,
        config_json: bytes,
        manifest,
        callback_address: str,
        result_store: ResultStore,
        pool: ChannelPool,
        registry: NodeRegistry | None = None,
        load_timeout_s: float = DEFAULT_LOAD_TIMEOUT_S,
        max_sessions: int = 4,
        on_generation=None,
    ) -> None:
        self._plan = plan
        self._config_json = config_json
        self._manifest = manifest
        self._callback_address = callback_address
        self._store = result_store
        self._pool = pool
        self._registry = registry
        self._load_timeout_s = load_timeout_s
        self._max_sessions = max_sessions
        self._wire = tensors.WIRE_DTYPE_NAMES[manifest.wire_dtype]
        self._inline = len(plan.assignments) == 1
        self._on_generation = on_generation
        self._stats_lock = threading.Lock()
        self.drafted = 0
        self.accepted = 0

    @property
    def plan(self) -> DispatchPlan:
        """
        The plan this runner executes.

        Returns
        -------
        DispatchPlan
            The shard topology.
        """
        return self._plan

    # --- loading -------------------------------------------------------

    def load(self) -> list:
        """
        Send LoadShard to every worker and wait until all report ready.

        Workers start loading as soon as they are dispatched, so a slow
        worker does not delay the others.

        Returns
        -------
        list[ShardReadyResult]
            One report per worker, in plan order.

        Raises
        ------
        PipelineError
            If a worker rejects the assignment or fails to load.
        TimeoutError
            If a worker does not report in time.
        """
        name = self._plan.model_name
        for a in self._plan.assignments:
            self._store.create_slot(shard_ready_key(name, a.node_id))
        try:
            for a in self._plan.assignments:
                request = pb.LoadShardRequest(
                    model_name=name,
                    checkpoint=self._plan.checkpoint,
                    config_json=self._config_json,
                    layer_start=a.layer_start,
                    layer_end=a.layer_end,
                    quant=self._plan.quant,
                    max_context=self._plan.max_context,
                    max_sessions=self._max_sessions,
                    next_worker_address=a.next_worker_address,
                    orchestrator_callback_address=self._callback_address,
                    wire_dtype=self._wire,
                    file_digests=[
                        pb.FileDigest(filename=f, sha256=h)
                        for f, h in sorted(self._manifest.sha256.items())
                    ],
                )
                try:
                    reply = self._pool.inference(a.address).LoadShard(
                        request, timeout=30, wait_for_ready=True
                    )
                except grpc.RpcError as err:
                    raise PipelineError(
                        f"worker {a.node_id} unreachable: {err.code().name}: {err.details()}"
                    ) from err
                if not reply.accepted:
                    raise PipelineError(
                        f"worker {a.node_id} rejected the shard: {reply.error_message}"
                    )

            results = []
            deadline = time.monotonic() + self._load_timeout_s
            for a in self._plan.assignments:
                result = self._store.wait(
                    shard_ready_key(name, a.node_id),
                    max(1.0, deadline - time.monotonic()),
                    poll=self._load_watch(a.node_id),
                )
                if not result.success:
                    raise PipelineError(
                        f"worker {a.node_id} failed to load its shard: {result.error_message}"
                    )
                results.append(result)
            return results
        except BaseException:
            for a in self._plan.assignments:
                self._store.discard(shard_ready_key(name, a.node_id))
            self.unload()
            raise

    def unload(self) -> None:
        """
        Release the model on every worker. Unreachable workers are skipped.
        """
        for a in self._plan.assignments:
            try:
                self._pool.inference(a.address).UnloadShard(
                    pb.UnloadShardRequest(model_name=self._plan.model_name), timeout=30
                )
            except grpc.RpcError as err:
                logger.warning(
                    "failed to unload '%s' on %s: %s: %s",
                    self._plan.model_name,
                    a.address,
                    err.code().name,
                    err.details(),
                )

    # --- generation ----------------------------------------------------

    def _check_alive(self, node_id: str) -> None:
        """
        Raise if the registry no longer lists a worker as available.

        Parameters
        ----------
        node_id : str
            The worker.

        Raises
        ------
        PipelineError
            If the worker is missing or unavailable.
        """
        if self._registry is None:
            return
        node = self._registry.get_node(node_id)
        if node is None or node.status == "unavailable":
            raise PipelineError(f"worker {node_id} stopped responding")

    def _load_watch(self, node_id: str):
        """
        Build the liveness check used while waiting for a worker to load its shard.

        Parameters
        ----------
        node_id : str
            The worker.

        Returns
        -------
        callable
            Raises PipelineError if the worker left the registry, or has been
            unavailable for longer than LOAD_STALL_GRACE_S without a break.
        """
        silent_since = None

        def check() -> None:
            nonlocal silent_since
            if self._registry is None:
                return
            node = self._registry.get_node(node_id)
            if node is not None and node.status != "unavailable":
                silent_since = None
                return
            if silent_since is None:
                silent_since = time.monotonic()
            if node is None or time.monotonic() - silent_since > LOAD_STALL_GRACE_S:
                raise PipelineError(f"worker {node_id} stopped responding")

        return check

    def _check_pipeline(self) -> None:
        """
        Raise if any worker in the plan is down.

        Raises
        ------
        PipelineError
            If a worker is missing or unavailable.
        """
        for a in self._plan.assignments:
            self._check_alive(a.node_id)

    def _end_session(self, session_id: str) -> None:
        """
        Free a session on every worker, concurrently and best-effort.

        Parameters
        ----------
        session_id : str
            The session to end.
        """
        request = pb.EndSessionRequest(
            model_name=self._plan.model_name, session_id=session_id
        )

        def end(a):
            try:
                self._pool.inference(a.address).EndSession(request, timeout=5)
            except grpc.RpcError as err:
                logger.debug("EndSession on %s failed: %s", a.address, err.code().name)

        assignments = self._plan.assignments
        if len(assignments) == 1:
            end(assignments[0])
            return
        with ThreadPoolExecutor(max_workers=len(assignments)) as ex:
            list(ex.map(end, assignments))

    def generate_stream(
        self, prompt_ids: list, params: GenerationParams
    ) -> Iterator[GenerationStep]:
        """
        Generate tokens one step at a time.

        The first step prefills the prompt, each later step decodes one
        token. The session is freed on every node when the generator
        finishes, is closed, or fails.

        Parameters
        ----------
        prompt_ids : list[int]
            Token ids of the prompt. Must not be empty.
        params : GenerationParams
            Generation settings.

        Yields
        ------
        GenerationStep
            One per generated token, excluding a stop token.

        Raises
        ------
        PipelineError
            If any worker fails or goes away, or rejects a step.
        TimeoutError
            If a step or the whole generation exceeds its time budget.
        """
        if not prompt_ids:
            raise PipelineError("prompt is empty")
        sampling = params.sampling
        if sampling.temperature > 0 and sampling.seed == 0:
            sampling = SamplingParams(
                **{**sampling.__dict__, "seed": secrets.randbits(62) | 1}
            )
        first = self._plan.assignments[0]
        stub = self._pool.inference(first.address)
        session_id = uuid.uuid4().hex
        request = pb.GenerateRequest(
            model_name=self._plan.model_name,
            session_id=session_id,
            prompt_ids=[int(t) for t in prompt_ids],
            sampling=pb.SamplingParams(
                temperature=sampling.temperature,
                top_k=sampling.top_k,
                top_p=sampling.top_p,
                min_p=sampling.min_p,
                repetition_penalty=sampling.repetition_penalty,
                seed=sampling.seed,
            ),
            max_new_tokens=params.max_new_tokens,
            stop_token_ids=list(params.stop_token_ids),
            deadline_unix_ms=int((time.time() + params.timeout_s) * 1000),
            max_context=self._plan.max_context,
            speculate_k=params.speculate_k,
            prefix_cache=params.prefix_cache,
            callback_address=first.address,
        )
        stream = stub.Generate(request, timeout=params.timeout_s)
        finished = threading.Event()
        failure: list = []

        def watch() -> None:
            while not finished.wait(LIVENESS_POLL_S):
                try:
                    self._check_pipeline()
                except PipelineError as err:
                    failure.append(err)
                    stream.cancel()
                    return

        watcher = threading.Thread(target=watch, name="pissm-watch", daemon=True)
        watcher.start()
        clean = False
        last = time.monotonic()
        try:
            for event in stream:
                now = time.monotonic()
                per_token = (now - last) * 1000.0 / max(1, len(event.tokens))
                last = now
                for token in event.tokens:
                    yield GenerationStep(
                        token_id=int(token),
                        step_ms=per_token,
                        node_latencies_ms=list(event.node_latencies_ms),
                        node_peak_memory_mb=list(event.node_peak_memory_mb),
                    )
                if event.done:
                    if event.error_message:
                        raise PipelineError(event.error_message)
                    with self._stats_lock:
                        self.drafted += event.drafted
                        self.accepted += event.accepted
                    if self._on_generation is not None:
                        self._on_generation(
                            event.drafted, event.accepted, event.reused_tokens
                        )
                    clean = True
                    return
            raise PipelineError("worker ended the stream without finishing")
        except grpc.RpcError as err:
            if failure:
                raise failure[0] from err
            if err.code() == grpc.StatusCode.DEADLINE_EXCEEDED:
                raise TimeoutError("generation exceeded its time budget") from err
            raise PipelineError(
                f"worker {first.node_id} failed: {err.code().name}: {err.details()}"
            ) from err
        finally:
            finished.set()
            stream.cancel()
            if not clean:
                self._end_session(session_id)

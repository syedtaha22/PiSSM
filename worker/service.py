"""
InferenceService implementation for worker nodes.

A worker holds one shard per loaded model. Each shard has a scheduler
thread that runs queued pipeline steps on the engine. Decode steps that
arrive together from different sessions are merged into one forward call,
so concurrent requests share a single pass over the weights. Results are
forwarded to the next worker, or delivered to the orchestrator when this
worker holds the last shard. Every failure is reported to the orchestrator
as a failed step instead of being left to time out.

Resource guarantees: a shard is admitted only if its weights, session
state and scratch memory fit the configured budget and the memory the
host reports as available, session counts and context lengths are
bounded, idle sessions are reclaimed, and work past its deadline is
dropped.
"""

import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grpc
import psutil

from cluster.channels import ChannelPool
from cluster.results import ResultStore
from inference import native
from inference.runtime import SamplingParams
from proto.generated import inference_pb2 as pb
from proto.generated import inference_pb2_grpc
from worker.execution import StepExecution
from worker.generate import GenerationCallbacks, run_generation
from worker.loading import ShardLoading
from worker.sessions import SessionManagement
from worker.state import (
    MB,
    Model,
    WorkerLimits,
    rss_mb,
)

logger = logging.getLogger(__name__)


class WorkerService(
    ShardLoading,
    StepExecution,
    SessionManagement,
    inference_pb2_grpc.InferenceServiceServicer,
):
    """
    Serves LoadShard, RunShard, EndSession, UnloadShard, Health and Ping.

    Parameters
    ----------
    node_id : str
        This worker's identifier, sent with load reports.
    pool : ChannelPool
        Shared channels used to reach peers and the orchestrator.
    limits : WorkerLimits
        Resource limits.
    """

    def __init__(
        self, node_id: str, pool: ChannelPool, limits: WorkerLimits | None = None
    ) -> None:
        self._node_id = node_id
        self._pool = pool
        self._limits = limits or WorkerLimits()
        self._models: dict[str, Model] = {}
        self._lock = threading.RLock()
        self._generations = 0
        self.results = ResultStore()
        self.callbacks = GenerationCallbacks(self.results)
        self._started = time.monotonic()
        # One sender keeps the chunks of a prompt in order on their way downstream.
        self._sender = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="pissm-send"
        )
        self._reporter = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="pissm-report"
        )
        self._stop = threading.Event()
        self._reaper = threading.Thread(
            target=self._reap_loop, name="pissm-reaper", daemon=True
        )
        self._reaper.start()
        total_mb = psutil.virtual_memory().total // MB
        self._budget_bytes = (self._limits.memory_budget_mb or int(total_mb * 0.8)) * MB

    # --- Generate ------------------------------------------------------

    def ready_model(self, name: str, context) -> Model:
        """
        Look up a model that is ready to serve, aborting the call otherwise.

        Parameters
        ----------
        name : str
            Model name.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        Model
            The ready model.
        """
        with self._lock:
            model = self._models.get(name)
        if model is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"model '{name}' not loaded")
        if model.state != "ready":
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"model '{name}' is {model.state}: {model.error}".strip(": "),
            )
        return model

    def sampling_from(self, message, context) -> SamplingParams:
        """
        Build and validate sampling parameters from their wire form.

        Parameters
        ----------
        message : pissm.SamplingParams
            The message.
        context : grpc.ServicerContext
            The call context, aborted with INVALID_ARGUMENT if invalid.

        Returns
        -------
        SamplingParams
            The validated parameters.
        """
        try:
            sampling = SamplingParams(
                temperature=message.temperature,
                top_k=message.top_k,
                top_p=message.top_p or 1.0,
                min_p=message.min_p,
                repetition_penalty=message.repetition_penalty or 1.0,
                seed=message.seed,
            )
            sampling.validate()
        except ValueError as err:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(err))
        return sampling

    def Generate(self, request, context):
        """
        Run a whole generation on this worker and stream its tokens.

        Parameters
        ----------
        request : pissm.GenerateRequest
            The generation.
        context : grpc.ServicerContext
            The call context.

        Yields
        ------
        pissm.GenerateEvent
            Token events, then a final event with done set.
        """
        with self._lock:
            if self._generations >= self._limits.max_generations:
                busy = True
            else:
                busy = False
                self._generations += 1
        if busy:
            context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                f"generation limit reached ({self._limits.max_generations})",
            )
        try:
            yield from run_generation(self, request, context)
        finally:
            with self._lock:
                self._generations -= 1

    # --- unload, health, ping ------------------------------------------

    def UnloadShard(self, request, context):
        """
        Release a shard and all of its sessions.

        Parameters
        ----------
        request : pissm.UnloadShardRequest
            The model to unload.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.UnloadShardResponse
            success is True if the model was present.
        """
        with self._lock:
            model = self._models.pop(request.model_name, None)
        if model is None:
            return pb.UnloadShardResponse(success=False)
        freed = self._shutdown_model(model)
        return pb.UnloadShardResponse(success=True, memory_freed_mb=freed // MB)

    def _shutdown_model(self, model: Model) -> int:
        """
        Stop a model's scheduler and free its memory.

        Parameters
        ----------
        model : Model
            The model.

        Returns
        -------
        int
            Bytes of weights released.
        """
        with model.lock:
            model.stopping = True
        model.pending.put(None)
        if model.thread is not None:
            model.thread.join(timeout=30)
        pending = []
        while True:
            try:
                item = model.pending.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                pending.append(item)
        pending = [s for s in model.held if s is not None] + pending
        model.held.clear()
        for step in pending:
            self._deliver(
                step,
                pb.StepResult(
                    ok=False, error_message=f"model '{model.name}' was unloaded"
                ),
            )
        freed = 0
        with model.lock:
            for entry in list(model.sessions.values()):
                entry.session.close()
            model.sessions.clear()
            for snap in model.snapshots.values():
                snap.session.close()
            model.snapshots.clear()
            if model.shard is not None:
                freed = model.shard.weight_bytes
                model.shard.close()
                model.shard = None
        return freed

    def Health(self, request, context):
        """
        Report resource use and model state.

        Parameters
        ----------
        request : pissm.HealthRequest
            Unused.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.HealthResponse
            A snapshot of this worker.
        """
        with self._lock:
            models = list(self._models.values())
        entries = []
        for m in models:
            with m.lock:
                entries.append(
                    pb.ModelHealth(
                        model_name=m.name,
                        state=m.state,
                        error_message=m.error,
                        layer_start=m.request.layer_start,
                        layer_end=m.request.layer_end,
                        weights_mb=(m.shard.weight_bytes // MB) if m.shard else 0,
                        sessions=len(m.sessions),
                        max_sessions=m.max_sessions,
                        steps_total=m.steps,
                        tokens_total=m.tokens,
                    )
                )
        return pb.HealthResponse(
            node_id=self._node_id,
            rss_mb=rss_mb(),
            available_ram_mb=int(psutil.virtual_memory().available // MB),
            uptime_s=int(time.monotonic() - self._started),
            engine=native.simd_name(),
            threads=native.get_lib().pissm_threads(),
            models=entries,
        )

    def Ping(self, request, context):
        """
        Echo a payload.

        Parameters
        ----------
        request : pissm.PingRequest
            The payload.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.PingResponse
            The same payload.
        """
        return pb.PingResponse(payload=request.payload)

    def shutdown(self) -> None:
        """
        Stop background work and release every model.
        """
        self._stop.set()
        with self._lock:
            models = list(self._models.values())
            self._models.clear()
        for model in models:
            self._shutdown_model(model)
        self._sender.shutdown(wait=False, cancel_futures=True)
        self._reporter.shutdown(wait=False, cancel_futures=True)

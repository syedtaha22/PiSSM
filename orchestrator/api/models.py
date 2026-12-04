"""
Model lifecycle: loading models onto workers, waiting for them, and recovering from a lost worker.
"""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import grpc
from fastapi import HTTPException

from cluster.channels import ChannelPool
from cluster.results import ResultStore
from inference.manifest import ModelManifest
from inference.model_registry import ModelRegistry
from orchestrator.api.settings import (
    DEFAULT_LOAD_WAIT_TIMEOUT_S,
    STATUS_POLL_INTERVAL_S,
    HttpSettings,
)
from orchestrator.api.views import ModelState
from orchestrator.dispatch import DispatchError, DispatchPlan, plan_dispatch
from orchestrator.models import ModelResolutionError, resolve_model
from orchestrator.node_registry import NodeRegistry
from orchestrator.pipeline import PipelineRunner
from proto.generated import inference_pb2 as pb

logger = logging.getLogger(__name__)


def count_generation(metrics):
    """
    Build the callback that records speculative decoding and prefix cache statistics.

    Parameters
    ----------
    metrics : Metrics
        The metrics registry.

    Returns
    -------
    callable
        Takes drafted, accepted and reused token counts and adds them to the counters.
    """

    def count(drafted: int, accepted: int, reused: int) -> None:
        metrics.inc("pissm_speculative_tokens_drafted_total", drafted)
        metrics.inc("pissm_speculative_tokens_accepted_total", accepted)
        metrics.inc("pissm_prefix_cache_reused_tokens_total", reused)

    return count


class ModelManager:
    """
    Tracks which models are loading, ready or failed, and drives their lifecycle.

    Only one model is resident at a time, so starting a new load unloads whichever model
    is currently ready.

    Parameters
    ----------
    registry : NodeRegistry
        Live node registry.
    model_registry : ModelRegistry
        Registered model manifests.
    result_store : ResultStore
        Store shared with the callback servicer.
    callback_address : str
        Address workers use to reach the callback service.
    pool : ChannelPool
        Persistent channels to workers.
    cfg : HttpSettings
        Limits.
    metrics : Metrics
        Metrics registry.
    """

    def __init__(
        self,
        registry: NodeRegistry,
        model_registry: ModelRegistry,
        result_store: ResultStore,
        callback_address: str,
        pool: ChannelPool,
        cfg: HttpSettings,
        metrics,
    ) -> None:
        self._registry = registry
        self._model_registry = model_registry
        self._result_store = result_store
        self._callback_address = callback_address
        self._pool = pool
        self._cfg = cfg
        self._metrics = metrics
        self._states: dict[str, ModelState] = {}
        self._lock = threading.Lock()
        self._recovery_lock = threading.Lock()

    def state(self, name: str):
        """
        Return a model's state.

        Parameters
        ----------
        name : str
            Model name.

        Returns
        -------
        ModelState or None
            The state, or None if the model was never loaded.
        """
        with self._lock:
            return self._states.get(name)

    def active(self) -> list:
        """
        List the models that are loading or ready and have a plan.

        Returns
        -------
        list[tuple[str, ModelState]]
            Name and state pairs.
        """
        with self._lock:
            return [
                (n, s)
                for n, s in self._states.items()
                if s.plan is not None and s.status in ("loading", "ready")
            ]

    def remove(self, name: str):
        """
        Forget a model's state without unloading it.

        Parameters
        ----------
        name : str
            Model name.

        Returns
        -------
        ModelState or None
            The removed state.
        """
        with self._lock:
            return self._states.pop(name, None)

    def take_for_redistribution(self, name: str) -> ModelState:
        """
        Remove a model's state so it can be planned again.

        Parameters
        ----------
        name : str
            Model name.

        Returns
        -------
        ModelState
            The removed state.

        Raises
        ------
        HTTPException
            400 if the model was never loaded, 409 if it is still loading.
        """
        with self._lock:
            state = self._states.get(name)
            if state is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{name}' has not been loaded yet - nothing to redistribute",
                )
            if state.status == "loading":
                raise HTTPException(
                    status_code=409, detail=f"Model '{name}' is still loading"
                )
            del self._states[name]
        return state

    def shutdown(self) -> None:
        """
        Unload every model.
        """
        with self._lock:
            states = list(self._states.values())
            self._states.clear()
        for state in states:
            self.unload_state(state)

    def unload_state(self, state: ModelState) -> None:
        """
        Free a model's shards on its workers.

        Parameters
        ----------
        state : ModelState
            The state whose runner should be unloaded.
        """
        if state.runner is None:
            return
        try:
            state.runner.unload()
        except Exception:
            logger.warning(
                "failed to cleanly unload '%s'", state.plan.model_name, exc_info=True
            )

    def ensure_loading_started(self, manifest: ModelManifest) -> ModelState:
        """
        Return a model's state, starting a background load if needed.

        Only one model is resident at a time, so starting a new load
        unloads whichever model is currently ready.

        Parameters
        ----------
        manifest : ModelManifest
            The model to load.

        Returns
        -------
        ModelState
            The current state, which may already be an error.
        """
        with self._lock:
            state = self._states.get(manifest.name)
            if state is not None and state.status in ("loading", "ready"):
                return state
            others = [
                (name, s) for name, s in self._states.items() if s.status == "ready"
            ]
            for name, _ in others:
                del self._states[name]
            # Claim the load before resolving and planning, which can take a
            # while, so a concurrent request waits for this one.
            self._states[manifest.name] = ModelState(status="loading")
        for _, other in others:
            self.unload_state(other)

        try:
            info = resolve_model(manifest, allow_download=self._cfg.allow_download)
            plan = plan_dispatch(
                manifest,
                self._registry,
                info.spec,
                max_sessions=self._cfg.max_concurrent_generations,
            )
        except (DispatchError, ModelResolutionError) as err:
            state = ModelState(status="error", error=str(err))
            with self._lock:
                self._states[manifest.name] = state
            return state

        state = ModelState(status="loading", plan=plan, info=info)
        with self._lock:
            self._states[manifest.name] = state

        def _load() -> None:
            started = time.monotonic()
            runner = PipelineRunner(
                plan=plan,
                config_json=info.config_json,
                manifest=manifest,
                callback_address=self._callback_address,
                result_store=self._result_store,
                pool=self._pool,
                registry=self._registry,
                max_sessions=self._cfg.max_concurrent_generations,
                on_generation=count_generation(self._metrics),
            )
            try:
                runner.load()
            except Exception as err:  # noqa: BLE001
                logger.error("failed to load model '%s': %s", manifest.name, err)
                with self._lock:
                    self._states[manifest.name] = ModelState(
                        status="error", plan=plan, info=info, error=str(err)
                    )
                return
            logger.info(
                "model '%s' loaded in %.1fs", manifest.name, time.monotonic() - started
            )
            with self._lock:
                self._states[manifest.name] = ModelState(
                    status="ready", plan=plan, info=info, runner=runner
                )

        threading.Thread(
            target=_load, name=f"pissm-load-{manifest.name}", daemon=True
        ).start()
        return state

    def get_ready_state(
        self,
        manifest: ModelManifest,
        wait_timeout_s: float = DEFAULT_LOAD_WAIT_TIMEOUT_S,
    ) -> ModelState:
        """
        Block until a model is ready, starting a load if needed.

        Parameters
        ----------
        manifest : ModelManifest
            The model.
        wait_timeout_s : float
            Longest wait.

        Returns
        -------
        ModelState
            The ready state.

        Raises
        ------
        HTTPException
            503 if no worker is available, 400 for other load errors,
            504 on timeout.
        """
        self.ensure_loading_started(manifest)
        deadline = time.monotonic() + wait_timeout_s
        while True:
            with self._lock:
                state = self._states[manifest.name]
            if state.status == "ready":
                return state
            if state.status == "error":
                if state.error and "no available" in state.error:
                    raise HTTPException(status_code=503, detail=state.error)
                raise HTTPException(status_code=400, detail=state.error)
            if time.monotonic() > deadline:
                raise HTTPException(
                    status_code=504,
                    detail=f"Timed out waiting for model '{manifest.name}' to load",
                )
            time.sleep(STATUS_POLL_INTERVAL_S)

    def probe_plan(self, plan: DispatchPlan) -> list:
        """
        Find the workers of a plan that no longer answer.

        Parameters
        ----------
        plan : DispatchPlan
            The plan to check.

        Returns
        -------
        list[str]
            Node ids that failed a health probe.
        """

        def probe(a):
            try:
                self._pool.inference(a.address).Health(pb.HealthRequest(), timeout=2)
                return None
            except grpc.RpcError:
                return a.node_id

        with ThreadPoolExecutor(max_workers=len(plan.assignments)) as ex:
            return [n for n in ex.map(probe, plan.assignments) if n]

    def recover(self, failed: ModelState) -> ModelState | None:
        """
        Replace a pipeline that lost a worker with one over the survivors.

        Safe to call from several failing generations at once: the first
        does the work and the others pick up its result.

        Parameters
        ----------
        failed : ModelState
            The state whose runner just failed.

        Returns
        -------
        ModelState or None
            The new ready state, or None if no worker was lost or the
            model does not fit the remaining workers.
        """
        name = failed.plan.model_name
        manifest = self._model_registry.get(name)
        if manifest is None:
            return None
        with self._recovery_lock:
            with self._lock:
                current = self._states.get(name)
            if current is not None and current.runner is not failed.runner:
                return current if current.status == "ready" else None
            dead = self.probe_plan(failed.plan)
            if not dead:
                return None
            for node_id in dead:
                self._registry.mark_unavailable(node_id)
            logger.warning(
                "lost worker(s) %s while serving '%s', replanning on the remaining nodes",
                ", ".join(dead),
                name,
            )
            with self._lock:
                self._states.pop(name, None)
            self.unload_state(failed)
            state = self.ensure_loading_started(manifest)
            deadline = time.monotonic() + DEFAULT_LOAD_WAIT_TIMEOUT_S
            while state.status == "loading" and time.monotonic() < deadline:
                time.sleep(STATUS_POLL_INTERVAL_S)
                with self._lock:
                    state = self._states.get(name, state)
            if state.status != "ready":
                logger.error("could not recover '%s': %s", name, state.error)
                return None
            self._metrics.inc("pissm_recoveries_total")
            return state

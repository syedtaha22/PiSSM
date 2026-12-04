"""
Loading shards: admission, validation, background build and the load report.
"""

import json
import logging
import threading
import time

import grpc
import psutil

from inference import native
from inference.checkpoint import CheckpointError, CheckpointSource
from inference.qcache import verify_memo_path
from inference.runtime import (
    Shard,
    ShardError,
)
from inference.spec import UnsupportedModelError, estimate_shard_bytes, spec_from_config
from proto.generated import inference_pb2 as pb
from worker.state import (
    CALLBACK_RETRIES,
    DEFAULT_MAX_CONTEXT,
    HARD_MAX_CONTEXT,
    HARD_MAX_SESSIONS,
    MAX_CONFIG_BYTES,
    MB,
    Model,
    format_error,
)

logger = logging.getLogger(__name__)


class ShardLoading:
    """
    LoadShard and the memory admission it relies on.

    Mixed into WorkerService, which supplies the attributes used here.
    """

    # --- memory admission ----------------------------------------------

    def _reserved_bytes(self) -> int:
        """
        Memory reserved by every model on this worker.

        Returns
        -------
        int
            Bytes.
        """
        return sum(
            m.reserved + sum(s.nbytes for s in list(m.snapshots.values()))
            for m in self._models.values()
        )

    # --- LoadShard -----------------------------------------------------

    def LoadShard(self, request, context):
        """
        Validate a shard assignment and start loading it in the background.

        Parameters
        ----------
        request : pissm.LoadShardRequest
            The assignment.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.LoadShardResponse
            accepted is True if loading started or the same assignment
            is already present.
        """
        try:
            spec, max_context, max_sessions, estimate = self._validate_load(request)
        except (ValueError, UnsupportedModelError) as err:
            return pb.LoadShardResponse(accepted=False, error_message=str(err))

        with self._lock:
            existing = self._models.get(request.model_name)
            if existing is not None:
                same = (
                    existing.request.layer_start == request.layer_start
                    and existing.request.layer_end == request.layer_end
                    and existing.request.checkpoint == request.checkpoint
                    and existing.request.quant == request.quant
                )
                if not same:
                    return pb.LoadShardResponse(
                        accepted=False,
                        error_message=f"'{request.model_name}' is already loaded with a "
                        "different assignment; unload it first",
                    )
                if existing.state != "loading":
                    self._reporter.submit(self._report, existing)
                return pb.LoadShardResponse(accepted=True)

            available = psutil.virtual_memory().available
            needed = estimate["total"]
            if self._reserved_bytes() + needed > self._budget_bytes:
                self._drop_snapshots()
            if self._reserved_bytes() + needed > self._budget_bytes:
                return pb.LoadShardResponse(
                    accepted=False,
                    error_message=f"shard needs {needed // MB} MB but only "
                    f"{(self._budget_bytes - self._reserved_bytes()) // MB} MB of the "
                    "memory budget is free",
                )
            if needed > available * 0.95:
                return pb.LoadShardResponse(
                    accepted=False,
                    error_message=f"shard needs {needed // MB} MB but the host reports only "
                    f"{available // MB} MB available",
                )
            model = Model(
                name=request.model_name,
                request=request,
                max_context=max_context,
                max_sessions=max_sessions,
                wire_dtype=request.wire_dtype,
                reserved=needed,
            )
            self._models[request.model_name] = model

        threading.Thread(
            target=self._load_background,
            args=(model, spec),
            name=f"pissm-load-{request.model_name}",
            daemon=True,
        ).start()
        return pb.LoadShardResponse(accepted=True)

    def _validate_load(self, request):
        """
        Check a LoadShardRequest and size the shard.

        Parameters
        ----------
        request : pissm.LoadShardRequest
            The assignment.

        Returns
        -------
        tuple
            The ModelSpec, session context bound, session count bound
            and the memory estimate.

        Raises
        ------
        ValueError
            If any field is invalid.
        """
        if not request.model_name or len(request.model_name) > 128:
            raise ValueError("model_name must be 1 to 128 characters")
        if len(request.config_json) > MAX_CONFIG_BYTES:
            raise ValueError("config_json is too large")
        try:
            cfg = json.loads(request.config_json)
        except ValueError as err:
            raise ValueError(f"config_json is not valid JSON: {err}") from err
        if not isinstance(cfg, dict):
            raise ValueError("config_json must be a JSON object")  # noqa: TRY004
        try:
            spec = spec_from_config(cfg)
        except (KeyError, TypeError) as err:
            raise ValueError(f"config is missing or has a bad field: {err}") from err
        if not 0 <= request.layer_start < request.layer_end <= spec.n_layers:
            raise ValueError(
                f"layer range [{request.layer_start}, {request.layer_end}) is outside "
                f"the model's {spec.n_layers} layers"
            )
        if request.quant not in native.QUANT_NAMES:
            raise ValueError(f"unknown quantization '{request.quant}'")
        max_context = request.max_context or DEFAULT_MAX_CONTEXT
        max_context = min(max_context, self._limits.max_context, HARD_MAX_CONTEXT)
        if spec.max_context:
            max_context = min(max_context, spec.max_context)
        if max_context < 8:
            raise ValueError("max_context is too small")
        max_sessions = request.max_sessions or 4
        max_sessions = min(max_sessions, self._limits.max_sessions, HARD_MAX_SESSIONS)
        if request.next_worker_address and request.layer_end == spec.n_layers:
            raise ValueError("the last shard must not have a next worker")
        if not request.next_worker_address and request.layer_end != spec.n_layers:
            raise ValueError("a shard that is not last needs a next worker address")
        estimate = estimate_shard_bytes(
            spec,
            request.quant,
            request.layer_start,
            request.layer_end,
            request.layer_start == 0,
            request.layer_end == spec.n_layers,
            max_context,
            max_sessions=max_sessions,
        )
        return spec, max_context, max_sessions, estimate

    def _load_background(self, model: Model, spec) -> None:
        """
        Build the shard, then report the outcome to the orchestrator.

        Parameters
        ----------
        model : Model
            The model entry being loaded.
        spec : ModelSpec
            Its specification.
        """
        req = model.request
        start = time.monotonic()
        try:
            digests = {d.filename: d.sha256 for d in req.file_digests}
            source = CheckpointSource(
                req.checkpoint,
                sha256=digests,
                allow_download=self._limits.allow_download,
                verify_memo=verify_memo_path(),
            )
            shard = Shard(spec, req.layer_start, req.layer_end, req.quant)
            shard.load(source)
            with model.lock:
                if model.stopping:
                    shard.close()
                    return
                model.shard = shard
                model.state = "ready"
            model.thread = threading.Thread(
                target=self._schedule_loop,
                args=(model,),
                name=f"pissm-sched-{model.name}",
                daemon=True,
            )
            model.thread.start()
            logger.info(
                "Shard '%s' layers [%d, %d) ready: %d MB weights in %.1fs (%s)",
                model.name,
                req.layer_start,
                req.layer_end,
                shard.weight_bytes // MB,
                time.monotonic() - start,
                req.quant,
            )
        except (
            ShardError,
            CheckpointError,
            UnsupportedModelError,
            native.EngineError,
        ) as err:
            model.state = "error"
            model.error = format_error(err)
            logger.error("Loading '%s' failed: %s", model.name, model.error)
        except Exception as err:
            model.state = "error"
            model.error = f"unexpected error: {format_error(err)}"
            logger.exception("Loading '%s' failed unexpectedly", model.name)
        self._report(model)

    def _report(self, model: Model) -> None:
        """
        Tell the orchestrator how a load ended.

        Parameters
        ----------
        model : Model
            The model entry.
        """
        addr = model.request.orchestrator_callback_address
        if not addr:
            return
        ok = model.state == "ready"
        message = pb.ShardReadyRequest(
            model_name=model.name,
            node_id=self._node_id,
            success=ok,
            error_message=model.error,
            memory_used_mb=(model.shard.weight_bytes // MB) if ok else 0,
            layers_loaded=(
                (model.request.layer_end - model.request.layer_start) if ok else 0
            ),
        )
        for attempt in range(CALLBACK_RETRIES):
            try:
                self._pool.callback(addr).ReportShardReady(
                    message, timeout=10, wait_for_ready=True
                )
                return
            except grpc.RpcError as err:
                logger.warning(
                    "ReportShardReady attempt %d failed: %s",
                    attempt + 1,
                    format_error(err),
                )
                time.sleep(0.2 * (attempt + 1))

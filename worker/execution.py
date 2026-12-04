"""
Running steps: RunShard, the scheduler that batches decode steps, and result handoff.
"""

import logging
import queue
import threading
import time

import grpc
import numpy as np

from cluster import tensors
from inference.runtime import (
    MAX_SEQS_PER_CALL,
    SamplingParams,
    ShardError,
)
from proto.generated import inference_pb2 as pb
from worker.state import (
    CALLBACK_RETRIES,
    MAX_BATCH_SAMPLES,
    MAX_DECODE_TOKENS,
    RECENT_ACTIVITY_S,
    SNAPSHOT_MISS,
    Entry,
    Model,
    Step,
    format_error,
    rss_mb,
)

logger = logging.getLogger(__name__)


class StepExecution:
    """
    RunShard and the scheduler thread behind it.

    Mixed into WorkerService, which supplies the attributes used here.
    """

    # --- RunShard ------------------------------------------------------

    def RunShard(self, request, context):
        """
        Accept one pipeline step.

        Parameters
        ----------
        request : pissm.RunShardRequest
            The step.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.RunShardResponse
            accepted is True once the step is queued. A worker that
            owns the whole model and has no callback address waits for
            and returns the result inline.
        """
        with self._lock:
            model = self._models.get(request.model_name)
        if model is None:
            context.abort(
                grpc.StatusCode.NOT_FOUND, f"model '{request.model_name}' not loaded"
            )
        if model.state != "ready":
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"model '{request.model_name}' is {model.state}: {model.error}".strip(
                    ": "
                ),
            )
        shard = model.shard
        inline = not request.orchestrator_callback_address
        if inline and not shard.is_last:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "a callback address is required unless this worker owns the last shard",
            )
        if request.deadline_unix_ms and time.time() * 1000 > request.deadline_unix_ms:
            context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED, "step deadline already passed"
            )

        decode = request.kind == pb.STEP_DECODE
        extend = request.kind == pb.STEP_EXTEND
        d = shard.spec.d_model
        try:
            sampling = SamplingParams(
                temperature=request.sampling.temperature,
                top_k=request.sampling.top_k,
                top_p=request.sampling.top_p or 1.0,
                min_p=request.sampling.min_p,
                repetition_penalty=request.sampling.repetition_penalty or 1.0,
                seed=request.sampling.seed,
            )
            sampling.validate()
            limit = MAX_DECODE_TOKENS if decode else model.max_context
            max_elements = limit if shard.is_first else limit * d
            array = tensors.decode(
                request.input,
                max_elements,
                expect_dtype=tensors.WIRE_I32 if shard.is_first else None,
            )
            if not shard.is_first:
                if array.ndim != 2 or array.shape[1] != d or array.shape[0] < 1:
                    raise ValueError(f"hidden input must have shape (n, {d})")
            elif array.ndim != 1 or array.shape[0] < 1:
                raise ValueError("token input must be a non-empty vector")
            if len(request.session_id) == 0 or len(request.session_id) > 128:
                raise ValueError("session_id must be 1 to 128 characters")
        except (ValueError, tensors.WireError) as err:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(err))

        with model.lock:
            if model.stopping:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "model is unloading")
            entry = model.sessions.get(request.session_id)
            if decode or extend:
                if entry is None:
                    context.abort(
                        grpc.StatusCode.NOT_FOUND,
                        f"unknown session '{request.session_id}'",
                    )
                if decode and entry.in_flight:
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        "a step is already in flight",
                    )
            else:
                if entry is not None:
                    if entry.in_flight:
                        context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            "a step is already in flight",
                        )
                    entry.session.close()
                    del model.sessions[request.session_id]
                if len(model.sessions) >= model.max_sessions:
                    context.abort(
                        grpc.StatusCode.RESOURCE_EXHAUSTED,
                        f"session limit reached ({model.max_sessions})",
                    )
                ctx = request.max_context or model.max_context
                ctx = min(ctx, model.max_context)
                reuse = request.reuse_len if request.reuse_key else 0
                if reuse + array.shape[0] > ctx:
                    context.abort(
                        grpc.StatusCode.INVALID_ARGUMENT,
                        f"prompt of {reuse + array.shape[0]} tokens exceeds the "
                        f"context limit {ctx}",
                    )
                snapshot = None
                if request.reuse_key:
                    snapshot = model.snapshots.get(request.reuse_key)
                    exact_only = shard.spec.arch == "mamba"
                    covers = snapshot is not None and (
                        snapshot.n_tokens == reuse
                        or (not exact_only and 0 < reuse <= snapshot.n_tokens)
                    )
                    if not covers:
                        return pb.RunShardResponse(
                            accepted=False, error_message=SNAPSHOT_MISS
                        )
                    model.snapshots.move_to_end(request.reuse_key)
                try:
                    session = shard.new_session(ctx)
                    if snapshot is not None:
                        session.copy_from(snapshot.session, reuse)
                    entry = Entry(session, time.monotonic())
                except ShardError as err:
                    context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(err))
                model.sessions[request.session_id] = entry
            entry.queued += 1
            entry.last_used = time.monotonic()

        step = Step(
            request=request,
            entry=entry,
            array=array,
            sampling=sampling,
            enqueued=time.monotonic(),
            inline=threading.Event() if inline else None,
        )
        model.pending.put(step)
        if not inline:
            return pb.RunShardResponse(accepted=True)

        timeout = 600.0
        if request.deadline_unix_ms:
            timeout = max(0.1, request.deadline_unix_ms / 1000 - time.time())
        if not step.inline.wait(timeout):
            return pb.RunShardResponse(accepted=False, error_message="step timed out")
        return pb.RunShardResponse(accepted=True, result=step.inline_result)

    # --- scheduler -----------------------------------------------------

    def _schedule_loop(self, model: Model) -> None:
        """
        Run queued steps on the engine, merging concurrent decode steps.

        Parameters
        ----------
        model : Model
            The model whose queue this thread serves.
        """
        while True:
            first = model.held.pop(0) if model.held else model.pending.get()
            if first is None:
                return
            batch = [first]
            if first.request.kind == pb.STEP_DECODE:
                leftover = []
                window_end = time.monotonic() + self._limits.batch_window_ms / 1000.0
                while len(batch) < MAX_SEQS_PER_CALL:
                    if model.held:
                        nxt = model.held.pop(0)
                    else:
                        try:
                            nxt = model.pending.get_nowait()
                        except queue.Empty:
                            remaining = window_end - time.monotonic()
                            if remaining <= 0 or not self._more_expected(model):
                                break
                            try:
                                nxt = model.pending.get(timeout=remaining)
                            except queue.Empty:
                                break
                    if nxt is None:
                        model.pending.put(None)
                        break
                    samples = sum(max(1, b.request.n_sample) for b in batch)
                    fits = samples + max(1, nxt.request.n_sample) <= MAX_BATCH_SAMPLES
                    if nxt.request.kind == pb.STEP_DECODE and fits:
                        batch.append(nxt)
                    else:
                        leftover.append(nxt)
                # Steps that did not join the batch keep their place in line, which
                # matters for the chunks of one prompt.
                model.held[:0] = leftover
            self._run_batch(model, batch)

    def _more_expected(self, model: Model) -> bool:
        """
        Whether another session is likely to submit a decode step very soon.

        A session that finished a step moments ago and has none in flight
        is most likely waiting for its client to send the next token.

        Parameters
        ----------
        model : Model
            The model.

        Returns
        -------
        bool
            True if at least one such session exists.
        """
        now = time.monotonic()
        with model.lock:
            return any(
                not e.in_flight and now - e.last_used < RECENT_ACTIVITY_S
                for e in model.sessions.values()
            )

    def _run_batch(self, model: Model, batch: list) -> None:
        """
        Execute a batch of steps and hand off each outcome.

        Parameters
        ----------
        model : Model
            The model.
        batch : list[Step]
            Steps to run together.
        """
        now_ms = time.time() * 1000
        live = []
        for step in batch:
            deadline = step.request.deadline_unix_ms
            if deadline and now_ms > deadline:
                self._finish(model, step, error="deadline exceeded before execution")
            elif step.entry.end_requested:
                self._finish(model, step, error="session ended before the step ran")
            else:
                live.append(step)
        if not live:
            return
        shard = model.shard
        t0 = time.perf_counter()
        try:
            for s in live:
                if s.request.commit_keep:
                    s.entry.session.commit(s.request.commit_keep)
            if shard.is_last and not shard.is_first:
                for s in live:
                    s.entry.session.extend_history(
                        s.request.new_tokens, s.request.capture
                    )
            items = [(s.entry.session, s.array) for s in live]
            result = shard.forward(
                items,
                sampling=[s.sampling for s in live] if shard.is_last else None,
                n_sample=[
                    -1 if s.request.more else max(1, s.request.n_sample) for s in live
                ],
                capture=[bool(s.request.capture) for s in live],
            )
        except Exception as err:  # noqa: BLE001
            logger.warning("forward failed on '%s': %s", model.name, format_error(err))
            for step in live:
                self._finish(
                    model, step, error=f"worker {self._node_id}: {format_error(err)}"
                )
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with model.lock:
            model.steps += len(live)
        for i, step in enumerate(live):
            if shard.is_last:
                with model.lock:
                    model.tokens += 1
                self._finish(
                    model,
                    step,
                    tokens=[int(t) for t in result.sampled[i]],
                    compute_ms=elapsed_ms,
                )
            else:
                self._finish(
                    model, step, hidden=result.hidden[i], compute_ms=elapsed_ms
                )

    def _finish(
        self,
        model: Model,
        step: Step,
        error: str = "",
        tokens: list | None = None,
        hidden: np.ndarray | None = None,
        compute_ms: float = 0.0,
    ) -> None:
        """
        Complete a step: release the session, then deliver or forward.

        Parameters
        ----------
        model : Model
            The model.
        step : Step
            The finished step.
        error : str
            Failure description, empty on success.
        tokens : list[int] or None
            Sampled tokens, one per sampled position, for the last shard.
        hidden : numpy.ndarray or None
            Output activations, for other shards.
        compute_ms : float
            Time spent in the engine.
        """
        with model.lock:
            step.entry.queued = max(0, step.entry.queued - 1)
            step.entry.last_used = time.monotonic()
            if step.entry.end_requested or error:
                self._drop_session(model, step.request.session_id, step.entry)

        req = step.request
        latencies = list(req.node_latencies_ms) + [compute_ms]
        memory = list(req.node_peak_memory_mb) + [rss_mb()]
        if not error and req.more and model.shard.is_last:
            return
        if error or model.shard.is_last:
            result = pb.StepResult(
                ok=not error,
                error_message=error,
                token_id=tokens[-1] if tokens else 0,
                tokens=tokens or [],
                node_latencies_ms=latencies,
                node_peak_memory_mb=memory,
            )
            self._deliver(step, result)
            return

        forward = pb.RunShardRequest(
            model_name=req.model_name,
            session_id=req.session_id,
            request_id=req.request_id,
            kind=req.kind,
            input=tensors.encode(hidden, model.wire_dtype),
            sampling=req.sampling,
            orchestrator_callback_address=req.orchestrator_callback_address,
            deadline_unix_ms=req.deadline_unix_ms,
            node_latencies_ms=latencies,
            node_peak_memory_mb=memory,
            max_context=req.max_context,
            n_sample=req.n_sample,
            capture=req.capture,
            commit_keep=req.commit_keep,
            more=req.more,
            reuse_key=req.reuse_key,
            reuse_len=req.reuse_len,
            new_tokens=(
                [int(t) for t in step.array]
                if model.shard.is_first
                else list(req.new_tokens)
            ),
        )
        self._sender.submit(self._forward, model, step, forward)

    def _forward(self, model: Model, step: Step, forward) -> None:
        """
        Send activations to the next worker, reporting a failure upstream.

        Parameters
        ----------
        model : Model
            The model.
        step : Step
            The step being forwarded.
        forward : pissm.RunShardRequest
            The request for the next worker.
        """
        addr = model.request.next_worker_address
        timeout = 30.0
        if forward.deadline_unix_ms:
            timeout = max(0.5, forward.deadline_unix_ms / 1000 - time.time())
        try:
            reply = self._pool.inference(addr).RunShard(forward, timeout=timeout)
            if not reply.accepted:
                raise RuntimeError(
                    reply.error_message or "next worker rejected the step"
                )
        except Exception as err:  # noqa: BLE001
            message = f"worker {self._node_id} could not forward to {addr}: {format_error(err)}"
            logger.warning(message)
            result = pb.StepResult(
                ok=False,
                error_message=message,
                node_latencies_ms=forward.node_latencies_ms,
                node_peak_memory_mb=forward.node_peak_memory_mb,
            )
            with model.lock:
                self._drop_session(model, forward.session_id, step.entry)
            self._deliver(step, result)

    def _deliver(self, step: Step, result) -> None:
        """
        Hand a step's outcome to the orchestrator.

        Parameters
        ----------
        step : Step
            The step.
        result : pissm.StepResult
            The outcome.
        """
        if step.inline is not None:
            step.inline_result = result
            step.inline.set()
            return
        addr = step.request.orchestrator_callback_address
        message = pb.DeliverResultRequest(
            request_id=step.request.request_id, result=result
        )
        for attempt in range(CALLBACK_RETRIES):
            try:
                self._pool.callback(addr).DeliverResult(
                    message, timeout=10, wait_for_ready=True
                )
                return
            except grpc.RpcError as err:
                logger.warning(
                    "DeliverResult attempt %d failed: %s",
                    attempt + 1,
                    format_error(err),
                )
                time.sleep(0.1 * (attempt + 1))

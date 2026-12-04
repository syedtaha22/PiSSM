"""
Worker-driven generation.

The worker that owns the first shard runs a whole generation itself and
streams the tokens to the caller. The per-token loop therefore never
leaves the cluster: no round trip to the orchestrator, and a model on one
worker never touches the network between tokens.

The loop may also draft several tokens ahead from repeated n-grams and
verify them in a single pass (speculative decoding). The verification
samples with the requested sampler at every position, so the output is
identical to decoding one token at a time.
"""

import hashlib
import logging
import secrets
import time
import uuid

import grpc
import numpy as np

from cluster import tensors
from cluster.results import ResultStore
from inference.speculate import NGramDrafter, accepted_prefix
from proto.generated import inference_pb2 as pb
from proto.generated import inference_pb2_grpc

logger = logging.getLogger(__name__)

MAX_DRAFT = 8
STEP_TIMEOUT_S = 60.0
POLL_S = 0.25
MISS_LIMIT = 3
COOLDOWN_TOKENS = 16
PREFILL_CHUNK = 64
SNAPSHOT_MISS = "snapshot-miss"


class GenerationCallbacks(inference_pb2_grpc.PipelineCallbackServiceServicer):
    """
    Receives step results for generations this worker drives.

    Only DeliverResult is served. ReportShardReady is meant for the
    orchestrator.

    Parameters
    ----------
    store : ResultStore
        Store the generation loop waits on.
    """

    def __init__(self, store: ResultStore) -> None:
        self._store = store

    def DeliverResult(self, request, context):
        """
        Store the outcome of one step.

        Parameters
        ----------
        request : pissm.DeliverResultRequest
            The result.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.DeliverResultResponse
            acknowledged is False if no generation waits for the result.
        """
        return pb.DeliverResultResponse(
            acknowledged=self._store.deliver(request.request_id, request.result)
        )

    def ReportShardReady(self, request, context):
        """
        Reject load reports, which belong to the orchestrator.

        Parameters
        ----------
        request : pissm.ShardReadyRequest
            The report.
        context : grpc.ServicerContext
            The call context.

        Returns
        -------
        pissm.ShardReadyResponse
            Never returned.
        """
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "not an orchestrator")


class _Failure(Exception):
    """
    A generation step failed.
    """


def _sampling_message(sampling) -> pb.SamplingParams:
    """
    Convert sampling parameters to their wire form.

    Parameters
    ----------
    sampling : inference.runtime.SamplingParams
        The parameters.

    Returns
    -------
    pissm.SamplingParams
        The message.
    """
    return pb.SamplingParams(
        temperature=sampling.temperature,
        top_k=sampling.top_k,
        top_p=sampling.top_p,
        min_p=sampling.min_p,
        repetition_penalty=sampling.repetition_penalty,
        seed=sampling.seed,
    )


def run_generation(service, request, context):
    """
    Run one generation and yield its events.

    Parameters
    ----------
    service : worker.service.WorkerService
        The worker that serves the request.
    request : pissm.GenerateRequest
        The generation to run.
    context : grpc.ServicerContext
        The call context. A cancelled call stops the generation.

    Yields
    ------
    pissm.GenerateEvent
        Token events in order, then one final event with done set.
    """
    model = service.ready_model(request.model_name, context)
    shard = model.shard
    if not shard.is_first:
        context.abort(
            grpc.StatusCode.INVALID_ARGUMENT, "Generate must go to the first worker"
        )
    if not request.prompt_ids or request.max_new_tokens < 1:
        context.abort(
            grpc.StatusCode.INVALID_ARGUMENT,
            "need a prompt and a positive max_new_tokens",
        )
    sampling = service.sampling_from(request.sampling, context)
    if sampling.temperature > 0 and sampling.seed == 0:
        sampling.seed = secrets.randbits(62) | 1
    if not shard.is_last and not request.callback_address:
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, "callback_address is required")

    session_id = request.session_id or uuid.uuid4().hex
    deadline = request.deadline_unix_ms / 1000 if request.deadline_unix_ms else None
    stops = set(request.stop_token_ids)
    max_k = 0
    if sampling.repetition_penalty == 1.0:
        max_k = max(0, min(request.speculate_k, MAX_DRAFT))
    context_limit = min(request.max_context or model.max_context, model.max_context)
    # The last sampled token is never fed back, so n prompt tokens leave room for
    # context_limit - n + 1 generated ones.
    max_new = min(request.max_new_tokens, context_limit - len(request.prompt_ids) + 1)
    if max_new < 1:
        context.abort(
            grpc.StatusCode.INVALID_ARGUMENT,
            f"prompt of {len(request.prompt_ids)} tokens exceeds the context limit {context_limit}",
        )
    drafter = NGramDrafter(list(request.prompt_ids)) if max_k else None

    state = {"latencies": [], "memory": []}
    emitted = 0
    drafted_total = 0
    accepted_total = 0
    k = max_k
    misses = 0
    cooldown = 0
    prompt = np.asarray(request.prompt_ids, dtype=np.int32)
    pending = prompt
    kind = pb.STEP_PREFILL
    commit_keep = 0
    error = ""
    # Tokens the session's state holds once the pending rollback is applied.
    fed = list(prompt)
    reuse = None
    reused_tokens = 0
    if request.prefix_cache:
        reuse = service.find_prefix(model, prompt)
    finished_cleanly = False
    try:
        while emitted < max_new:
            if not context.is_active():
                return
            if deadline is not None and time.time() > deadline:
                raise _Failure("generation exceeded its time budget")
            drafts = []
            if kind == pb.STEP_DECODE and drafter is not None and cooldown <= 0:
                room = min(
                    max_new - emitted - 1,
                    context_limit - len(request.prompt_ids) - emitted,
                )
                drafts = drafter.propose(min(k, room))
            chunk = pending
            if drafts:
                chunk = np.concatenate([pending, np.asarray(drafts, dtype=np.int32)])
            reuse_key, reuse_len = "", 0
            if kind == pb.STEP_PREFILL and reuse is not None:
                reuse_key, reuse_len = reuse
                chunk = chunk[reuse_len:]
            try:
                sampled = _step(
                    service,
                    model,
                    session_id,
                    kind,
                    chunk,
                    sampling,
                    n_sample=1 + len(drafts),
                    capture=bool(drafts),
                    commit_keep=commit_keep,
                    max_context=request.max_context,
                    callback_address=request.callback_address,
                    deadline_ms=request.deadline_unix_ms,
                    state=state,
                    context=context,
                    reuse_key=reuse_key,
                    reuse_len=reuse_len,
                )
            except _Failure as err:
                if not reuse_key or SNAPSHOT_MISS not in str(err):
                    raise
                # Another worker lost the saved state. Start over without it.
                service.drop_snapshot(model, reuse_key)
                reuse = None
                session_id = uuid.uuid4().hex
                continue
            reused_tokens += reuse_len
            if len(sampled) != 1 + len(drafts):
                raise _Failure("pipeline returned the wrong number of tokens")
            accepted = accepted_prefix(drafts, sampled)
            if kind == pb.STEP_DECODE:
                if drafts and accepted < len(drafts):
                    fed.extend([int(pending[0])] + drafts[:accepted])
                else:
                    fed.extend(int(t) for t in chunk)
            if drafts:
                drafted_total += len(drafts)
                accepted_total += accepted
                misses = 0 if accepted else misses + 1
                if accepted == len(drafts):
                    k = min(max_k, k + 1)
                elif misses >= MISS_LIMIT:
                    cooldown, misses = COOLDOWN_TOKENS, 0
                commit_keep = accepted + 1 if accepted < len(drafts) else 0
            else:
                commit_keep = 0
            out = []
            finished = False
            for token in sampled[: accepted + 1]:
                if token in stops:
                    finished = True
                    break
                out.append(int(token))
                if emitted + len(out) >= max_new:
                    finished = True
                    break
            if out:
                emitted += len(out)
                yield pb.GenerateEvent(
                    tokens=out,
                    node_latencies_ms=state["latencies"],
                    node_peak_memory_mb=state["memory"],
                )
            if finished:
                finished_cleanly = True
                break
            if drafter is not None:
                drafter.extend(out)
                cooldown -= len(out)
            pending = np.asarray([sampled[accepted]], dtype=np.int32)
            kind = pb.STEP_DECODE
    except _Failure as err:
        error = str(err)
    except grpc.RpcError as err:
        error = f"{err.code().name}: {err.details()}"
    except Exception as err:
        if not context.is_active():
            return
        if context.code() not in (None, grpc.StatusCode.OK):
            raise  # A step aborted the call with its own status, which the client should see.
        logger.warning("generation failed: %s", err)
        error = str(err) or type(err).__name__
    finally:
        keep = {}
        if finished_cleanly and not error and request.prefix_cache:
            consumed = np.asarray(fed, dtype=np.int32)
            keep = {
                "snapshot_key": hashlib.sha256(consumed.tobytes()).hexdigest()[:32],
                "snapshot_tokens": len(consumed),
                "commit_keep": commit_keep,
                "tokens": consumed,
            }
        service.end_chain(model, session_id, **keep)
    yield pb.GenerateEvent(
        done=True,
        error_message=error,
        drafted=drafted_total,
        accepted=accepted_total,
        reused_tokens=reused_tokens,
        node_latencies_ms=state["latencies"],
        node_peak_memory_mb=state["memory"],
    )


def _step(
    service,
    model,
    session_id,
    kind,
    chunk,
    sampling,
    n_sample,
    capture,
    commit_keep,
    max_context,
    callback_address,
    deadline_ms,
    state,
    context,
    reuse_key="",
    reuse_len=0,
):
    """
    Run one pipeline step and return the sampled tokens.

    Parameters
    ----------
    service : worker.service.WorkerService
        The worker.
    model : worker.state.Model
        The loaded model.
    session_id : str
        Session of the generation.
    kind : int
        pb.STEP_PREFILL or pb.STEP_DECODE.
    chunk : numpy.ndarray
        Token ids to run.
    sampling : inference.runtime.SamplingParams
        Sampling settings.
    n_sample : int
        Trailing positions to sample.
    capture : bool
        Keep per-token state for rollback.
    commit_keep : int
        Tokens of the previous captured step to keep.
    max_context : int
        Context bound for a new session.
    callback_address : str
        Where the last worker reports, for a multi-worker model.
    deadline_ms : int
        Absolute deadline in Unix milliseconds, zero for none.
    state : dict
        Receives the latest per-node latencies and memory.
    context : grpc.ServicerContext
        Call context, polled for cancellation.
    reuse_key : str
        Saved state a new session starts from, empty for an empty session.
    reuse_len : int
        Tokens the saved state covers. The chunk then excludes them.

    Returns
    -------
    list[int]
        Sampled tokens, oldest first.

    Raises
    ------
    _Failure
        If the step fails.
    """
    single = model.shard.is_last
    request_id = uuid.uuid4().hex
    parts = [chunk]
    if kind == pb.STEP_PREFILL and not single and len(chunk) > PREFILL_CHUNK:
        # Later stages start on the first chunk while this one works on the next.
        parts = [
            chunk[i : i + PREFILL_CHUNK] for i in range(0, len(chunk), PREFILL_CHUNK)
        ]
    if not single:
        service.results.create_slot(request_id)
    reply = None
    for i, part in enumerate(parts):
        final = i == len(parts) - 1
        message = pb.RunShardRequest(
            model_name=model.name,
            session_id=session_id,
            request_id=request_id,
            kind=kind if i == 0 else pb.STEP_EXTEND,
            input=tensors.encode(part, tensors.WIRE_I32),
            sampling=_sampling_message(sampling),
            orchestrator_callback_address="" if single else callback_address,
            deadline_unix_ms=deadline_ms,
            max_context=max_context,
            n_sample=n_sample if final else 0,
            capture=capture,
            commit_keep=commit_keep,
            more=not final,
            reuse_key=reuse_key if i == 0 else "",
            reuse_len=reuse_len if i == 0 else 0,
        )
        try:
            reply = service.RunShard(message, context)
        except Exception:
            service.results.discard(request_id)
            raise
        if not reply.accepted:
            service.results.discard(request_id)
            raise _Failure(reply.error_message or "step rejected")
    if single:
        result = reply.result
    else:

        def alive() -> None:
            if not context.is_active():
                raise _Failure("cancelled")

        try:
            result = service.results.wait(
                request_id, STEP_TIMEOUT_S, poll=alive, poll_s=POLL_S
            )
        except TimeoutError as err:
            raise _Failure(
                f"no result from the pipeline within {STEP_TIMEOUT_S:.0f}s"
            ) from err
    if not result.ok:
        raise _Failure(result.error_message or "pipeline step failed")
    state["latencies"] = list(result.node_latencies_ms)
    state["memory"] = list(result.node_peak_memory_mb)
    return [int(t) for t in result.tokens]

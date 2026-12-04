"""
Generation requests: validating and tokenizing prompts, running generations with recovery,
and admission control.
"""

import json
import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import replace

import grpc
from fastapi import HTTPException

from inference.runtime import SamplingParams
from orchestrator.api.models import ModelManager
from orchestrator.api.schemas import InferSubmission
from orchestrator.api.settings import HttpSettings
from orchestrator.api.text_stream import TextStream
from orchestrator.api.views import ModelState
from orchestrator.pipeline import GenerationParams, PipelineError

logger = logging.getLogger(__name__)


class GenerationService:
    """
    Runs generations for the HTTP routes.

    Parameters
    ----------
    models : ModelManager
        Loads models and recovers from lost workers.
    model_registry : ModelRegistry
        Registered model manifests.
    cfg : HttpSettings
        Limits.
    metrics : Metrics
        Metrics registry.
    """

    def __init__(
        self, models: ModelManager, model_registry, cfg: HttpSettings, metrics
    ) -> None:
        self._models = models
        self._model_registry = model_registry
        self._cfg = cfg
        self._metrics = metrics
        self._slots = threading.BoundedSemaphore(max(1, cfg.max_concurrent_generations))

    @property
    def slots(self) -> threading.BoundedSemaphore:
        """
        The semaphore that bounds concurrent generations.
        """
        return self._slots

    def release_slot(self) -> None:
        """
        Give a generation slot back.
        """
        self._slots.release()

    def prepare(self, submission: InferSubmission):
        """
        Resolve the model, tokenize the prompt and build generation settings.

        Parameters
        ----------
        submission : InferSubmission
            The request.

        Returns
        -------
        tuple
            The ready state, prompt ids and GenerationParams.

        Raises
        ------
        HTTPException
            404 for an unknown model, 413 or 422 for an invalid prompt.
        """
        manifest = self._model_registry.get(submission.model_name)
        if manifest is None:
            raise HTTPException(
                status_code=404, detail=f"Model '{submission.model_name}' not found"
            )
        if len(submission.input) > self._cfg.max_prompt_chars:
            raise HTTPException(status_code=413, detail="prompt is too long")
        state = self._models.get_ready_state(manifest)
        info = state.info
        ids = info.tokenizer.encode(submission.input).ids
        if not ids:
            raise HTTPException(status_code=422, detail="prompt produced no tokens")
        room = state.plan.max_context - len(ids)
        if room < 1:
            raise HTTPException(
                status_code=413,
                detail=f"prompt of {len(ids)} tokens leaves no room within the "
                f"{state.plan.max_context}-token context",
            )
        params = GenerationParams(
            max_new_tokens=min(
                submission.max_new_tokens, self._cfg.max_new_tokens, room
            ),
            sampling=SamplingParams(
                temperature=submission.temperature,
                top_k=submission.top_k,
                top_p=submission.top_p,
                min_p=submission.min_p,
                repetition_penalty=submission.repetition_penalty,
                seed=submission.seed,
            ),
            stop_token_ids=tuple(info.spec.eos_token_ids),
            speculate_k=submission.speculate_k,
            prefix_cache=submission.prefix_cache,
        )
        return state, ids, params

    def run(
        self, state: ModelState, ids: list, params: GenerationParams, stops: list
    ) -> Iterator:
        """
        Run one generation, yielding text pieces and a final summary.

        Parameters
        ----------
        state : ModelState
            The ready model.
        ids : list[int]
            Prompt token ids.
        params : GenerationParams
            Generation settings.
        stops : list[str]
            Stop strings.

        Yields
        ------
        tuple
            ("text", str) for each piece, then ("done", dict).
        """
        stream = TextStream(state.info.tokenizer, stops)
        started = time.monotonic()
        ttft_ms = None
        steps = []
        finish = "length"
        stop_string_hit = False
        generated: list = []
        recoveries = 0
        finished = False
        while not finished:
            attempt = replace(
                params, max_new_tokens=params.max_new_tokens - len(generated)
            )
            gen = state.runner.generate_stream(ids + generated, attempt)
            try:
                for step in gen:
                    if ttft_ms is None:
                        ttft_ms = (time.monotonic() - started) * 1000.0
                    steps.append(step)
                    generated.append(step.token_id)
                    piece, stopped = stream.push(step.token_id)
                    if piece:
                        yield "text", piece
                    if stopped:
                        stop_string_hit = True
                        finish = "stop"
                        break
                else:
                    if len(generated) < params.max_new_tokens:
                        finish = "stop"
                finished = True
            except (PipelineError, TimeoutError, grpc.RpcError):
                recovered = (
                    self._models.recover(state)
                    if recoveries < self._cfg.max_recoveries
                    else None
                )
                if recovered is None:
                    raise
                recoveries += 1
                state = recovered
            finally:
                gen.close()
        if not stop_string_hit:
            tail = stream.flush()
            if tail:
                yield "text", tail
        latency_ms = (time.monotonic() - started) * 1000.0
        decode = steps[1:] if len(steps) > 1 else steps
        nodes = len(state.plan.assignments)
        node_ms = (
            [
                sum(s.node_latencies_ms[i] for s in decode) / len(decode)
                for i in range(nodes)
            ]
            if decode and all(len(s.node_latencies_ms) == nodes for s in decode)
            else []
        )
        self._metrics.inc("pissm_generated_tokens_total", len(steps))
        self._metrics.observe("pissm_generation_seconds", latency_ms / 1000.0)
        if ttft_ms is not None:
            self._metrics.observe("pissm_time_to_first_token_seconds", ttft_ms / 1000.0)
        yield "done", {
            "output": stream.text,
            "latency_ms": latency_ms,
            "ttft_ms": ttft_ms or 0.0,
            "node_latencies_ms": node_ms,
            "peak_memory_mb": list(steps[-1].node_peak_memory_mb) if steps else [],
            "num_nodes": nodes,
            "num_tokens": len(steps),
            "prompt_tokens": len(ids),
            "finish_reason": finish,
        }

    def acquire_slot(self) -> None:
        """
        Take a generation slot or reject the request.

        Raises
        ------
        HTTPException
            429 if every slot is busy.
        """
        if not self._slots.acquire(blocking=False):
            self._metrics.inc("pissm_http_rejected_total", reason="busy")
            raise HTTPException(
                status_code=429,
                detail="too many concurrent generations",
                headers={"Retry-After": "1"},
            )

    def error_status(self, err: Exception) -> HTTPException:
        """
        Map a pipeline failure to an HTTP error.

        Parameters
        ----------
        err : Exception
            The failure.

        Returns
        -------
        HTTPException
            502 for pipeline failures, 504 for timeouts.
        """
        self._metrics.inc("pissm_generation_errors_total")
        code = 504 if isinstance(err, TimeoutError) else 502
        return HTTPException(status_code=code, detail=str(err))

    def run_inference(self, submission: InferSubmission) -> dict:
        """
        Run a buffered generation.

        Parameters
        ----------
        submission : InferSubmission
            The request.

        Returns
        -------
        dict
            The result body.
        """
        state, ids, params = self.prepare(submission)
        self.acquire_slot()
        self._metrics.inc("pissm_requests_total", mode="buffered")
        try:
            result = None
            for kind, payload in self.run(state, ids, params, submission.stop):
                if kind == "done":
                    result = payload
            return result
        except (PipelineError, TimeoutError, grpc.RpcError) as err:
            raise self.error_status(err) from err
        finally:
            self._slots.release()

    def stream_inference(self, state, ids, params, stops) -> Iterator[str]:
        """
        Yield NDJSON lines for a streaming generation.

        The caller already holds a generation slot, which this releases.

        Parameters
        ----------
        state : ModelState
            The ready model.
        ids : list[int]
            Prompt ids.
        params : GenerationParams
            Generation settings.
        stops : list[str]
            Stop strings.

        Yields
        ------
        str
            One JSON line per piece of text, then a final line.
        """
        try:
            for kind, payload in self.run(state, ids, params, stops):
                if kind == "text":
                    yield json.dumps({"token": payload, "done": False}) + "\n"
                else:
                    yield json.dumps({"done": True, **payload}) + "\n"
        except (PipelineError, TimeoutError, grpc.RpcError) as err:
            self._metrics.inc("pissm_generation_errors_total")
            yield json.dumps({"done": True, "error": str(err)}) + "\n"
        finally:
            self._slots.release()

    def acquire_counted(self) -> None:
        """
        Take a generation slot and count the request.
        """
        self.acquire_slot()
        self._metrics.inc("pissm_requests_total", mode="openai")

"""
OpenAI-compatible endpoints: /v1/models, /v1/completions and /v1/chat/completions.

Lets existing OpenAI client libraries and chat front ends talk to a PiSSM
cluster. Chat requests are turned into prompts with the model's own chat
template. Responses follow the OpenAI shapes, including server-sent
events for streaming and the error envelope. Only a single choice per
request (n = 1) is supported, and logprobs and the OpenAI presence and
frequency penalties are accepted but not applied.
"""

import json
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import grpc
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from inference.runtime import SamplingParams
from orchestrator.chat import ChatError, normalise_messages, render_chat
from orchestrator.pipeline import GenerationParams, PipelineError


@dataclass
class OpenAIContext:
    """
    The pieces of the HTTP app that the OpenAI routes build on.

    Parameters
    ----------
    model_registry : ModelRegistry
        Registered manifests.
    get_ready_state : callable
        Returns a loaded model's state for a manifest, loading it first
        if needed.
    run : callable
        Runs one generation and yields ("text", str) pieces then
        ("done", dict).
    acquire_slot : callable
        Takes a generation slot or raises HTTP 429.
    release_slot : callable
        Returns a generation slot.
    max_new_tokens : int
        Upper bound on tokens per request.
    max_prompt_chars : int
        Longest accepted prompt.
    on_error : callable
        Called with a pipeline failure to count it.
    """

    model_registry: object
    get_ready_state: Callable
    run: Callable
    acquire_slot: Callable
    release_slot: Callable
    max_new_tokens: int
    max_prompt_chars: int
    on_error: Callable


class _Request(BaseModel):
    """
    Fields shared by completion and chat requests.
    """

    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1, max_length=128)
    max_tokens: int = Field(16, ge=1, le=65536)
    temperature: float = Field(1.0, ge=0.0, le=10.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    top_k: int = Field(0, ge=0, le=100000)
    min_p: float = Field(0.0, ge=0.0, lt=1.0)
    repetition_penalty: float = Field(1.0, gt=0.0, le=10.0)
    seed: int | None = Field(None, ge=0, lt=2**62)
    stop: str | list[str] | None = None
    stream: bool = False
    n: int = Field(1, ge=1)
    speculate_k: int = Field(4, ge=0, le=8)
    prefix_cache: bool = True


class CompletionRequest(_Request):
    """
    Request body of POST /v1/completions.
    """

    prompt: str | list[str]


class ChatRequest(_Request):
    """
    Request body of POST /v1/chat/completions.
    """

    messages: list[dict] = Field(min_length=1, max_length=256)
    max_tokens: int = Field(256, ge=1, le=65536)


def _error(
    status: int, message: str, kind: str = "invalid_request_error"
) -> JSONResponse:
    """
    A response in the OpenAI error envelope.

    Parameters
    ----------
    status : int
        HTTP status.
    message : str
        Error text.
    kind : str
        OpenAI error type.

    Returns
    -------
    JSONResponse
        The response.
    """
    body = {"error": {"message": message, "type": kind, "param": None, "code": None}}
    return JSONResponse(body, status_code=status)


def _stops(stop) -> list[str]:
    """
    Normalise the stop parameter to a list.

    Parameters
    ----------
    stop : str or list[str] or None
        The request's stop value.

    Returns
    -------
    list[str]
        Up to eight non-empty stop strings.

    Raises
    ------
    HTTPException
        If more than eight are given.
    """
    items = [stop] if isinstance(stop, str) else list(stop or [])
    items = [s for s in items if s]
    if len(items) > 8:
        raise HTTPException(
            status_code=400, detail="at most 8 stop strings are supported"
        )
    return items


def register_openai(app: FastAPI, ctx: OpenAIContext) -> None:
    """
    Add the OpenAI-compatible routes to an app.

    Parameters
    ----------
    app : FastAPI
        The orchestrator app.
    ctx : OpenAIContext
        Hooks into the app's model and generation machinery.
    """
    router = APIRouter(prefix="/v1")

    def prepare(req: _Request, build_prompt) -> tuple:
        """
        Resolve the model, build the prompt ids and the generation settings.

        Parameters
        ----------
        req : _Request
            The request.
        build_prompt : callable
            Takes the model info and returns the prompt token ids.

        Returns
        -------
        tuple
            The ready state, prompt ids, GenerationParams and stops.

        Raises
        ------
        HTTPException
            For an unknown model, unsupported options or a bad prompt.
        """
        if req.n != 1:
            raise HTTPException(status_code=400, detail="only n = 1 is supported")
        manifest = ctx.model_registry.get(req.model)
        if manifest is None:
            raise HTTPException(
                status_code=404, detail=f"The model '{req.model}' does not exist"
            )
        state = ctx.get_ready_state(manifest)
        try:
            ids = build_prompt(state.info)
        except ChatError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        if not ids:
            raise HTTPException(status_code=400, detail="the prompt produced no tokens")
        room = state.plan.max_context - len(ids)
        if room < 1:
            raise HTTPException(
                status_code=400,
                detail=f"the prompt has {len(ids)} tokens, which leaves no room within the "
                f"{state.plan.max_context}-token context",
            )
        params = GenerationParams(
            max_new_tokens=min(req.max_tokens, ctx.max_new_tokens, room),
            sampling=SamplingParams(
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                min_p=req.min_p,
                repetition_penalty=req.repetition_penalty,
                seed=req.seed or 0,
            ),
            stop_token_ids=tuple(state.info.spec.eos_token_ids),
            speculate_k=req.speculate_k,
            prefix_cache=req.prefix_cache,
        )
        return state, ids, params, _stops(req.stop)

    def completion_ids(req: CompletionRequest):
        """
        A function building prompt ids for a completion request.

        Parameters
        ----------
        req : CompletionRequest
            The request.

        Returns
        -------
        callable
            Takes the model info and returns token ids.
        """
        prompt = req.prompt
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise HTTPException(
                    status_code=400, detail="exactly one prompt is supported"
                )
            prompt = prompt[0]
        if len(prompt) > ctx.max_prompt_chars:
            raise HTTPException(status_code=413, detail="the prompt is too long")
        return lambda info: info.tokenizer.encode(prompt).ids

    def chat_ids(req: ChatRequest):
        """
        A function building prompt ids for a chat request.

        Parameters
        ----------
        req : ChatRequest
            The request.

        Returns
        -------
        callable
            Takes the model info and returns token ids.
        """
        messages = normalise_messages(req.messages)
        if sum(len(m["content"]) for m in messages) > ctx.max_prompt_chars:
            raise HTTPException(status_code=413, detail="the conversation is too long")

        def build(info):
            if not info.chat_template:
                raise ChatError("this model has no chat template, use /v1/completions")
            text = render_chat(info.chat_template, messages, info.tokenizer_config)
            return info.tokenizer.encode(text, add_special_tokens=False).ids

        return build

    def run_buffered(state, ids, params, stops) -> dict:
        """
        Run a generation to completion.

        Parameters
        ----------
        state : _ModelState
            The ready model.
        ids : list[int]
            Prompt ids.
        params : GenerationParams
            Generation settings.
        stops : list[str]
            Stop strings.

        Returns
        -------
        dict
            The final summary from the generation.
        """
        ctx.acquire_slot()
        try:
            summary = None
            for kind, payload in ctx.run(state, ids, params, stops):
                if kind == "done":
                    summary = payload
            return summary
        finally:
            ctx.release_slot()

    def usage(summary: dict) -> dict:
        """
        The OpenAI usage block for a finished generation.

        Parameters
        ----------
        summary : dict
            The generation summary.

        Returns
        -------
        dict
            prompt_tokens, completion_tokens and total_tokens.
        """
        return {
            "prompt_tokens": summary["prompt_tokens"],
            "completion_tokens": summary["num_tokens"],
            "total_tokens": summary["prompt_tokens"] + summary["num_tokens"],
        }

    def sse(chunks: Iterator[dict]) -> Iterator[str]:
        """
        Format chunks as server-sent events and end with [DONE].

        Parameters
        ----------
        chunks : Iterator[dict]
            Chunk bodies.

        Yields
        ------
        str
            Event lines.
        """
        try:
            for chunk in chunks:
                yield f"data: {json.dumps(chunk)}\n\n"
        except (PipelineError, TimeoutError, grpc.RpcError) as err:
            ctx.on_error(err)
            error = {
                "error": {"message": str(err), "type": "server_error", "param": None}
            }
            yield f"data: {json.dumps(error)}\n\n"
        yield "data: [DONE]\n\n"

    def stream_chunks(
        state, ids, params, stops, header: dict, make_delta
    ) -> Iterator[dict]:
        """
        Turn a generation into OpenAI stream chunks.

        The generation slot taken by the caller is released when the
        stream ends.

        Parameters
        ----------
        state : _ModelState
            The ready model.
        ids : list[int]
            Prompt ids.
        params : GenerationParams
            Generation settings.
        stops : list[str]
            Stop strings.
        header : dict
            Fields common to every chunk.
        make_delta : callable
            Builds a choice from text and finish reason.

        Yields
        ------
        dict
            Chunk bodies.
        """
        try:
            first = make_delta(None, None, first=True)
            if first is not None:
                yield {**header, "choices": [first]}
            for kind, payload in ctx.run(state, ids, params, stops):
                if kind == "text":
                    yield {**header, "choices": [make_delta(payload, None)]}
                else:
                    yield {
                        **header,
                        "choices": [make_delta("", payload["finish_reason"])],
                        "usage": usage(payload),
                    }
        finally:
            ctx.release_slot()

    @router.get("/models")
    def list_models() -> dict:
        """
        List registered models in the OpenAI format.
        """
        data = [
            {"id": m.name, "object": "model", "created": 0, "owned_by": "pissm"}
            for m in ctx.model_registry.list_models()
        ]
        return {"object": "list", "data": data}

    async def handle(req, build_ids_factory, shape: str):
        """
        Serve a completion or chat request.

        Parameters
        ----------
        req : _Request
            The request.
        build_ids_factory : callable
            Takes the request and returns a function from model info to
            prompt ids.
        shape : str
            "completion" or "chat".

        Returns
        -------
        fastapi.Response
            A JSON body or an event stream.
        """
        created = int(time.time())
        ident = ("chatcmpl-" if shape == "chat" else "cmpl-") + uuid.uuid4().hex
        try:
            build = build_ids_factory(req)
            state, ids, params, stops = await run_in_threadpool(prepare, req, build)
            object_name = {
                "chat": "chat.completion.chunk" if req.stream else "chat.completion",
                "completion": "text_completion",
            }[shape]
            header = {
                "id": ident,
                "object": object_name,
                "created": created,
                "model": req.model,
            }

            if shape == "chat":

                def make_delta(text, finish, first=False):
                    if first:
                        return {
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }
                    delta = {"content": text} if text else {}
                    return {"index": 0, "delta": delta, "finish_reason": finish}

            else:

                def make_delta(text, finish, first=False):
                    if first:
                        return None
                    return {
                        "index": 0,
                        "text": text,
                        "logprobs": None,
                        "finish_reason": finish,
                    }

            if req.stream:
                ctx.acquire_slot()
                return StreamingResponse(
                    sse(stream_chunks(state, ids, params, stops, header, make_delta)),
                    media_type="text/event-stream",
                )
            summary = await run_in_threadpool(run_buffered, state, ids, params, stops)
        except ChatError as err:
            return _error(400, str(err))
        except HTTPException as err:
            kind = "server_error" if err.status_code >= 500 else "invalid_request_error"
            return _error(err.status_code, str(err.detail), kind)
        except (PipelineError, TimeoutError, grpc.RpcError) as err:
            ctx.on_error(err)
            return _error(
                504 if isinstance(err, TimeoutError) else 502, str(err), "server_error"
            )

        if shape == "chat":
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": summary["output"]},
                "finish_reason": summary["finish_reason"],
            }
        else:
            choice = {
                "index": 0,
                "text": summary["output"],
                "logprobs": None,
                "finish_reason": summary["finish_reason"],
            }
        return {**header, "choices": [choice], "usage": usage(summary)}

    @router.post("/completions")
    async def completions(req: CompletionRequest):
        """
        Text completion, as in the OpenAI API.
        """
        return await handle(req, completion_ids, "completion")

    @router.post("/chat/completions")
    async def chat_completions(req: ChatRequest):
        """
        Chat completion using the model's chat template.
        """
        return await handle(req, chat_ids, "chat")

    app.include_router(router)

"""
Tests for the OpenAI-compatible endpoints.

Run over a real in-process orchestrator and worker. Covers the response
shapes of completions and chat completions, server-sent events, stop
strings, chat templates, error envelopes, authentication and limits.
"""

import json
import shutil
import time
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import HttpSettings
from tests.helpers import Cluster


def start(path, settings=None, name="tiny"):
    """
    Start a cluster, register a model and wait until it is loaded.

    Parameters
    ----------
    path : pathlib.Path
        Checkpoint directory.
    settings : HttpSettings or None
        HTTP settings.
    name : str
        Model name.

    Returns
    -------
    tuple[Cluster, TestClient]
        The cluster and an entered client.
    """
    cluster = Cluster(n_workers=1, http_settings=settings)
    client = TestClient(cluster.app)
    client.__enter__()
    manifest = f"name: {name}\ncheckpoint: {path}\nmax_context: 256\n"
    created = client.post("/models", json={"manifest_yaml": manifest})
    assert created.status_code == 201
    client.post(f"/models/{name}/load")
    deadline = time.time() + 60
    while (
        client.get(f"/models/{name}/status").json()["status"] == "loading"
        and time.time() < deadline
    ):
        time.sleep(0.05)
    assert client.get(f"/models/{name}/status").json()["status"] == "ready"
    return cluster, client


def stop(cluster, client):
    """
    Shut the client and cluster down.

    Parameters
    ----------
    cluster : Cluster
        The cluster.
    client : TestClient
        The client.
    """
    client.__exit__(None, None, None)
    cluster.close()


@pytest.fixture
def api(mamba_dir):
    """
    A client with the tiny model loaded.
    """
    cluster, client = start(mamba_dir)
    yield client
    stop(cluster, client)


def events(response):
    """
    Parse a server-sent event stream.

    Parameters
    ----------
    response : httpx.Response
        A streamed response.

    Returns
    -------
    list
        Decoded JSON payloads, with the string "[DONE]" for the terminator.
    """
    out = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            data = line[6:]
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


class TestModels:
    """
    GET /v1/models.
    """

    def test_lists_registered_models(self, api):
        """
        The list uses the OpenAI envelope.
        """
        body = api.get("/v1/models").json()

        assert body["object"] == "list"
        assert body["data"][0]["id"] == "tiny" and body["data"][0]["object"] == "model"


class TestCompletions:
    """
    POST /v1/completions.
    """

    req: ClassVar[dict] = {
        "model": "tiny",
        "prompt": "hello",
        "max_tokens": 8,
        "temperature": 0,
    }

    def test_response_shape_and_usage(self, api):
        """
        A buffered completion has the OpenAI fields and correct token counts.
        """
        body = api.post("/v1/completions", json=self.req).json()

        assert body["object"] == "text_completion" and body["id"].startswith("cmpl-")
        assert body["model"] == "tiny" and isinstance(body["created"], int)
        choice = body["choices"][0]
        assert choice["index"] == 0 and choice["finish_reason"] in ("length", "stop")
        assert body["usage"]["prompt_tokens"] == 5
        assert body["usage"]["total_tokens"] == 5 + body["usage"]["completion_tokens"]

    def test_stream_matches_buffered(self, api):
        """
        Streamed text equals the buffered text and ends with [DONE].
        """
        buffered = api.post("/v1/completions", json=self.req).json()["choices"][0][
            "text"
        ]
        with api.stream(
            "POST", "/v1/completions", json={**self.req, "stream": True}
        ) as resp:
            assert resp.headers["content-type"].startswith("text/event-stream")
            chunks = events(resp)

        assert chunks[-1] == "[DONE]"
        text = "".join(c["choices"][0]["text"] for c in chunks[:-1])
        assert text == buffered
        assert chunks[-2]["choices"][0]["finish_reason"] in ("length", "stop")

    def test_seeded_sampling_repeats(self, api):
        """
        A seeded request at non-zero temperature is repeatable.
        """
        req: ClassVar[dict] = {**self.req, "temperature": 1.0, "seed": 9}

        a = api.post("/v1/completions", json=req).json()["choices"][0]["text"]
        b = api.post("/v1/completions", json=req).json()["choices"][0]["text"]

        assert a == b

    def test_stop_string(self, api):
        """
        A stop string ends the text and is excluded.
        """
        req: ClassVar[dict] = {**self.req, "max_tokens": 60}
        full = api.post("/v1/completions", json=req).json()["choices"][0]["text"]
        spots = [
            i
            for i in range(3, len(full) - 1)
            if full[i : i + 2].isascii() and full[i : i + 2].isalnum()
        ]
        if not spots:
            pytest.skip(
                "random model produced no two printable ASCII characters in a row"
            )
        marker = full[spots[0] : spots[0] + 2]

        out = api.post("/v1/completions", json={**req, "stop": marker}).json()[
            "choices"
        ][0]

        assert out["finish_reason"] == "stop" and marker not in out["text"]

    def test_unknown_model_uses_the_error_envelope(self, api):
        """
        Errors follow the OpenAI shape.
        """
        resp = api.post("/v1/completions", json={**self.req, "model": "ghost"})

        assert resp.status_code == 404
        assert (
            resp.json()["error"]["type"] == "invalid_request_error"
            and "ghost" in resp.json()["error"]["message"]
        )

    @pytest.mark.parametrize(
        "extra",
        [{"n": 2}, {"prompt": ["a", "b"]}, {"stop": ["a"] * 9}],
    )
    def test_unsupported_options_are_400(self, api, extra):
        """
        Options the server does not support are refused clearly.

        Parameters
        ----------
        extra : dict
            Request overrides.
        """
        resp = api.post("/v1/completions", json={**self.req, **extra})

        assert resp.status_code == 400 and "error" in resp.json()

    def test_unknown_openai_fields_are_ignored(self, api):
        """
        Fields this server does not implement do not cause errors.
        """
        resp = api.post(
            "/v1/completions",
            json={
                **self.req,
                "presence_penalty": 0.5,
                "frequency_penalty": 0.2,
                "logprobs": 3,
                "user": "u",
            },
        )

        assert resp.status_code == 200

    def test_prompt_beyond_context(self, api):
        """
        A prompt that fills the context is refused.
        """
        resp = api.post("/v1/completions", json={**self.req, "prompt": "a" * 300})

        assert resp.status_code == 400 and "context" in resp.json()["error"]["message"]

    def test_invalid_parameters_are_422(self, api):
        """
        Out-of-range numbers are rejected by validation.
        """
        assert (
            api.post(
                "/v1/completions", json={**self.req, "temperature": -1}
            ).status_code
            == 422
        )
        assert (
            api.post("/v1/completions", json={**self.req, "max_tokens": 0}).status_code
            == 422
        )


class TestChat:
    """
    POST /v1/chat/completions.
    """

    req: ClassVar[dict] = {
        "model": "tiny",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ],
        "max_tokens": 8,
        "temperature": 0,
    }

    def test_response_shape(self, api):
        """
        A chat completion carries an assistant message.
        """
        body = api.post("/v1/chat/completions", json=self.req).json()

        assert body["object"] == "chat.completion" and body["id"].startswith(
            "chatcmpl-"
        )
        message = body["choices"][0]["message"]
        assert message["role"] == "assistant" and isinstance(message["content"], str)

    def test_prompt_comes_from_the_chat_template(self, api):
        """
        The prompt token count matches the rendered template, not the raw messages.
        """
        body = api.post("/v1/chat/completions", json=self.req).json()
        rendered = "<|system|>be brief\n<|user|>hi\n<|assistant|>"

        assert body["usage"]["prompt_tokens"] == len(rendered.encode())

    def test_stream_starts_with_the_assistant_role(self, api):
        """
        The first chunk announces the role, later ones carry content, the last a finish reason.
        """
        with api.stream(
            "POST", "/v1/chat/completions", json={**self.req, "stream": True}
        ) as resp:
            chunks = events(resp)

        assert chunks[0]["object"] == "chat.completion.chunk"
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        assert chunks[-1] == "[DONE]"
        assert chunks[-2]["choices"][0]["finish_reason"] in ("length", "stop")
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks[:-1])
        buffered = api.post("/v1/chat/completions", json=self.req).json()["choices"][0][
            "message"
        ]["content"]
        assert text == buffered

    @pytest.mark.parametrize(
        "messages",
        [[{"role": "wizard", "content": "x"}], [{"role": "user", "content": 7}]],
    )
    def test_invalid_messages_are_400(self, api, messages):
        """
        Unknown roles and non-text content are refused with an error envelope.

        Parameters
        ----------
        messages : list
            Invalid messages.
        """
        resp = api.post("/v1/chat/completions", json={**self.req, "messages": messages})

        assert resp.status_code == 400 and "error" in resp.json()

    def test_empty_messages_are_422(self, api):
        """
        An empty conversation fails validation.
        """
        assert (
            api.post(
                "/v1/chat/completions", json={**self.req, "messages": []}
            ).status_code
            == 422
        )

    def test_model_without_a_template(self, mamba_dir, tmp_path):
        """
        A model with no chat template answers chat requests with a clear 400.
        """
        bare = tmp_path / "bare"
        shutil.copytree(mamba_dir, bare)
        (bare / "tokenizer_config.json").unlink()
        cluster, client = start(bare, name="bare")
        try:
            resp = client.post(
                "/v1/chat/completions", json={**self.req, "model": "bare"}
            )

            assert (
                resp.status_code == 400
                and "no chat template" in resp.json()["error"]["message"]
            )
            assert (
                client.post(
                    "/v1/completions",
                    json={"model": "bare", "prompt": "hi", "max_tokens": 2},
                ).status_code
                == 200
            )
        finally:
            stop(cluster, client)


class TestOperations:
    """
    Limits and failures.
    """

    def test_busy_server_returns_429(self, mamba_dir):
        """
        With every slot taken, requests get 429 in the OpenAI envelope.
        """
        cluster, client = start(mamba_dir, HttpSettings(max_concurrent_generations=1))
        try:
            cluster.app.state.slots.acquire()
            body = {"model": "tiny", "prompt": "hi", "max_tokens": 2}

            buffered = client.post("/v1/completions", json=body)
            streamed = client.post("/v1/completions", json={**body, "stream": True})
            cluster.app.state.slots.release()

            assert buffered.status_code == 429 and streamed.status_code == 429
            assert "error" in buffered.json()
        finally:
            stop(cluster, client)

    def test_worker_failure_is_a_server_error(self, mamba_dir):
        """
        A pipeline failure is reported as an OpenAI server error.
        """
        cluster, client = start(mamba_dir)
        try:
            cluster.stop_worker(0)
            resp = client.post(
                "/v1/completions",
                json={"model": "tiny", "prompt": "hello", "max_tokens": 4},
            )

            assert (
                resp.status_code in (502, 504)
                and resp.json()["error"]["type"] == "server_error"
            )
        finally:
            stop(cluster, client)

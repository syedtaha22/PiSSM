"""
Tests for the orchestrator's HTTP API.

The API runs over a real in-process cluster (orchestrator and one
worker), so model submission, loading, generation, streaming, limits and
authentication are exercised end to end through the FastAPI test client.
"""

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from orchestrator.api import HttpSettings
from tests.helpers import Cluster


def manifest_yaml(path, name="tiny", **extra):
    """
    Build manifest YAML text for a checkpoint directory.

    Parameters
    ----------
    path : pathlib.Path
        Checkpoint directory.
    name : str
        Model name.
    **extra
        Additional manifest fields.

    Returns
    -------
    str
        YAML text.
    """
    fields = {"name": name, "checkpoint": path, "max_context": 128, **extra}
    return "\n".join(f"{k}: {v}" for k, v in fields.items()) + "\n"


def make_api(settings=None, workers=1):
    """
    Start a cluster and a test client for its app.

    Parameters
    ----------
    settings : HttpSettings or None
        HTTP settings.
    workers : int
        Worker count.

    Returns
    -------
    tuple[Cluster, TestClient]
        The cluster and a client (entered).
    """
    cluster = Cluster(n_workers=workers, http_settings=settings)
    client = TestClient(cluster.app)
    client.__enter__()
    return cluster, client


def stop_api(cluster, client):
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


def load_model(client, path, name="tiny", **extra):
    """
    Register a model and wait for it to load.

    Parameters
    ----------
    client : TestClient
        The API client.
    path : pathlib.Path
        Checkpoint directory.
    name : str
        Model name.
    **extra
        Additional manifest fields.
    """
    resp = client.post(
        "/models", json={"manifest_yaml": manifest_yaml(path, name, **extra)}
    )
    assert resp.status_code == 201, resp.text
    assert client.post(f"/models/{name}/load").status_code == 200
    deadline = time.time() + 60
    while time.time() < deadline:
        status = client.get(f"/models/{name}/status").json()
        if status["status"] != "loading":
            break
        time.sleep(0.05)
    assert status["status"] == "ready", status


@pytest.fixture
def api():
    """
    An open API over one worker.
    """
    cluster, client = make_api()
    yield client
    stop_api(cluster, client)


@pytest.fixture
def loaded_api(mamba_dir):
    """
    An open API with the tiny model loaded.
    """
    cluster, client = make_api()
    load_model(client, mamba_dir)
    yield client
    stop_api(cluster, client)


class TestHealth:
    """
    Probes.
    """

    def test_live_is_always_ok(self, api):
        """
        The liveness probe answers without any worker.
        """
        assert api.get("/health/live").json()["status"] == "ok"

    def test_ready_needs_a_worker(self, api):
        """
        Readiness is 200 with a worker.
        """
        assert api.get("/health/ready").status_code == 200

    def test_not_ready_without_workers(self):
        """
        With no workers readiness is 503.
        """
        cluster, client = make_api(workers=0)
        try:
            assert client.get("/health/ready").status_code == 503
        finally:
            stop_api(cluster, client)

    def test_cluster_health_reports_workers(self, loaded_api):
        """
        The cluster endpoint relays each worker's state.
        """
        body = loaded_api.get("/cluster/health").json()

        assert body[0]["node_id"] == "w0" and body[0]["models"][0]["state"] == "ready"


class TestModels:
    """
    Manifest registration and lifecycle.
    """

    def test_submit_and_list(self, api, mamba_dir):
        """
        A submitted manifest is listed with dimensions read from its config.
        """
        assert (
            api.post(
                "/models", json={"manifest_yaml": manifest_yaml(mamba_dir)}
            ).status_code
            == 201
        )

        models = api.get("/models").json()

        assert models[0]["name"] == "tiny"
        assert (models[0]["arch"], models[0]["layers"], models[0]["hidden_dim"]) == (
            "mamba",
            4,
            64,
        )

    def test_duplicate_name_conflicts(self, api, mamba_dir):
        """
        Registering the same name twice is 409.
        """
        body = {"manifest_yaml": manifest_yaml(mamba_dir)}
        api.post("/models", json=body)

        assert api.post("/models", json=body).status_code == 409

    @pytest.mark.parametrize(
        "text",
        [
            "name: [unclosed",
            "- just\n- a list",
            "name: x\n",
            "name: x\ncheckpoint: y\nquant: q2\n",
        ],
    )
    def test_invalid_manifests_are_400(self, api, text):
        """
        Unparseable or invalid manifests are 400.

        Parameters
        ----------
        text : str
            Manifest text.
        """
        assert api.post("/models", json={"manifest_yaml": text}).status_code == 400

    def test_checkpoint_outside_allowed_roots(
        self, api, mamba_dir, tmp_path, monkeypatch
    ):
        """
        With model roots configured, paths outside them are refused at submission.
        """
        monkeypatch.setenv("PISSM_MODEL_ROOTS", str(tmp_path))

        resp = api.post("/models", json={"manifest_yaml": manifest_yaml(mamba_dir)})

        assert (
            resp.status_code == 400 and "allowed model roots" in resp.json()["detail"]
        )

    def test_status_of_unknown_and_unloaded(self, api, mamba_dir):
        """
        Unknown models are 404, registered but unloaded ones are not_loaded.
        """
        assert api.get("/models/ghost/status").status_code == 404
        api.post("/models", json={"manifest_yaml": manifest_yaml(mamba_dir)})

        assert api.get("/models/tiny/status").json()["status"] == "not_loaded"

    def test_load_and_topology(self, loaded_api):
        """
        A loaded model exposes its plan.
        """
        topo = loaded_api.get("/topology").json()

        assert topo["model_name"] == "tiny"
        assert (
            topo["assignments"][0]["layer_end"] == 4
            and topo["assignments"][0]["is_last"]
        )

    def test_load_failure_is_reported(self, api, tmp_path):
        """
        A model whose checkpoint is unusable reports an error status.
        """
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
        api.post("/models", json={"manifest_yaml": manifest_yaml(tmp_path, "bad")})

        status = api.post("/models/bad/load").json()

        assert status["status"] == "error"

    def test_load_with_no_workers_is_503_on_infer(self, mamba_dir):
        """
        Inference with no workers is 503.
        """
        cluster, client = make_api(workers=0)
        try:
            client.post("/models", json={"manifest_yaml": manifest_yaml(mamba_dir)})
            resp = client.post("/infer", json={"model_name": "tiny", "input": "hi"})

            assert resp.status_code == 503
        finally:
            stop_api(cluster, client)

    def test_delete_unloads_and_unregisters(self, loaded_api):
        """
        Deleting a loaded model frees it and removes its manifest.
        """
        assert loaded_api.delete("/models/tiny").status_code == 200

        assert loaded_api.get("/models").json() == []
        assert loaded_api.delete("/models/tiny").status_code == 404
        assert loaded_api.get("/cluster/health").json()[0]["models"] == []

    def test_redistribute(self, loaded_api):
        """
        Redistributing reloads the model on the current nodes.
        """
        assert loaded_api.post("/models/tiny/redistribute").status_code == 200
        deadline = time.time() + 30
        while (
            loaded_api.get("/models/tiny/status").json()["status"] == "loading"
            and time.time() < deadline
        ):
            time.sleep(0.05)

        assert loaded_api.get("/models/tiny/status").json()["status"] == "ready"


class TestInfer:
    """
    Generation.
    """

    def test_buffered_generation(self, loaded_api):
        """
        A buffered request returns text and metrics.
        """
        body = loaded_api.post(
            "/infer", json={"model_name": "tiny", "input": "hello", "max_new_tokens": 6}
        ).json()

        assert body["num_tokens"] == 6 and body["prompt_tokens"] == 5
        assert (
            body["finish_reason"] == "length"
            and body["latency_ms"] > 0
            and body["ttft_ms"] > 0
        )
        assert body["num_nodes"] == 1 and len(body["peak_memory_mb"]) == 1

    def test_streaming_matches_buffered(self, loaded_api):
        """
        Streamed pieces concatenate to the buffered output.
        """
        req = {"model_name": "tiny", "input": "hello", "max_new_tokens": 8}
        buffered = loaded_api.post("/infer", json=req).json()["output"]
        pieces, final = [], None
        with loaded_api.stream("POST", "/infer", json={**req, "stream": True}) as resp:
            assert resp.headers["content-type"].startswith("application/x-ndjson")
            for line in resp.iter_lines():
                msg = json.loads(line)
                if msg["done"]:
                    final = msg
                else:
                    pieces.append(msg["token"])

        assert "".join(pieces) == buffered == final["output"]
        assert final["num_tokens"] == 8

    def test_stop_string_truncates_output(self, loaded_api):
        """
        Generation ends at a stop string and the string is not returned.
        """
        req = {"model_name": "tiny", "input": "hello", "max_new_tokens": 60}
        full = loaded_api.post("/infer", json=req).json()["output"]
        spots = [
            i
            for i in range(3, len(full) - 1)
            if full[i : i + 2].isascii() and full[i : i + 2].isalnum()
        ]
        if not spots:
            pytest.skip(
                "random model produced no two printable ASCII characters in a row"
            )
        stop = full[spots[0] : spots[0] + 2]

        out = loaded_api.post("/infer", json={**req, "stop": [stop]}).json()

        assert out["finish_reason"] == "stop"
        assert stop not in out["output"] and full.startswith(out["output"])
        assert out["num_tokens"] < 60

    def test_sampling_parameters_and_seed(self, loaded_api):
        """
        A seeded sampled request is repeatable.
        """
        req = {
            "model_name": "tiny",
            "input": "hello",
            "max_new_tokens": 8,
            "temperature": 1.0,
            "seed": 4,
        }

        a = loaded_api.post("/infer", json=req).json()["output"]
        b = loaded_api.post("/infer", json=req).json()["output"]

        assert a == b

    def test_unknown_model_is_404(self, api):
        """
        Generating with an unregistered model is 404.
        """
        assert (
            api.post("/infer", json={"model_name": "ghost", "input": "x"}).status_code
            == 404
        )

    @pytest.mark.parametrize(
        "extra",
        [
            {"max_new_tokens": 0},
            {"temperature": -1},
            {"top_p": 0},
            {"top_k": -3},
            {"repetition_penalty": 0},
            {"seed": -1},
            {"stop": ["a"] * 9},
            {"model_name": ""},
        ],
    )
    def test_invalid_parameters_are_422(self, loaded_api, extra):
        """
        Out-of-range request fields are rejected.

        Parameters
        ----------
        extra : dict
            Overrides making the request invalid.
        """
        body = {"model_name": "tiny", "input": "hi", **extra}

        assert loaded_api.post("/infer", json=body).status_code == 422

    def test_prompt_beyond_context_is_413(self, loaded_api):
        """
        A prompt that leaves no room within the context is 413.
        """
        resp = loaded_api.post(
            "/infer", json={"model_name": "tiny", "input": "a" * 200}
        )

        assert resp.status_code == 413

    def test_generation_is_clamped_to_remaining_context(self, loaded_api):
        """
        max_new_tokens is reduced so the sequence fits the context.
        """
        body = loaded_api.post(
            "/infer",
            json={"model_name": "tiny", "input": "a" * 120, "max_new_tokens": 100},
        ).json()

        assert body["num_tokens"] == 8

    def test_busy_server_answers_429(self, mamba_dir):
        """
        When every generation slot is taken, new requests are told to retry.
        """
        cluster, client = make_api(HttpSettings(max_concurrent_generations=1))
        try:
            load_model(client, mamba_dir)
            cluster.app.state.slots.acquire()

            busy = client.post("/infer", json={"model_name": "tiny", "input": "hi"})
            streaming = client.post(
                "/infer", json={"model_name": "tiny", "input": "hi", "stream": True}
            )
            cluster.app.state.slots.release()
            free = client.post(
                "/infer",
                json={"model_name": "tiny", "input": "hi", "max_new_tokens": 2},
            )

            assert busy.status_code == 429 and busy.headers["retry-after"] == "1"
            assert streaming.status_code == 429
            assert free.status_code == 200
        finally:
            stop_api(cluster, client)

    def test_worker_failure_is_502(self, mamba_dir):
        """
        A pipeline failure during buffered generation is 502.
        """
        cluster, client = make_api()
        try:
            load_model(client, mamba_dir)
            cluster.stop_worker(0)
            resp = client.post("/infer", json={"model_name": "tiny", "input": "hello"})

            assert resp.status_code in (502, 504)
        finally:
            stop_api(cluster, client)

    def test_worker_failure_inside_a_stream_is_reported_inline(self, mamba_dir):
        """
        Once streaming has begun, a failure arrives as a final error line.
        """
        cluster, client = make_api()
        try:
            load_model(client, mamba_dir)
            cluster.stop_worker(0)
            with client.stream(
                "POST",
                "/infer",
                json={"model_name": "tiny", "input": "hello", "stream": True},
            ) as resp:
                lines = [json.loads(line) for line in resp.iter_lines()]

            assert lines[-1]["done"] and "error" in lines[-1]
        finally:
            stop_api(cluster, client)


class TestLimits:
    """
    Request limits and CORS.
    """

    def test_oversized_body_is_413(self):
        """
        A request body past the limit is refused.
        """
        cluster, client = make_api(HttpSettings(max_body_bytes=100))
        try:
            resp = client.post("/models", json={"manifest_yaml": "x" * 500})

            assert resp.status_code == 413
        finally:
            stop_api(cluster, client)

    def test_overlong_prompt_is_rejected(self, mamba_dir):
        """
        Prompts past the configured character limit are rejected.
        """
        cluster, client = make_api(HttpSettings(max_prompt_chars=50))
        try:
            load_model(client, mamba_dir)

            resp = client.post("/infer", json={"model_name": "tiny", "input": "a" * 60})

            assert resp.status_code == 413
        finally:
            stop_api(cluster, client)

    def test_cors_is_restricted(self, api):
        """
        Only configured origins are allowed cross-origin access.
        """
        good = api.get("/nodes", headers={"Origin": "http://localhost:3000"})
        bad = api.get("/nodes", headers={"Origin": "http://evil.example"})

        assert (
            good.headers.get("access-control-allow-origin") == "http://localhost:3000"
        )
        assert "access-control-allow-origin" not in bad.headers

    def test_docs_are_not_exposed(self, api):
        """
        The interactive API docs are disabled.
        """
        assert api.get("/docs").status_code in (404, 405)


class TestMetrics:
    """
    Prometheus exposition.
    """

    def test_metrics_after_generation(self, loaded_api):
        """
        Counters and histograms reflect completed requests.
        """
        loaded_api.post(
            "/infer", json={"model_name": "tiny", "input": "hello", "max_new_tokens": 4}
        )

        text = loaded_api.get("/metrics").text

        assert 'pissm_requests_total{mode="buffered"} 1.0' in text
        assert "pissm_generated_tokens_total 4.0" in text
        assert "pissm_time_to_first_token_seconds_count 1" in text
        assert 'pissm_worker_rss_mb{node="w0"}' in text
        assert "pissm_speculative_tokens_drafted_total" in text
        assert "pissm_speculative_tokens_accepted_total" in text
        assert "pissm_prefix_cache_reused_tokens_total" in text


class TestTextStream:
    """
    Incremental detokenization and stop strings.
    """

    @pytest.fixture
    def tokenizer(self, mamba_dir):
        """
        The byte-level tokenizer shipped with the test checkpoint.
        """
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(mamba_dir / "tokenizer.json"))

    def run(self, tokenizer, text, stops):
        """
        Feed a text's token ids through a stream.

        Parameters
        ----------
        tokenizer : tokenizers.Tokenizer
            Tokenizer.
        text : str
            Text to stream.
        stops : list[str]
            Stop strings.

        Returns
        -------
        tuple[list[str], bool, str]
            Emitted pieces, whether a stop was hit, and the final text.
        """
        from orchestrator.api.text_stream import TextStream

        stream = TextStream(tokenizer, stops)
        pieces, stopped = [], False
        for token_id in tokenizer.encode(text).ids:
            piece, hit = stream.push(token_id)
            pieces.append(piece)
            if hit:
                stopped = True
                break
        if not stopped:
            pieces.append(stream.flush())
        return pieces, stopped, stream.text

    def test_without_stops_everything_is_emitted(self, tokenizer):
        """
        Pieces concatenate to the full text.
        """
        pieces, stopped, text = self.run(tokenizer, "hello world", [])

        assert "".join(pieces) == text == "hello world" and not stopped

    @pytest.mark.parametrize(
        "text",
        [
            "Hello, world!\n\nNew  paragraph\twith tabs.",
            "Emoji \U0001f600\U0001f389 and caf\u00e9 na\u00efve \u65e5\u672c\u8a9e",
            "word " * 200,
        ],
    )
    def test_pieces_equal_the_full_decode(self, tokenizer, text):
        """
        Decoding one token at a time reproduces decoding all tokens at once,
        including characters that span several tokens.
        """
        pieces, stopped, streamed = self.run(tokenizer, text, [])
        ids = tokenizer.encode(text).ids

        assert not stopped
        assert "".join(pieces) == streamed
        assert streamed == tokenizer.decode(ids, skip_special_tokens=True)

    def test_stop_string_is_cut_out(self, tokenizer):
        """
        Text before the stop string is kept and the string itself is dropped.
        """
        pieces, stopped, text = self.run(tokenizer, "abc STOP def", ["STOP"])

        assert stopped and text == "abc " and "".join(pieces) == "abc "

    def test_stop_string_split_across_tokens(self, tokenizer):
        """
        A stop string spanning several tokens is held back until resolved.
        """
        pieces, stopped, text = self.run(tokenizer, "one two", ["two"])

        assert stopped and text == "one "
        assert all("t" not in p for p in pieces)

    def test_partial_stop_prefix_is_released_at_the_end(self, tokenizer):
        """
        Text held back as a possible stop prefix is emitted when generation ends.
        """
        _, stopped, text = self.run(tokenizer, "go STO", ["STOP"])

        assert not stopped and text == "go STO"

    def test_multibyte_characters_are_never_split(self, tokenizer):
        """
        Pieces never contain a lone replacement character from a partial sequence.
        """
        pieces, _, text = self.run(tokenizer, "caf\u00e9 \u4e2d\u6587 \U0001f600", [])

        assert "".join(pieces) == text == "caf\u00e9 \u4e2d\u6587 \U0001f600"
        assert all("\ufffd" not in p for p in pieces)


class TestRecovery:
    """
    Generations survive the loss of a worker when another can take over.
    """

    def start_pair(self, path, settings=None):
        """
        Start a two-worker cluster with the model loaded.

        Parameters
        ----------
        path : pathlib.Path
            Checkpoint directory.
        settings : HttpSettings or None
            HTTP settings.

        Returns
        -------
        tuple[Cluster, TestClient]
            The cluster and client.
        """
        cluster, client = make_api(settings, workers=2)
        load_model(client, path)
        assert client.get("/topology").json()["assignments"][0]["node_id"] == "w0"
        return cluster, client

    def test_request_after_a_crash_is_served_by_the_survivor(self, mamba_dir):
        """
        The first request after a crash replans on the surviving worker and succeeds.
        """
        cluster, client = self.start_pair(mamba_dir)
        try:
            expected = client.post(
                "/infer",
                json={"model_name": "tiny", "input": "hello", "max_new_tokens": 6},
            ).json()["output"]
            cluster.stop_worker(0)

            resp = client.post(
                "/infer",
                json={"model_name": "tiny", "input": "hello", "max_new_tokens": 6},
            )

            assert resp.status_code == 200 and resp.json()["output"] == expected
            assert client.get("/topology").json()["assignments"][0]["node_id"] == "w1"
            assert "pissm_recoveries_total 1.0" in client.get("/metrics").text
        finally:
            stop_api(cluster, client)

    def test_stream_resumes_after_a_crash_midway(self, mamba_dir, monkeypatch):
        """
        A worker lost during streaming does not end the stream with an error.
        """
        from worker.service import WorkerService

        original = WorkerService._run_batch

        def slow(self, model, batch):
            time.sleep(0.03)
            return original(self, model, batch)

        monkeypatch.setattr(WorkerService, "_run_batch", slow)
        cluster, client = self.start_pair(mamba_dir)
        try:
            threading.Timer(0.4, cluster.stop_worker, args=(0,)).start()
            lines = []
            with client.stream(
                "POST",
                "/infer",
                json={
                    "model_name": "tiny",
                    "input": "hello",
                    "max_new_tokens": 40,
                    "stream": True,
                },
            ) as resp:
                lines = [json.loads(line) for line in resp.iter_lines()]

            final = lines[-1]
            assert final["done"] and "error" not in final
            assert "".join(m["token"] for m in lines[:-1]) == final["output"]
            assert final["num_tokens"] == 40
            assert "pissm_recoveries_total 1.0" in client.get("/metrics").text
        finally:
            stop_api(cluster, client)

    def test_recovery_can_be_disabled(self, mamba_dir):
        """
        With max_recoveries set to zero a lost worker fails the request.
        """
        cluster, client = self.start_pair(mamba_dir, HttpSettings(max_recoveries=0))
        try:
            cluster.stop_worker(0)

            resp = client.post("/infer", json={"model_name": "tiny", "input": "hello"})

            assert resp.status_code in (502, 504)
        finally:
            stop_api(cluster, client)

    def test_no_survivor_reports_the_original_failure(self, mamba_dir):
        """
        If the only worker is lost, the request fails and the model is left unloaded.
        """
        cluster, client = make_api()
        try:
            load_model(client, mamba_dir)
            cluster.stop_worker(0)

            resp = client.post("/infer", json={"model_name": "tiny", "input": "hello"})

            assert resp.status_code in (502, 504)
            assert client.get("/nodes").json()[0]["status"] == "unavailable"
        finally:
            stop_api(cluster, client)


class TestGenerationOptions:
    """
    Speculation and prefix cache can be switched per request.
    """

    def test_options_are_accepted_and_validated(self, loaded_api):
        """
        speculate_k and prefix_cache are part of the request, and out-of-range values are
        rejected.
        """
        body = {"model_name": "tiny", "input": "hello", "max_new_tokens": 4}
        ok = loaded_api.post(
            "/infer", json={**body, "speculate_k": 0, "prefix_cache": False}
        )
        too_many = loaded_api.post("/infer", json={**body, "speculate_k": 99})

        assert ok.status_code == 200
        assert too_many.status_code == 422

    def test_disabled_speculation_drafts_nothing(self, loaded_api):
        """
        With speculate_k of zero the drafted-token counter stays at zero.
        """
        loaded_api.post(
            "/infer",
            json={
                "model_name": "tiny",
                "input": "abcabcabcabcabcabc",
                "max_new_tokens": 16,
                "speculate_k": 0,
            },
        )
        text = loaded_api.get("/metrics").text

        assert "pissm_speculative_tokens_drafted_total 0.0" in text

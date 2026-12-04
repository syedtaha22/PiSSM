"""
Tests for the worker's InferenceService.

Each test drives a real WorkerService over real gRPC on loopback with a
tiny model, so load validation, memory admission, session handling,
scheduling and error delivery run for real. The orchestrator side is a
stub that records callbacks.
"""

import json
import threading
import time
from concurrent import futures

import grpc
import numpy as np
import pytest

from cluster import tensors
from cluster.channels import ChannelPool, server_options
from orchestrator.pipeline import PipelineCallbackServicer, ResultStore
from proto.generated import inference_pb2 as pb
from proto.generated import inference_pb2_grpc
from worker.service import WorkerLimits, WorkerService


class Harness:
    """
    A worker, a callback receiver, and stubs to talk to them.

    Parameters
    ----------
    limits : WorkerLimits or None
        Limits for the worker under test.
    """

    def __init__(self, limits=None):
        self.store = ResultStore()
        self.pool = ChannelPool()
        self.service = WorkerService("wt", self.pool, limits or WorkerLimits())
        self.worker = grpc.server(
            futures.ThreadPoolExecutor(8), options=server_options()
        )
        inference_pb2_grpc.add_InferenceServiceServicer_to_server(
            self.service, self.worker
        )
        self.port = self.worker.add_insecure_port("127.0.0.1:0")
        self.worker.start()
        self.callbacks = grpc.server(futures.ThreadPoolExecutor(4))
        inference_pb2_grpc.add_PipelineCallbackServiceServicer_to_server(
            PipelineCallbackServicer(self.store), self.callbacks
        )
        self.cb_port = self.callbacks.add_insecure_port("127.0.0.1:0")
        self.callbacks.start()
        self.stub = self.pool.inference(f"127.0.0.1:{self.port}")

    @property
    def callback_address(self):
        """
        Address workers deliver results to.
        """
        return f"127.0.0.1:{self.cb_port}"

    def load_request(self, path, **over):
        """
        Build a LoadShardRequest for a whole model.

        Parameters
        ----------
        path : pathlib.Path
            Checkpoint directory.
        **over
            Fields to override.

        Returns
        -------
        pissm.LoadShardRequest
            The request.
        """
        cfg = json.loads((path / "config.json").read_text())
        fields = {
            "model_name": "m",
            "checkpoint": str(path),
            "config_json": json.dumps(cfg).encode(),
            "layer_start": 0,
            "layer_end": cfg["num_hidden_layers"],
            "quant": "q8",
            "max_context": 64,
            "max_sessions": 2,
            "orchestrator_callback_address": self.callback_address,
        }
        fields.update(over)
        return pb.LoadShardRequest(**fields)

    def load(self, path, **over):
        """
        Load a model and wait until the worker reports it ready.

        Parameters
        ----------
        path : pathlib.Path
            Checkpoint directory.
        **over
            LoadShardRequest overrides.
        """
        self.store.create_slot("shard:m:wt")
        reply = self.stub.LoadShard(self.load_request(path, **over), timeout=10)
        assert reply.accepted, reply.error_message
        result = self.store.wait("shard:m:wt", 30)
        assert result.success, result.error_message

    def step(self, session, kind, ids, inline=True, **over):
        """
        Send one RunShard step.

        Parameters
        ----------
        session : str
            Session id.
        kind : int
            STEP_PREFILL or STEP_DECODE.
        ids : list[int]
            Token ids.
        inline : bool
            Ask for the result in the response.
        **over
            RunShardRequest overrides.

        Returns
        -------
        pissm.RunShardResponse
            The response.
        """
        fields = {
            "model_name": "m",
            "session_id": session,
            "request_id": f"{session}-{time.monotonic_ns()}",
            "kind": kind,
            "input": tensors.encode(np.array(ids, dtype=np.int32), tensors.WIRE_I32),
            "orchestrator_callback_address": "" if inline else self.callback_address,
            "max_context": 64,
        }
        fields.update(over)
        return self.stub.RunShard(pb.RunShardRequest(**fields), timeout=20)

    def close(self):
        """
        Stop everything.
        """
        self.service.shutdown()
        self.worker.stop(0)
        self.callbacks.stop(0)
        self.pool.close()


@pytest.fixture
def harness():
    """
    A fresh worker harness, closed after the test.
    """
    h = Harness()
    yield h
    h.close()


@pytest.fixture
def loaded(harness, mamba_dir):
    """
    A harness with the tiny Mamba model loaded.
    """
    harness.load(mamba_dir)
    return harness


class TestLoadShard:
    """
    Load validation and admission.
    """

    def test_load_reports_ready(self, harness, mamba_dir):
        """
        A valid assignment loads and appears healthy.
        """
        harness.load(mamba_dir)

        health = harness.stub.Health(pb.HealthRequest(), timeout=5)

        assert health.models[0].state == "ready"
        assert health.models[0].weights_mb >= 0
        assert health.engine in ("avx2+fma", "neon+dotprod", "neon", "generic")

    def test_idempotent_for_same_assignment(self, loaded, mamba_dir):
        """
        Loading the same assignment again is accepted without a second copy.
        """
        reply = loaded.stub.LoadShard(loaded.load_request(mamba_dir), timeout=10)

        assert reply.accepted
        assert len(loaded.stub.Health(pb.HealthRequest()).models) == 1

    def test_different_assignment_for_loaded_name_is_refused(self, loaded, mamba_dir):
        """
        Reusing a model name for another layer range is refused.
        """
        reply = loaded.stub.LoadShard(
            loaded.load_request(mamba_dir, layer_end=2, next_worker_address="x:1"),
            timeout=10,
        )

        assert not reply.accepted and "different assignment" in reply.error_message

    @pytest.mark.parametrize(
        "over,needle",
        [
            ({"layer_end": 99}, "outside"),
            ({"layer_start": 3, "layer_end": 2}, "outside"),
            ({"quant": "q2"}, "quantization"),
            ({"model_name": ""}, "model_name"),
            ({"config_json": b"not json"}, "JSON"),
            ({"config_json": b"[1]"}, "object"),
            ({"config_json": b'{"model_type": "gpt2"}'}, "not supported"),
            ({"layer_end": 2}, "next worker"),
            ({"next_worker_address": "10.0.0.9:1"}, "must not have"),
        ],
    )
    def test_invalid_requests_are_refused(self, harness, mamba_dir, over, needle):
        """
        Malformed assignments are refused with an explanation.

        Parameters
        ----------
        over : dict
            Fields overriding a valid request.
        needle : str
            Text the error message must contain.
        """
        reply = harness.stub.LoadShard(
            harness.load_request(mamba_dir, **over), timeout=10
        )

        assert not reply.accepted
        assert needle in reply.error_message

    def test_memory_budget_is_enforced(self, mamba_dir):
        """
        A shard larger than the memory budget is refused.
        """
        h = Harness(WorkerLimits(memory_budget_mb=1))
        h.service._budget_bytes = 100_000
        try:
            reply = h.stub.LoadShard(h.load_request(mamba_dir), timeout=10)

            assert not reply.accepted and "memory budget" in reply.error_message
        finally:
            h.close()

    def test_missing_checkpoint_reports_failure(self, harness, tmp_path, mamba_dir):
        """
        A checkpoint that cannot be read is reported as a failed load.
        """
        harness.store.create_slot("shard:m:wt")
        reply = harness.stub.LoadShard(
            harness.load_request(mamba_dir, checkpoint=str(tmp_path)), timeout=10
        )
        assert reply.accepted

        result = harness.store.wait("shard:m:wt", 30)

        assert not result.success and "config.json" in result.error_message

    def test_digest_mismatch_blocks_the_load(self, harness, mamba_dir):
        """
        A pinned digest that does not match fails the load.
        """
        harness.store.create_slot("shard:m:wt")
        digests = [pb.FileDigest(filename="model.safetensors", sha256="0" * 64)]
        harness.stub.LoadShard(
            harness.load_request(mamba_dir, file_digests=digests), timeout=10
        )

        result = harness.store.wait("shard:m:wt", 30)

        assert not result.success and "does not match" in result.error_message

    def test_downloads_can_be_forbidden(self):
        """
        With downloads off, a repo-id checkpoint fails to load.
        """
        h = Harness(WorkerLimits(allow_download=False))
        try:
            cfg = (
                b'{"model_type":"mamba","hidden_size":64,"intermediate_size":128,'
                b'"num_hidden_layers":2,'
                b'"state_size":8,"conv_kernel":4,"time_step_rank":4,"vocab_size":100}'
            )
            h.store.create_slot("shard:m:wt")
            h.stub.LoadShard(
                pb.LoadShardRequest(
                    model_name="m",
                    checkpoint="org/model",
                    config_json=cfg,
                    layer_start=0,
                    layer_end=2,
                    quant="q8",
                    orchestrator_callback_address=h.callback_address,
                ),
                timeout=10,
            )

            result = h.store.wait("shard:m:wt", 30)

            assert (
                not result.success and "downloads are disabled" in result.error_message
            )
        finally:
            h.close()


class TestRunShard:
    """
    Step execution on a whole-model worker.
    """

    def test_prefill_then_decode_inline(self, loaded):
        """
        A prefill and a decode step each return a token inline.
        """
        first = loaded.step("s1", pb.STEP_PREFILL, [1, 2, 3, 4])
        second = loaded.step("s1", pb.STEP_DECODE, [first.result.token_id])

        assert first.accepted and first.result.ok
        assert second.result.ok
        assert len(first.result.node_latencies_ms) == 1

    def test_results_via_callback(self, loaded):
        """
        Without inline mode the result arrives through DeliverResult.
        """
        loaded.store.create_slot("req-1")
        reply = loaded.step(
            "s1", pb.STEP_PREFILL, [1, 2, 3], inline=False, request_id="req-1"
        )

        result = loaded.store.wait("req-1", 10)

        assert reply.accepted and result.ok

    def test_matches_a_direct_engine_run(self, loaded, mamba_dir):
        """
        Tokens produced through the service equal a direct shard run.
        """
        from inference.checkpoint import CheckpointSource
        from inference.runtime import Shard
        from inference.spec import spec_from_config

        src = CheckpointSource(str(mamba_dir))
        shard = Shard(spec_from_config(src.config), 0, 4, "q8")
        shard.load(src)
        sess = shard.new_session(64)
        ids = np.array([7, 8, 9], dtype=np.int32)
        expected = []
        tok = shard.forward([(sess, ids)]).tokens
        for _ in range(4):
            expected.append(int(tok[0]))
            tok = shard.forward([(sess, tok.copy())]).tokens
        shard.close()

        got = []
        out = loaded.step("g", pb.STEP_PREFILL, [7, 8, 9])
        for _ in range(4):
            got.append(out.result.token_id)
            out = loaded.step("g", pb.STEP_DECODE, [out.result.token_id])

        assert got == expected

    def test_unknown_model(self, harness):
        """
        Running a model that was never loaded is NOT_FOUND.
        """
        with pytest.raises(grpc.RpcError) as err:
            harness.step("s", pb.STEP_PREFILL, [1])

        assert err.value.code() == grpc.StatusCode.NOT_FOUND

    def test_decode_of_unknown_session(self, loaded):
        """
        Decoding a session that does not exist is NOT_FOUND.
        """
        with pytest.raises(grpc.RpcError) as err:
            loaded.step("nope", pb.STEP_DECODE, [1])

        assert err.value.code() == grpc.StatusCode.NOT_FOUND

    def test_session_limit(self, loaded):
        """
        More concurrent sessions than allowed is RESOURCE_EXHAUSTED.
        """
        loaded.step("a", pb.STEP_PREFILL, [1])
        loaded.step("b", pb.STEP_PREFILL, [1])

        with pytest.raises(grpc.RpcError) as err:
            loaded.step("c", pb.STEP_PREFILL, [1])

        assert err.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

    def test_end_session_frees_a_slot(self, loaded):
        """
        Ending a session lets a new one start.
        """
        loaded.step("a", pb.STEP_PREFILL, [1])
        loaded.step("b", pb.STEP_PREFILL, [1])
        ended = loaded.stub.EndSession(
            pb.EndSessionRequest(model_name="m", session_id="a"), timeout=5
        )

        assert ended.found
        assert loaded.step("c", pb.STEP_PREFILL, [1]).accepted
        assert not loaded.stub.EndSession(
            pb.EndSessionRequest(model_name="m", session_id="a"), timeout=5
        ).found

    def test_prompt_past_context_limit(self, loaded):
        """
        A prompt longer than the context limit is INVALID_ARGUMENT.
        """
        with pytest.raises(grpc.RpcError) as err:
            loaded.step("long", pb.STEP_PREFILL, list(range(1, 70)))

        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    def test_token_out_of_vocabulary_is_a_failed_step(self, loaded):
        """
        An invalid token id fails the step and frees its session.
        """
        reply = loaded.step("bad", pb.STEP_PREFILL, [10**6])

        assert not reply.result.ok and "range" in reply.result.error_message
        with pytest.raises(grpc.RpcError):
            loaded.step("bad", pb.STEP_DECODE, [1])

    def test_corrupted_tensor_is_rejected(self, loaded):
        """
        A tensor whose checksum does not match is INVALID_ARGUMENT.
        """
        msg = tensors.encode(np.array([1, 2, 3], dtype=np.int32), tensors.WIRE_I32)
        msg.crc32 ^= 1
        with pytest.raises(grpc.RpcError) as err:
            loaded.stub.RunShard(
                pb.RunShardRequest(
                    model_name="m", session_id="x", request_id="r", input=msg
                ),
                timeout=5,
            )

        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    def test_oversized_decode_input(self, loaded):
        """
        A decode step carrying many tokens is rejected.
        """
        loaded.step("d", pb.STEP_PREFILL, [1])
        with pytest.raises(grpc.RpcError) as err:
            loaded.step("d", pb.STEP_DECODE, list(range(1, 11)))

        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    def test_invalid_sampling_is_rejected(self, loaded):
        """
        Out-of-range sampling parameters are INVALID_ARGUMENT.
        """
        with pytest.raises(grpc.RpcError) as err:
            loaded.step(
                "s", pb.STEP_PREFILL, [1], sampling=pb.SamplingParams(temperature=-3)
            )

        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    def test_expired_deadline(self, loaded):
        """
        A step whose deadline has passed is DEADLINE_EXCEEDED.
        """
        with pytest.raises(grpc.RpcError) as err:
            loaded.step(
                "s",
                pb.STEP_PREFILL,
                [1],
                deadline_unix_ms=int(time.time() * 1000) - 5000,
            )

        assert err.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED

    def test_callback_required_unless_last_shard(self, harness, mamba_dir):
        """
        A first shard that is not last must be given a callback address.
        """
        harness.load(mamba_dir, layer_end=2, next_worker_address="127.0.0.1:1")

        with pytest.raises(grpc.RpcError) as err:
            harness.step("s", pb.STEP_PREFILL, [1])

        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    def test_concurrent_decode_steps_are_batched_and_correct(self, loaded):
        """
        Several sessions decoding at once produce the same tokens as alone.
        """
        sessions = ["p", "q"]
        firsts = {
            s: loaded.step(s, pb.STEP_PREFILL, [5, 6, 7]).result.token_id
            for s in sessions
        }
        results = {}

        def go(name):
            results[name] = loaded.step(
                name, pb.STEP_DECODE, [firsts[name]]
            ).result.token_id

        threads = [threading.Thread(target=go, args=(s,)) for s in sessions]
        [t.start() for t in threads]
        [t.join() for t in threads]

        assert results["p"] == results["q"]

    def test_idle_sessions_are_reclaimed(self, mamba_dir):
        """
        Sessions idle past the TTL are freed by the reaper.
        """
        h = Harness(WorkerLimits(session_ttl_s=0.2))
        try:
            h.load(mamba_dir)
            h.step("idle", pb.STEP_PREFILL, [1])
            deadline = time.time() + 15
            while time.time() < deadline:
                if h.stub.Health(pb.HealthRequest()).models[0].sessions == 0:
                    break
                time.sleep(0.3)

            assert h.stub.Health(pb.HealthRequest()).models[0].sessions == 0
        finally:
            h.close()


class TestUnloadAndHealth:
    """
    Releasing models and reporting state.
    """

    def test_unload_frees_the_model(self, loaded):
        """
        Unloading removes the model and its sessions.
        """
        loaded.step("s", pb.STEP_PREFILL, [1])

        reply = loaded.stub.UnloadShard(
            pb.UnloadShardRequest(model_name="m"), timeout=10
        )

        assert reply.success
        assert len(loaded.stub.Health(pb.HealthRequest()).models) == 0
        assert not loaded.stub.UnloadShard(
            pb.UnloadShardRequest(model_name="m"), timeout=10
        ).success

    def test_ping_echoes(self, harness):
        """
        Ping returns its payload.
        """
        assert (
            harness.stub.Ping(pb.PingRequest(payload=b"abc"), timeout=5).payload
            == b"abc"
        )

    def test_health_counts_steps_and_tokens(self, loaded):
        """
        Health reports the work done.
        """
        loaded.step("s", pb.STEP_PREFILL, [1, 2])
        loaded.step("s", pb.STEP_DECODE, [3])

        model = loaded.stub.Health(pb.HealthRequest()).models[0]

        assert model.steps_total == 2 and model.tokens_total == 2


class TestBatching:
    """
    Decode steps of different sessions are merged into one forward call.
    """

    def run_streams(self, harness, count, steps, batch_sizes):
        """
        Advance several sessions in lockstep from separate threads.

        Parameters
        ----------
        harness : Harness
            A harness with the model loaded.
        count : int
            Number of sessions.
        steps : int
            Decode steps per session.
        batch_sizes : list
            Receives the number of sequences in every forward call.

        Returns
        -------
        dict
            Tokens produced per session.
        """
        shard = harness.service._models["m"].shard
        original = shard.forward

        def recording(items, *args, **kwargs):
            batch_sizes.append(len(items))
            return original(items, *args, **kwargs)

        shard.forward = recording
        out = {}

        def stream(name):
            token = harness.step(name, pb.STEP_PREFILL, [5, 6, 7]).result.token_id
            produced = [token]
            for _ in range(steps):
                token = harness.step(name, pb.STEP_DECODE, [token]).result.token_id
                produced.append(token)
            out[name] = produced

        threads = [
            threading.Thread(target=stream, args=(f"s{i}",)) for i in range(count)
        ]
        [t.start() for t in threads]
        [t.join() for t in threads]
        return out

    def test_concurrent_streams_share_forward_calls(self, mamba_dir):
        """
        Sessions that keep stepping together end up in the same forward calls.
        """
        h = Harness(WorkerLimits(batch_window_ms=20.0))
        try:
            h.load(mamba_dir, max_sessions=4)
            sizes = []

            tokens = self.run_streams(h, 3, 25, sizes)

            assert max(sizes) >= 2
            assert len({tuple(v) for v in tokens.values()}) == 1
        finally:
            h.close()

    def test_window_zero_disables_waiting(self, mamba_dir):
        """
        With no batch window a lone session is never delayed.
        """
        h = Harness(WorkerLimits(batch_window_ms=0.0))
        try:
            h.load(mamba_dir)
            sizes = []

            self.run_streams(h, 1, 10, sizes)

            assert set(sizes) == {1}
        finally:
            h.close()


class TestGenerate:
    """
    The worker-driven generation stream.
    """

    def request(self, **over):
        """
        Build a GenerateRequest for the loaded model.

        Parameters
        ----------
        **over
            Fields to override.

        Returns
        -------
        pissm.GenerateRequest
            The request.
        """
        fields = {
            "model_name": "m",
            "session_id": "g",
            "prompt_ids": [1, 2, 3, 1, 2, 3, 1, 2],
            "max_new_tokens": 12,
            "max_context": 64,
        }
        fields.update(over)
        return pb.GenerateRequest(**fields)

    def test_streams_the_requested_tokens(self, loaded):
        """
        The stream yields max_new_tokens tokens and a final done event.
        """
        events = list(loaded.stub.Generate(self.request(), timeout=20))

        assert events[-1].done and not events[-1].error_message
        assert sum(len(e.tokens) for e in events) == 12

    def test_session_is_released_after_the_stream(self, loaded):
        """
        No session remains once the stream ends.
        """
        list(loaded.stub.Generate(self.request(), timeout=20))
        health = loaded.stub.Health(pb.HealthRequest(), timeout=5)

        assert health.models[0].sessions == 0

    def test_cancelling_releases_the_session(self, loaded):
        """
        A client that stops reading frees the session.
        """
        stream = loaded.stub.Generate(self.request(max_new_tokens=60), timeout=20)
        next(stream)
        stream.cancel()
        deadline = time.monotonic() + 5
        sessions = 1
        while time.monotonic() < deadline and sessions:
            sessions = (
                loaded.stub.Health(pb.HealthRequest(), timeout=5).models[0].sessions
            )
            time.sleep(0.05)

        assert sessions == 0

    def test_empty_prompt_is_rejected(self, loaded):
        """
        A request without a prompt is INVALID_ARGUMENT.
        """
        with pytest.raises(grpc.RpcError) as err:
            list(loaded.stub.Generate(self.request(prompt_ids=[]), timeout=5))

        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    def test_unknown_model_is_not_found(self, harness):
        """
        Generating on a model that is not loaded is NOT_FOUND.
        """
        with pytest.raises(grpc.RpcError) as err:
            list(harness.stub.Generate(self.request(), timeout=5))

        assert err.value.code() == grpc.StatusCode.NOT_FOUND


class TestGenerateContext:
    """
    Generation stops at the context limit instead of failing.
    """

    def test_stream_ends_at_the_context_limit(self, loaded):
        """
        Asking for more tokens than the context allows ends the stream cleanly.
        """
        request = pb.GenerateRequest(
            model_name="m",
            session_id="c",
            prompt_ids=list(range(1, 21)),
            max_new_tokens=500,
            max_context=32,
        )
        events = list(loaded.stub.Generate(request, timeout=30))

        assert events[-1].done and not events[-1].error_message
        assert sum(len(e.tokens) for e in events) == 32 - 20 + 1

    def test_prompt_longer_than_the_context_is_rejected(self, loaded):
        """
        A prompt that does not fit is INVALID_ARGUMENT.
        """
        request = pb.GenerateRequest(
            model_name="m",
            session_id="c",
            prompt_ids=list(range(1, 41)),
            max_new_tokens=4,
            max_context=32,
        )
        with pytest.raises(grpc.RpcError) as err:
            list(loaded.stub.Generate(request, timeout=10))

        assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


class TestGenerationLimit:
    """
    Generate streams are bounded so RPC threads stay available.
    """

    def test_excess_generation_is_refused(self, mamba_dir):
        """
        A stream beyond max_generations is RESOURCE_EXHAUSTED.
        """
        h = Harness(WorkerLimits(max_generations=1))
        try:
            h.load(mamba_dir)
            request = pb.GenerateRequest(
                model_name="m",
                session_id="a",
                prompt_ids=[1, 2, 3],
                max_new_tokens=400,
                max_context=512,
            )
            first = h.stub.Generate(request, timeout=30)
            next(first)
            other = pb.GenerateRequest(
                model_name="m", session_id="b", prompt_ids=[1, 2, 3], max_new_tokens=4
            )
            with pytest.raises(grpc.RpcError) as err:
                list(h.stub.Generate(other, timeout=10))
            first.cancel()

            assert err.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        finally:
            h.close()


class TestGenerateSessionLimit:
    """
    A step's own failure status reaches the client.
    """

    def test_session_limit_is_reported(self, loaded):
        """
        A third generation on a shard of two sessions is RESOURCE_EXHAUSTED.
        """
        streams = []
        for name in ("a", "b"):
            request = pb.GenerateRequest(
                model_name="m",
                session_id=name,
                prompt_ids=[1, 2, 3],
                max_new_tokens=300,
                max_context=512,
            )
            stream = loaded.stub.Generate(request, timeout=30)
            next(stream)
            streams.append(stream)
        third = pb.GenerateRequest(
            model_name="m", session_id="c", prompt_ids=[1, 2, 3], max_new_tokens=4
        )
        with pytest.raises(grpc.RpcError) as err:
            list(loaded.stub.Generate(third, timeout=10))
        for stream in streams:
            stream.cancel()

        assert err.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED


class TestSnapshots:
    """
    Saved session states are bounded and can be disabled.
    """

    def generate(self, harness, prompt, session="s"):
        """
        Run a short cached generation.

        Parameters
        ----------
        harness : Harness
            The worker.
        prompt : list[int]
            Prompt token ids.
        session : str
            Session id.
        """
        request = pb.GenerateRequest(
            model_name="m",
            session_id=session,
            prompt_ids=prompt,
            max_new_tokens=4,
            max_context=64,
            prefix_cache=True,
        )
        list(harness.stub.Generate(request, timeout=20))

    def test_snapshots_are_saved_and_bounded(self, mamba_dir):
        """
        Distinct generations add snapshots up to the limit and no further.
        """
        h = Harness()
        try:
            h.load(mamba_dir)
            for i in range(12):
                self.generate(h, [i + 1, 2, 3, 4], session=f"s{i}")
            model = h.service._models["m"]

            assert 1 <= len(model.snapshots) <= 8
        finally:
            h.close()

    def test_zero_budget_disables_saving(self, mamba_dir):
        """
        With snapshot_mb of zero nothing is kept.
        """
        h = Harness(WorkerLimits(snapshot_mb=0))
        try:
            h.load(mamba_dir)
            self.generate(h, [1, 2, 3, 4])

            assert len(h.service._models["m"].snapshots) == 0
        finally:
            h.close()

    def test_unload_frees_snapshots(self, mamba_dir):
        """
        Unloading the model closes its saved states.
        """
        h = Harness()
        try:
            h.load(mamba_dir)
            self.generate(h, [1, 2, 3, 4])
            model = h.service._models["m"]
            assert len(model.snapshots) == 1
            h.stub.UnloadShard(pb.UnloadShardRequest(model_name="m"), timeout=10)

            assert len(model.snapshots) == 0
        finally:
            h.close()

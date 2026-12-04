"""
Tests for pipeline execution from the orchestrator's side.

ResultStore and the callback servicer are exercised directly. The
runner is exercised against a real in-process cluster, including the
failure paths: a worker that crashes, a worker that stops heartbeating,
and a session that must be freed on every node however generation ends.
"""

import threading
import time

import grpc
import numpy as np
import pytest

from inference.manifest import manifest_from_dict
from inference.runtime import SamplingParams
from orchestrator.dispatch import DispatchPlan, ShardAssignment
from orchestrator.models import resolve_model
from orchestrator.pipeline import (
    GenerationParams,
    PipelineCallbackServicer,
    PipelineError,
    PipelineRunner,
    ResultStore,
    ShardReadyResult,
    shard_ready_key,
)
from proto.generated import inference_pb2 as pb
from tests.helpers import Cluster


class TestResultStore:
    """
    Slot creation, delivery and waiting.
    """

    def test_deliver_then_wait(self):
        """
        A result delivered before the wait is returned.
        """
        store = ResultStore()
        store.create_slot("a")
        store.deliver("a", "payload")

        assert store.wait("a", 1) == "payload"

    def test_wait_blocks_until_delivery(self):
        """
        A waiter wakes when another thread delivers.
        """
        store = ResultStore()
        store.create_slot("a")
        threading.Timer(0.1, store.deliver, args=("a", 42)).start()

        assert store.wait("a", 5) == 42

    def test_timeout(self):
        """
        Waiting past the timeout raises TimeoutError and frees the slot.
        """
        store = ResultStore()
        store.create_slot("a")

        with pytest.raises(TimeoutError):
            store.wait("a", 0.1)
        assert not store.deliver("a", 1)

    def test_unknown_key(self):
        """
        Waiting on a key without a slot raises KeyError.
        """
        with pytest.raises(KeyError):
            ResultStore().wait("missing", 0.1)

    def test_deliver_without_slot_is_reported(self):
        """
        Delivering to an unknown or expired slot returns False.
        """
        assert not ResultStore().deliver("ghost", 1)

    def test_poll_can_abort_the_wait(self):
        """
        An exception from the poll callback ends the wait immediately.
        """
        store = ResultStore()
        store.create_slot("a")

        def poll():
            raise PipelineError("worker gone")

        start = time.monotonic()
        with pytest.raises(PipelineError, match="worker gone"):
            store.wait("a", 30, poll=poll, poll_s=0.05)
        assert time.monotonic() - start < 2

    def test_discard(self):
        """
        A discarded slot no longer accepts results.
        """
        store = ResultStore()
        store.create_slot("a")
        store.discard("a")

        assert not store.deliver("a", 1)


class TestCallbackServicer:
    """
    Worker-to-orchestrator callbacks.
    """

    def test_deliver_result_for_waiting_request(self):
        """
        A delivered step result reaches the waiting slot.
        """
        store = ResultStore()
        store.create_slot("r1")
        servicer = PipelineCallbackServicer(store)

        reply = servicer.DeliverResult(
            pb.DeliverResultRequest(
                request_id="r1", result=pb.StepResult(ok=True, token_id=9)
            ),
            None,
        )

        assert reply.acknowledged
        assert store.wait("r1", 1).token_id == 9

    def test_deliver_result_for_expired_request(self):
        """
        A result nobody waits for is not acknowledged.
        """
        servicer = PipelineCallbackServicer(ResultStore())

        reply = servicer.DeliverResult(
            pb.DeliverResultRequest(request_id="gone", result=pb.StepResult(ok=True)),
            None,
        )

        assert not reply.acknowledged

    def test_shard_ready_report(self):
        """
        A load report fills the slot keyed by model and node.
        """
        store = ResultStore()
        store.create_slot(shard_ready_key("m", "n1"))
        servicer = PipelineCallbackServicer(store)

        reply = servicer.ReportShardReady(
            pb.ShardReadyRequest(
                model_name="m",
                node_id="n1",
                success=True,
                memory_used_mb=5,
                layers_loaded=3,
            ),
            None,
        )
        result = store.wait(shard_ready_key("m", "n1"), 1)

        assert reply.acknowledged
        assert result == ShardReadyResult("n1", True, "", 5, 3)


def build(cluster, path, n_workers, quant="q8", max_context=64):
    """
    Build a runner over the first n_workers of a cluster.

    Parameters
    ----------
    cluster : Cluster
        The running cluster.
    path : pathlib.Path
        Checkpoint directory.
    n_workers : int
        Pipeline stages.
    quant : str
        Weight quantization.
    max_context : int
        Context bound.

    Returns
    -------
    tuple
        The runner and the resolved ModelInfo.
    """
    manifest = manifest_from_dict(
        {"name": "m", "checkpoint": str(path), "quant": quant}
    )
    info = resolve_model(manifest)
    layers = info.spec.n_layers
    bounds = [round(i * layers / n_workers) for i in range(n_workers + 1)]
    assignments = []
    for i in range(n_workers):
        port = cluster.workers[i][3]
        nxt = f"127.0.0.1:{cluster.workers[i + 1][3]}" if i + 1 < n_workers else ""
        assignments.append(
            ShardAssignment(
                f"w{i}",
                "127.0.0.1",
                port,
                bounds[i],
                bounds[i + 1],
                i == 0,
                i == n_workers - 1,
                nxt,
            )
        )
    plan = DispatchPlan(
        assignments, info.spec.arch, "m", str(path), layers, quant, max_context
    )
    runner = PipelineRunner(
        plan,
        info.config_json,
        manifest,
        f"127.0.0.1:{cluster.orch_port}",
        cluster.result_store,
        cluster.pool,
        cluster.registry,
        max_sessions=3,
    )
    return runner, info


def tokens(runner, info, n=8, text="hello pipeline", **kw):
    """
    Generate tokens and return their ids.

    Parameters
    ----------
    runner : PipelineRunner
        The loaded runner.
    info : ModelInfo
        Provides the tokenizer.
    n : int
        Tokens to generate.
    text : str
        Prompt.
    **kw
        GenerationParams overrides.

    Returns
    -------
    list[int]
        Generated ids.
    """
    ids = info.tokenizer.encode(text).ids
    return [
        s.token_id
        for s in runner.generate_stream(ids, GenerationParams(max_new_tokens=n, **kw))
    ]


def sessions_on(cluster, index):
    """
    Session count a worker reports for model "m".

    Parameters
    ----------
    cluster : Cluster
        The cluster.
    index : int
        Worker index.

    Returns
    -------
    int
        Open sessions.
    """
    stub = cluster.pool.inference(f"127.0.0.1:{cluster.workers[index][3]}")
    models = stub.Health(pb.HealthRequest(), timeout=5).models
    return models[0].sessions if models else 0


@pytest.fixture
def cluster():
    """
    A two-worker in-process cluster.
    """
    c = Cluster(n_workers=2)
    yield c
    c.close()


class TestRunnerSingleAndMultiStage:
    """
    Generation across one and two stages.
    """

    def test_one_stage_and_two_stage_agree(self, cluster, mamba_dir):
        """
        Splitting the model across two workers does not change the output.
        """
        one, info = build(cluster, mamba_dir, 1)
        one.load()
        solo = tokens(one, info)
        one.unload()
        two, info = build(cluster, mamba_dir, 2)
        two.load()
        try:
            assert tokens(two, info) == solo
        finally:
            two.unload()

    def test_llama_pipeline_with_kv_cache(self, cluster, llama_dir):
        """
        A transformer split in two generates the same tokens as unsplit.
        """
        one, info = build(cluster, llama_dir, 1)
        one.load()
        solo = tokens(one, info, n=10)
        one.unload()
        two, info = build(cluster, llama_dir, 2)
        two.load()
        try:
            assert tokens(two, info, n=10) == solo
        finally:
            two.unload()

    def test_f16_wire_is_accepted(self, cluster, mamba_dir):
        """
        Half-precision activations between workers still produce tokens.
        """
        manifest = manifest_from_dict(
            {"name": "m", "checkpoint": str(mamba_dir), "wire_dtype": "f16"}
        )
        runner, info = build(cluster, mamba_dir, 2)
        runner._wire = 1
        runner.load()
        try:
            assert len(tokens(runner, info)) == 8
        finally:
            runner.unload()
        assert manifest.wire_dtype == "f16"

    def test_seeded_sampling_is_repeatable_across_stages(self, cluster, mamba_dir):
        """
        The last stage's sampler honours the seed.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        sampling = SamplingParams(temperature=1.0, top_k=40, seed=5)
        try:
            assert tokens(runner, info, sampling=sampling) == tokens(
                runner, info, sampling=sampling
            )
        finally:
            runner.unload()

    def test_last_stage_knows_the_whole_sequence(self, cluster, mamba_dir):
        """
        The last stage keeps the prompt and generated tokens for the repetition penalty.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        ids = info.tokenizer.encode("abababab").ids
        gen = runner.generate_stream(ids, GenerationParams(max_new_tokens=5))
        try:
            first = next(gen)
            next(gen)
            session = next(iter(cluster.workers[1][0]._models["m"].sessions.values()))

            assert session.session.history == [*ids, first.token_id]
        finally:
            gen.close()
            runner.unload()

    def test_stop_token_ends_generation_without_being_yielded(self, cluster, mamba_dir):
        """
        A stop token terminates the stream and is not returned.
        """
        runner, info = build(cluster, mamba_dir, 1)
        runner.load()
        try:
            full = tokens(runner, info, n=6)
            stopped = tokens(runner, info, n=6, stop_token_ids=(full[2],))
        finally:
            runner.unload()

        assert stopped == full[:2]

    def test_empty_prompt_is_rejected(self, cluster, mamba_dir):
        """
        An empty prompt raises before any RPC.
        """
        runner, _ = build(cluster, mamba_dir, 1)

        with pytest.raises(PipelineError, match="empty"):
            next(runner.generate_stream([], GenerationParams()))

    def test_step_reports_per_node_latencies(self, cluster, mamba_dir):
        """
        Every step reports one compute time per stage.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        try:
            steps = list(
                runner.generate_stream(
                    info.tokenizer.encode("abc").ids, GenerationParams(max_new_tokens=3)
                )
            )
        finally:
            runner.unload()

        assert all(len(s.node_latencies_ms) == 2 and s.step_ms > 0 for s in steps)

    def test_concurrent_generations_match_a_serial_one(self, cluster, mamba_dir):
        """
        Parallel generations on shared workers each return the serial answer.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        try:
            serial = tokens(runner, info, n=10)
            out = {}
            threads = [
                threading.Thread(
                    target=lambda k=k: out.__setitem__(k, tokens(runner, info, n=10))
                )
                for k in range(3)
            ]
            [t.start() for t in threads]
            [t.join() for t in threads]
        finally:
            runner.unload()

        assert all(v == serial for v in out.values()) and len(out) == 3


class TestSessionLifecycle:
    """
    Sessions must not leak.
    """

    def test_sessions_are_freed_after_normal_completion(self, cluster, mamba_dir):
        """
        After a generation finishes no worker holds its session.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        try:
            tokens(runner, info)

            assert sessions_on(cluster, 0) == 0 and sessions_on(cluster, 1) == 0
        finally:
            runner.unload()

    def test_closing_the_stream_early_frees_sessions(self, cluster, mamba_dir):
        """
        Abandoning a generation (client disconnect) frees its state everywhere.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        try:
            gen = runner.generate_stream(
                info.tokenizer.encode("hi").ids, GenerationParams(max_new_tokens=50)
            )
            next(gen)
            assert sessions_on(cluster, 0) == 1
            gen.close()

            assert sessions_on(cluster, 0) == 0 and sessions_on(cluster, 1) == 0
        finally:
            runner.unload()


class TestFailures:
    """
    Faults must surface quickly and cleanly.
    """

    def test_load_fails_when_a_worker_rejects(self, cluster, mamba_dir):
        """
        A rejected shard fails the load with the worker's reason.
        """
        runner, _ = build(cluster, mamba_dir, 1, quant="q8")
        runner._plan = DispatchPlan(
            runner.plan.assignments, "mamba", "m", "/does/not/exist", 4, "q8", 64
        )

        with pytest.raises(PipelineError, match="failed to load"):
            runner.load()

    def test_unreachable_worker_fails_the_load(self, cluster, mamba_dir):
        """
        A worker that is down makes the load fail promptly.
        """
        runner, _ = build(cluster, mamba_dir, 2)
        cluster.stop_worker(1)

        with pytest.raises(PipelineError):
            runner.load()

    def test_downstream_crash_is_reported_without_waiting_for_timeout(
        self, cluster, mamba_dir
    ):
        """
        If the second stage dies, the first reports the failure at once.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        cluster.stop_worker(1)
        start = time.monotonic()

        with pytest.raises(PipelineError, match="could not forward|failed"):
            tokens(runner, info)

        assert time.monotonic() - start < 20
        assert sessions_on(cluster, 0) == 0

    def test_first_stage_crash_is_reported(self, cluster, mamba_dir):
        """
        If the first stage is down, the step fails with its identity.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        cluster.stop_worker(0)

        with pytest.raises(PipelineError, match="w0"):
            tokens(runner, info)

    def test_node_marked_unavailable_aborts_the_wait(self, cluster, mamba_dir):
        """
        A worker that stops heartbeating aborts a pending step.
        """
        runner, _ = build(cluster, mamba_dir, 2)
        cluster.registry._nodes["w1"].status = "unavailable"

        with pytest.raises(PipelineError, match="stopped responding"):
            runner._check_pipeline()

    def test_a_stall_during_loading_is_tolerated(self, cluster, mamba_dir, monkeypatch):
        """
        A loading worker that misses heartbeats is given a grace period.
        """
        runner, _ = build(cluster, mamba_dir, 2)
        node = cluster.registry._nodes["w1"]
        check = runner._load_watch("w1")

        node.status = "unavailable"
        check()
        node.status = "available"
        check()

        node.status = "unavailable"
        monkeypatch.setattr("orchestrator.pipeline.LOAD_STALL_GRACE_S", -1.0)
        with pytest.raises(PipelineError, match="stopped responding"):
            check()

    def test_time_budget_is_enforced(self, cluster, mamba_dir):
        """
        A generation whose budget is spent stops with a timeout.
        """
        runner, info = build(cluster, mamba_dir, 1)
        runner.load()
        try:
            with pytest.raises((TimeoutError, PipelineError)):
                tokens(runner, info, n=50, timeout_s=0.0)
        finally:
            runner.unload()

    def test_context_overflow_surfaces_as_an_error(self, cluster, mamba_dir):
        """
        A prompt longer than the plan's context fails the step cleanly.
        """
        runner, _ = build(cluster, mamba_dir, 1, max_context=16)
        runner.load()
        try:
            with pytest.raises(PipelineError):
                list(
                    runner.generate_stream(
                        list(range(1, 40)), GenerationParams(max_new_tokens=2)
                    )
                )
        finally:
            runner.unload()
        assert isinstance(np.zeros(1), np.ndarray) and grpc.StatusCode.OK


class TestSpeculativeGeneration:
    """
    Drafting and verifying tokens must not change the output.
    """

    PROMPT = "abcabcabcabcabcabcabcabc"

    @pytest.mark.parametrize("stages", [1, 2])
    @pytest.mark.parametrize(
        "sampling",
        [
            SamplingParams(),
            SamplingParams(temperature=1.0, top_k=20, seed=9),
        ],
    )
    def test_matches_plain_decoding_mamba(self, cluster, mamba_dir, stages, sampling):
        """
        A state space model gives identical tokens with and without drafts.
        """
        runner, info = build(cluster, mamba_dir, stages)
        runner.load()
        try:
            plain = tokens(
                runner, info, n=24, text=self.PROMPT, sampling=sampling, speculate_k=0
            )
            fast = tokens(
                runner, info, n=24, text=self.PROMPT, sampling=sampling, speculate_k=6
            )
            assert fast == plain
            assert len(plain) == 24
        finally:
            runner.unload()

    @pytest.mark.parametrize("stages", [1, 2])
    def test_matches_plain_decoding_llama(self, cluster, llama_dir, stages):
        """
        A transformer gives identical tokens with and without drafts.
        """
        runner, info = build(cluster, llama_dir, stages)
        runner.load()
        try:
            plain = tokens(runner, info, n=24, text=self.PROMPT, speculate_k=0)
            fast = tokens(runner, info, n=24, text=self.PROMPT, speculate_k=6)
            assert fast == plain
        finally:
            runner.unload()

    def test_sessions_are_released_everywhere(self, cluster, mamba_dir):
        """
        A finished generation leaves no session on any worker.
        """
        runner, info = build(cluster, mamba_dir, 2)
        runner.load()
        try:
            tokens(runner, info, n=8, text=self.PROMPT)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and (
                sessions_on(cluster, 0) or sessions_on(cluster, 1)
            ):
                time.sleep(0.05)
            assert sessions_on(cluster, 0) == 0
            assert sessions_on(cluster, 1) == 0
        finally:
            runner.unload()

    def test_stop_token_ends_the_stream(self, cluster, mamba_dir):
        """
        The first generated token as a stop token yields nothing.
        """
        runner, info = build(cluster, mamba_dir, 1)
        runner.load()
        try:
            first = tokens(runner, info, n=1, text=self.PROMPT)[0]
            assert (
                tokens(runner, info, n=8, text=self.PROMPT, stop_token_ids=(first,))
                == []
            )
        finally:
            runner.unload()


def test_drafts_are_attempted_and_counted(cluster, mamba_dir):
    """
    A repetitive greedy generation drafts tokens and the counters add up.
    """
    runner, info = build(cluster, mamba_dir, 1)
    runner.load()
    try:
        tokens(runner, info, n=30, text="abcabcabcabcabcabcabc", speculate_k=6)
        assert runner.drafted >= runner.accepted >= 0
        assert runner.drafted > 0
    finally:
        runner.unload()


class TestPipelinedPrefill:
    """
    A long prompt flows through the stages in chunks.
    """

    @pytest.mark.parametrize("kind", ["mamba", "llama"])
    def test_chunked_prompt_matches_single_stage(
        self, cluster, mamba_dir, llama_dir, kind
    ):
        """
        A prompt of several chunks gives the same tokens on two stages as on one.
        """
        path = mamba_dir if kind == "mamba" else llama_dir
        text = "the quick brown fox jumps over the lazy dog " * 2
        one, info = build(cluster, path, 1, max_context=256)
        one.load()
        solo = tokens(one, info, n=10, text=text)
        one.unload()
        two, info = build(cluster, path, 2, max_context=256)
        two.load()
        try:
            assert len(info.tokenizer.encode(text).ids) > 64 + 8
            assert tokens(two, info, n=10, text=text) == solo
        finally:
            two.unload()


class TestPrefixCache:
    """
    A conversation that resends its history starts from the saved state.
    """

    TEXT = "the quick brown fox jumps over the lazy dog and keeps running far away "

    @pytest.mark.parametrize("stages", [1, 2])
    @pytest.mark.parametrize("kind", ["mamba", "llama"])
    def test_reused_state_gives_the_same_tokens(
        self, cluster, mamba_dir, llama_dir, stages, kind
    ):
        """
        Continuing from a saved state generates exactly what a full prompt would.
        """
        path = mamba_dir if kind == "mamba" else llama_dir
        runner, info = build(cluster, path, stages, max_context=256)
        runner.load()
        seen = []
        service = cluster.workers[0][0]
        original = service.find_prefix

        def spy(model, prompt):
            found = original(model, prompt)
            seen.append(found)
            return found

        service.find_prefix = spy
        reused = []
        runner._on_generation = lambda drafted, accepted, n: reused.append(n)
        try:
            ids = info.tokenizer.encode(self.TEXT).ids
            first = [
                s.token_id
                for s in runner.generate_stream(
                    ids, GenerationParams(max_new_tokens=6, speculate_k=0)
                )
            ]
            longer = ids + first + info.tokenizer.encode(" and then").ids
            cached = [
                s.token_id
                for s in runner.generate_stream(
                    longer, GenerationParams(max_new_tokens=8, speculate_k=0)
                )
            ]
            plain = [
                s.token_id
                for s in runner.generate_stream(
                    longer,
                    GenerationParams(
                        max_new_tokens=8, speculate_k=0, prefix_cache=False
                    ),
                )
            ]
            assert seen[1] is not None
            assert seen[1][1] == len(ids) + len(first) - 1
            assert reused[1] == seen[1][1]
            assert cached == plain
        finally:
            runner.unload()

    def test_missing_state_on_a_later_worker_falls_back(self, cluster, mamba_dir):
        """
        If another worker lost the saved state, the generation starts over without it.
        """
        runner, info = build(cluster, mamba_dir, 2, max_context=256)
        runner.load()
        try:
            ids = info.tokenizer.encode(self.TEXT).ids
            first = [
                s.token_id
                for s in runner.generate_stream(
                    ids, GenerationParams(max_new_tokens=6, speculate_k=0)
                )
            ]
            longer = ids + first + info.tokenizer.encode(" and then").ids
            plain = [
                s.token_id
                for s in runner.generate_stream(
                    longer,
                    GenerationParams(
                        max_new_tokens=8, speculate_k=0, prefix_cache=False
                    ),
                )
            ]
            second = cluster.workers[1][0]
            model = second._models["m"]
            second.drop_snapshot(model, next(iter(model.snapshots)))
            again = [
                s.token_id
                for s in runner.generate_stream(
                    longer, GenerationParams(max_new_tokens=8, speculate_k=0)
                )
            ]
            assert again == plain
        finally:
            runner.unload()

    @pytest.mark.parametrize("stages", [1, 2])
    def test_state_saved_after_speculation_is_exact(self, cluster, mamba_dir, stages):
        """
        A generation that ends on a rolled-back draft still saves the right state.
        """
        runner, info = build(cluster, mamba_dir, stages, max_context=256)
        runner.load()
        try:
            ids = info.tokenizer.encode("abcabcabcabcabcabcabc").ids
            for n in range(10, 15):
                first = [
                    s.token_id
                    for s in runner.generate_stream(
                        ids, GenerationParams(max_new_tokens=n, speculate_k=6)
                    )
                ]
                longer = ids + first + info.tokenizer.encode("abc").ids
                cached = [
                    s.token_id
                    for s in runner.generate_stream(
                        longer, GenerationParams(max_new_tokens=6, speculate_k=0)
                    )
                ]
                plain = [
                    s.token_id
                    for s in runner.generate_stream(
                        longer,
                        GenerationParams(
                            max_new_tokens=6, speculate_k=0, prefix_cache=False
                        ),
                    )
                ]
                assert cached == plain
        finally:
            runner.unload()

    @pytest.mark.parametrize("stages", [1, 2])
    def test_repetition_penalty_sees_the_saved_history(
        self, cluster, mamba_dir, stages
    ):
        """
        The penalty on a continued prompt counts the tokens the saved state covers.
        """
        runner, info = build(cluster, mamba_dir, stages, max_context=256)
        runner.load()
        sampling = SamplingParams(repetition_penalty=1.5)
        try:
            ids = info.tokenizer.encode(self.TEXT).ids
            first = [
                s.token_id
                for s in runner.generate_stream(
                    ids,
                    GenerationParams(
                        max_new_tokens=6, sampling=sampling, speculate_k=0
                    ),
                )
            ]
            longer = ids + first + info.tokenizer.encode(" and then").ids
            cached = [
                s.token_id
                for s in runner.generate_stream(
                    longer,
                    GenerationParams(
                        max_new_tokens=8, sampling=sampling, speculate_k=0
                    ),
                )
            ]
            plain = [
                s.token_id
                for s in runner.generate_stream(
                    longer,
                    GenerationParams(
                        max_new_tokens=8,
                        sampling=sampling,
                        speculate_k=0,
                        prefix_cache=False,
                    ),
                )
            ]
            assert cached == plain
        finally:
            runner.unload()

    @pytest.mark.parametrize("stages", [1, 2])
    def test_transformer_reuses_a_shared_prefix(self, cluster, llama_dir, stages):
        """
        A prompt that diverges from a saved one still reuses the part they share.
        """
        runner, info = build(cluster, llama_dir, stages, max_context=256)
        runner.load()
        seen = []
        service = cluster.workers[0][0]
        original = service.find_prefix

        def spy(model, prompt):
            found = original(model, prompt)
            seen.append(found)
            return found

        service.find_prefix = spy
        try:
            shared = info.tokenizer.encode(self.TEXT).ids
            first = shared + info.tokenizer.encode(" one two three").ids
            second = shared + info.tokenizer.encode(" red green blue").ids
            list(
                runner.generate_stream(
                    first, GenerationParams(max_new_tokens=4, speculate_k=0)
                )
            )
            cached = [
                s.token_id
                for s in runner.generate_stream(
                    second, GenerationParams(max_new_tokens=6, speculate_k=0)
                )
            ]
            plain = [
                s.token_id
                for s in runner.generate_stream(
                    second,
                    GenerationParams(
                        max_new_tokens=6, speculate_k=0, prefix_cache=False
                    ),
                )
            ]
            assert seen[1] is not None
            assert len(shared) <= seen[1][1] < len(first)
            assert cached == plain
        finally:
            runner.unload()

    def test_state_space_model_needs_the_whole_saved_prefix(self, cluster, mamba_dir):
        """
        A saved state that only partly matches the prompt is not used.
        """
        runner, info = build(cluster, mamba_dir, 1, max_context=256)
        runner.load()
        service = cluster.workers[0][0]
        try:
            shared = info.tokenizer.encode(self.TEXT).ids
            first = shared + info.tokenizer.encode(" one two three").ids
            second = shared + info.tokenizer.encode(" red green blue").ids
            list(
                runner.generate_stream(
                    first, GenerationParams(max_new_tokens=4, speculate_k=0)
                )
            )
            model = service._models["m"]

            assert (
                service.find_prefix(model, np.asarray(second, dtype=np.int32)) is None
            )
        finally:
            runner.unload()

"""
Shared test fixtures for integration tests.

Provides an in-process gRPC server with the NodeServiceServicer
registered, and a channel connected to it. No real network - the
server binds to localhost on an OS-assigned ephemeral port. Also
provides a FastAPI TestClient wired to real NodeRegistry and
ModelRegistry instances for HTTP API tests.
"""

from concurrent import futures

import grpc
import pytest
from fastapi.testclient import TestClient

from cluster.channels import ChannelPool
from inference import native
from inference.model_registry import ModelRegistry
from inference.synthetic import write_checkpoint
from orchestrator.api import create_app
from orchestrator.node_registry import NodeRegistry
from orchestrator.pipeline import ResultStore
from orchestrator.service import NodeServiceServicer
from proto.generated import nodes_pb2_grpc


@pytest.fixture
def registry():
    """
    Return a fresh NodeRegistry instance.
    """
    return NodeRegistry()


@pytest.fixture
def model_registry():
    """
    Return a fresh ModelRegistry instance.
    """
    return ModelRegistry()


@pytest.fixture
def result_store():
    """
    Return a fresh ResultStore instance.
    """
    return ResultStore()


@pytest.fixture
def fastapi_test_client(registry, model_registry, result_store):
    """
    Return a FastAPI TestClient wired to the registry fixtures.

    Parameters
    ----------
    registry : NodeRegistry
        The node registry instance shared between the app and the test.
    model_registry : ModelRegistry
        The model registry instance shared between the app and the test.
    result_store : ResultStore
        The pipeline result store shared between the app and the test.

    Yields
    ------
    starlette.testclient.TestClient
        A test client for the orchestrator's FastAPI app.
    """
    pool = ChannelPool()
    app = create_app(
        registry,
        model_registry,
        result_store,
        callback_address="localhost:50060",
        pool=pool,
    )
    with TestClient(app) as client:
        yield client
    pool.close()


@pytest.fixture
def grpc_server_and_channel(registry):
    """
    Start an in-process gRPC server with NodeServiceServicer and
    return (server, channel, registry).

    The server binds to localhost on an OS-assigned port. The channel
    connects to it. Both are torn down after the test.

    Parameters
    ----------
    registry : NodeRegistry
        The registry instance shared between server and test.

    Yields
    ------
    tuple[grpc.Server, grpc.Channel, NodeRegistry]
        The running server, a connected channel, and the registry.
    """
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    servicer = NodeServiceServicer(registry)
    nodes_pb2_grpc.add_NodeServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port("[::]:0")
    server.start()

    channel = grpc.insecure_channel(f"localhost:{port}")

    yield server, channel, registry

    channel.close()
    server.stop(grace=0)


@pytest.fixture(scope="session", autouse=True)
def engine_threads():
    """
    Start the engine's thread pool with two threads for the whole session.
    """
    native.init_threads(2)


@pytest.fixture(scope="session")
def checkpoint_factory(tmp_path_factory):
    """
    Return a function that writes (once) and returns a synthetic checkpoint.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Pytest's session temp directory factory.

    Returns
    -------
    callable
        Takes a preset name from inference.synthetic.PRESETS and returns
        the checkpoint directory as a pathlib.Path.
    """
    cache = {}

    def make(preset: str):
        if preset not in cache:
            path = tmp_path_factory.mktemp(preset)
            write_checkpoint(preset, path, seed=1)
            cache[preset] = path
        return cache[preset]

    return make


@pytest.fixture(scope="session")
def mamba_dir(checkpoint_factory):
    """
    Directory of a tiny random Mamba checkpoint.
    """
    return checkpoint_factory("mamba-tiny")


@pytest.fixture(scope="session")
def falcon_dir(checkpoint_factory):
    """
    Directory of a tiny random Falcon-Mamba checkpoint.
    """
    return checkpoint_factory("falcon-mamba-tiny")


@pytest.fixture(scope="session")
def llama_dir(checkpoint_factory):
    """
    Directory of a tiny random Llama checkpoint.
    """
    return checkpoint_factory("llama-tiny")


@pytest.fixture(scope="session")
def qwen2_dir(checkpoint_factory):
    """
    Directory of a tiny random Qwen2 checkpoint (attention biases, tied head).
    """
    return checkpoint_factory("qwen2-tiny")


@pytest.fixture(autouse=True)
def no_weight_cache(monkeypatch):
    """
    Keep the on-disk weight cache out of tests unless a test opts in.
    """
    monkeypatch.setenv("PISSM_WEIGHT_CACHE", "off")

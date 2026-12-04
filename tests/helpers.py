"""
Helpers shared by tests: free ports and an in-process cluster.

Cluster starts a real orchestrator gRPC server and any number of real
worker services on loopback, registers the workers in the node registry,
and exposes the FastAPI app, so integration tests exercise the same code
paths as a running cluster without separate processes.
"""

import socket
from concurrent import futures

import grpc

from cluster.channels import ChannelPool, server_options
from orchestrator.api import HttpSettings
from orchestrator.server import create_server
from proto.generated import inference_pb2_grpc
from worker.service import WorkerLimits, WorkerService


def free_port() -> int:
    """
    Find an unused loopback TCP port.

    Returns
    -------
    int
        A port number that was free a moment ago.
    """
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class Cluster:
    """
    An in-process orchestrator with N workers.

    Parameters
    ----------
    n_workers : int
        Number of worker services to start.
    http_settings : HttpSettings or None
        HTTP settings for the orchestrator app.
    limits : WorkerLimits or None
        Limits applied to every worker.
    ram_mb : int
        Available RAM each worker reports to the registry.
    """

    def __init__(
        self,
        n_workers: int = 1,
        http_settings: HttpSettings | None = None,
        limits: WorkerLimits | None = None,
        ram_mb: int = 4000,
    ) -> None:
        self.orch_port = free_port()
        (
            self.server,
            self.registry,
            self.model_registry,
            self.stop_event,
            self.result_store,
            self.app,
            self.pool,
        ) = create_server(
            port=self.orch_port,
            http_settings=http_settings,
            callback_host="127.0.0.1",
            bind="127.0.0.1",
        )
        for manifest in self.model_registry.list_models():
            self.model_registry.delete(manifest.name)
        self.server.start()

        self.workers = []
        for i in range(n_workers):
            port = free_port()
            pool = ChannelPool()
            service = WorkerService(f"w{i}", pool, limits or WorkerLimits())
            server = grpc.server(
                futures.ThreadPoolExecutor(8),
                options=server_options(),
            )
            inference_pb2_grpc.add_InferenceServiceServicer_to_server(service, server)
            inference_pb2_grpc.add_PipelineCallbackServiceServicer_to_server(
                service.callbacks, server
            )
            server.add_insecure_port(f"127.0.0.1:{port}")
            server.start()
            self.registry.update_node(
                f"w{i}",
                "127.0.0.1",
                ram_mb,
                ram_mb * 2,
                4,
                "x86_64",
                "Linux",
                "1",
                inference_port=port,
            )
            self.workers.append((service, server, pool, port))

    def stop_worker(self, index: int) -> None:
        """
        Stop one worker's gRPC server abruptly, as if it crashed.

        Parameters
        ----------
        index : int
            Worker index.
        """
        service, server, _, _ = self.workers[index]
        server.stop(0)
        service.shutdown()

    def close(self) -> None:
        """
        Stop every server and release every model.
        """
        for service, server, pool, _ in self.workers:
            server.stop(0)
            service.shutdown()
            pool.close()
        self.server.stop(0)
        self.pool.close()

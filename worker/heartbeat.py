"""
Heartbeat client for worker nodes.

Periodically sends gRPC heartbeats to the orchestrator, reporting
the node's identity and hardware state. Handles server unavailability
gracefully by logging warnings and retrying on the next interval.
"""

import logging
import threading
import time

import grpc

from proto.generated import nodes_pb2, nodes_pb2_grpc
from worker.system_info import (
    get_arch,
    get_available_ram_mb,
    get_cpu_count,
    get_ip_address,
    get_os_name,
    get_os_version,
    get_total_ram_mb,
)

logger = logging.getLogger(__name__)


class HeartbeatClient:
    """
    Periodically sends heartbeats to the orchestrator over gRPC.

    Parameters
    ----------
    orchestrator_address : str
        Address of the orchestrator gRPC server (host:port).
    node_id : str
        This node's unique identifier.
    interval_s : float
        Seconds between heartbeats.
    inference_port : int
        gRPC port on which this node's InferenceService is listening.
        Reported to the orchestrator so it can open WorkerClient connections.
    ip_address : str or None
        Explicit IP address to report instead of auto-detecting one.
        Useful when a node has both Ethernet and Wi-Fi active and
        auto-detection doesn't pick the interface actually connected
        to the cluster.
    memory_cap_mb : int or None
        Memory budget of this worker. The available memory reported to the
        orchestrator never exceeds it, so a shard is planned only where the
        worker will admit it.
    """

    def __init__(
        self,
        orchestrator_address: str,
        node_id: str,
        interval_s: float = 2.0,
        inference_port: int = 0,
        ip_address: str | None = None,
        memory_cap_mb: int | None = None,
    ) -> None:
        self._orchestrator_address = orchestrator_address
        self._node_id = node_id
        self._interval_s = interval_s
        self._inference_port = inference_port
        self._ip_address_override = ip_address
        self._memory_cap_mb = memory_cap_mb
        self._stop_event = threading.Event()
        self._thread = None
        self._channel = None
        self._consecutive_failures = 0

    def _available_ram_mb(self) -> int:
        """
        Memory to offer the orchestrator, in megabytes.

        Returns
        -------
        int
            Available memory, capped by the worker's budget when one is set.
        """
        available = get_available_ram_mb()
        if self._memory_cap_mb:
            return min(available, self._memory_cap_mb)
        return available

    @property
    def is_running(self) -> bool:
        """
        Whether the heartbeat loop is currently active.
        """
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """
        Start the heartbeat loop in a background thread.
        """
        self._stop_event.clear()
        self._channel = grpc.insecure_channel(self._orchestrator_address)
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Heartbeat client started for node '%s' -> %s (interval=%.1fs)",
            self._node_id,
            self._orchestrator_address,
            self._interval_s,
        )

    def stop(self) -> None:
        """
        Stop the heartbeat loop and close the gRPC channel.
        """
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval_s + 1.0)
            self._thread = None
        if self._channel is not None:
            self._channel.close()
            self._channel = None
        logger.info("Heartbeat client stopped for node '%s'", self._node_id)

    def _reconnect(self) -> nodes_pb2_grpc.NodeServiceStub:
        """
        Replace the gRPC channel with a fresh one and return its stub.

        A channel that has gone into TRANSIENT_FAILURE (e.g. the
        orchestrator restarted) manages its own reconnect backoff
        internally, which can take a while to escalate. Opening a new
        channel on every failed attempt forces a genuine connection
        attempt on our own interval instead of waiting on grpc's
        internal backoff schedule.
        """
        self._channel.close()
        self._channel = grpc.insecure_channel(self._orchestrator_address)
        return nodes_pb2_grpc.NodeServiceStub(self._channel)

    def _heartbeat_loop(self) -> None:
        """
        Internal loop that sends heartbeats at the configured interval.

        Handles gRPC errors gracefully by logging and retrying on the
        next interval. Never crashes. Respects interval updates from
        the orchestrator's response.

        Repeated failures (e.g. the orchestrator being down) are logged
        once at the start of the outage and once on recovery, rather
        than on every retry - a dead orchestrator would otherwise flood
        the terminal with one multi-line gRPC traceback every interval.
        The node ID is omitted from these messages since a given
        process only ever heartbeats for one node.
        """
        stub = nodes_pb2_grpc.NodeServiceStub(self._channel)

        while not self._stop_event.is_set():
            try:
                request = nodes_pb2.HeartbeatRequest(
                    node_id=self._node_id,
                    ip_address=get_ip_address(self._ip_address_override),
                    available_ram_mb=self._available_ram_mb(),
                    total_ram_mb=get_total_ram_mb(),
                    cpu_count=get_cpu_count(),
                    arch=get_arch(),
                    os_name=get_os_name(),
                    os_version=get_os_version(),
                    timestamp=int(time.time()),
                    inference_port=self._inference_port,
                )
                response = stub.Heartbeat(request, timeout=self._interval_s)

                if response.heartbeat_interval_ms > 0:
                    new_interval = response.heartbeat_interval_ms / 1000.0
                    if new_interval != self._interval_s:
                        logger.info(
                            "Heartbeat interval adjusted to %.1fs",
                            new_interval,
                        )
                        self._interval_s = new_interval

                if self._consecutive_failures > 0:
                    logger.info(
                        "Heartbeat recovered after %d failed attempt(s)",
                        self._consecutive_failures,
                    )
                self._consecutive_failures = 0

                logger.debug(
                    "Heartbeat sent, acknowledged=%s",
                    response.acknowledged,
                )

            except grpc.RpcError as e:
                self._consecutive_failures += 1
                if self._consecutive_failures == 1:
                    logger.warning("Heartbeat failed: %s", e.code().name)
                else:
                    logger.debug(
                        "Heartbeat still failing (%d attempts): %s: %s",
                        self._consecutive_failures,
                        e.code().name,
                        e.details(),
                    )
                stub = self._reconnect()

            self._stop_event.wait(timeout=self._interval_s)

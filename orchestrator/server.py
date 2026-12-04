"""
Orchestrator process entry point.

Starts the gRPC server with the NodeServiceServicer, launches a
background reaper thread that periodically marks unresponsive nodes
as unavailable, and serves the FastAPI HTTP API (consumed by the TUI
and WebUI) in the same process. The gRPC server runs on its own
thread pool; the HTTP API runs under uvicorn as the main blocking
call.
"""

import argparse
import logging
import signal
import threading
from concurrent import futures
from pathlib import Path

import grpc
import uvicorn

from cluster.channels import DEFAULT_MAX_MESSAGE_BYTES, ChannelPool, server_options
from cluster.logs import configure_logging
from inference.manifest import ManifestError, load_manifest
from inference.model_registry import ModelRegistry
from orchestrator.api import DEV_ORIGINS, HttpSettings, create_app
from orchestrator.config import (
    DEFAULT_GRPC_PORT,
    DEFAULT_HEARTBEAT_INTERVAL_S,
    DEFAULT_HTTP_PORT,
    DEFAULT_MISSED_HEARTBEATS_THRESHOLD,
    DEFAULT_REAPER_INTERVAL_S,
)
from orchestrator.node_registry import NodeRegistry
from orchestrator.pipeline import PipelineCallbackServicer, ResultStore
from orchestrator.service import NodeServiceServicer
from proto.generated import inference_pb2_grpc, nodes_pb2_grpc
from worker.system_info import get_ip_address

logger = logging.getLogger(__name__)


def _get_local_ip() -> str:
    """
    Return this machine's LAN-facing IP address.

    Delegates to worker.system_info.get_ip_address(), which prefers a
    wired interface over Wi-Fi when both are present. This matters
    here because the resulting address is what workers use to deliver
    pipeline results back to this orchestrator - if it resolved to a
    Wi-Fi address on a machine where Ethernet is the intended cluster
    link, every result delivery would go over Wi-Fi regardless of how
    the workers themselves are reached.

    Returns
    -------
    str
        The node's IPv4 address as a dotted-quad string.
    """
    return get_ip_address()


def register_existing_manifests(
    model_registry: ModelRegistry, manifests_dir: Path
) -> None:
    """
    Auto-register every manifest found in a directory at startup.

    Lets a user drop a checkpoint's manifest into `manifests/` and have
    it show up already registered, without a manual submission step.
    Invalid manifests are logged and skipped rather than failing
    orchestrator startup.

    Parameters
    ----------
    model_registry : ModelRegistry
        The registry to populate.
    manifests_dir : Path
        Directory to scan for `*.yaml` manifest files.
    """
    if not manifests_dir.is_dir():
        return

    for path in sorted(manifests_dir.glob("*.yaml")):
        try:
            manifest = load_manifest(str(path))
            model_registry.register(manifest)
            logger.info("Auto-registered model '%s' from %s", manifest.name, path)
        except (ManifestError, ValueError) as err:
            logger.warning("Skipping manifest %s: %s", path, err)


def run_reaper(registry, interval_s, stop_event):
    """
    Background loop that periodically reaps stale nodes.

    Runs until ``stop_event`` is set. On each cycle, calls
    ``registry.reap_stale_nodes()`` and logs any nodes that
    were marked unavailable.

    Parameters
    ----------
    registry : NodeRegistry
        The registry to check for stale nodes.
    interval_s : float
        Seconds between reaper cycles.
    stop_event : threading.Event
        Set this event to stop the reaper loop.
    """
    while not stop_event.is_set():
        reaped = registry.reap_stale_nodes()
        for node_id in reaped:
            logger.warning("Node '%s' marked unavailable (missed heartbeats)", node_id)
        stop_event.wait(timeout=interval_s)


def create_server(
    port: int = DEFAULT_GRPC_PORT,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    missed_threshold: int = DEFAULT_MISSED_HEARTBEATS_THRESHOLD,
    reaper_interval_s: float = DEFAULT_REAPER_INTERVAL_S,
    max_workers: int = 16,
    callback_host: str | None = None,
    http_settings: HttpSettings | None = None,
    manifests_dir: Path | None = None,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    bind: str = "[::]",
):
    """
    Create the orchestrator's gRPC server and HTTP app.

    Registers NodeService (heartbeats) and PipelineCallbackService
    (results and load reports) on one authenticated gRPC server, and
    builds a FastAPI app over the same registries. Manifests found in
    the manifests directory are registered before the app is built.

    Parameters
    ----------
    port : int
        The gRPC port. Zero binds an ephemeral port, reported through
        the returned address.
    heartbeat_interval_s : float
        Expected heartbeat interval.
    missed_threshold : int
        Missed heartbeats before a node is marked unavailable.
    reaper_interval_s : float
        Seconds between reaper cycles.
    max_workers : int
        gRPC handler threads.
    callback_host : str or None
        Address workers use to reach this server. Defaults to this
        machine's LAN address.
    http_settings : HttpSettings or None
        HTTP limits.
    manifests_dir : pathlib.Path or None
        Directory of manifests to auto-register. Defaults to the
        repository's manifests directory.
    max_message_bytes : int
        Largest gRPC message accepted or sent.
    bind : str
        Address the gRPC server binds to.

    Returns
    -------
    tuple
        The gRPC server (not started), node registry, model registry,
        reaper stop event, result store, FastAPI app and channel pool.
    """
    registry = NodeRegistry(
        heartbeat_interval_s=heartbeat_interval_s, missed_threshold=missed_threshold
    )
    model_registry = ModelRegistry()
    register_existing_manifests(
        model_registry,
        manifests_dir or Path(__file__).resolve().parent.parent / "manifests",
    )
    servicer = NodeServiceServicer(
        registry, heartbeat_interval_ms=int(heartbeat_interval_s * 1000)
    )
    result_store = ResultStore()
    callback_servicer = PipelineCallbackServicer(result_store)
    server = grpc.server(
        futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="pissm-rpc"
        ),
        options=server_options(max_message_bytes),
        maximum_concurrent_rpcs=max_workers * 8,
    )
    nodes_pb2_grpc.add_NodeServiceServicer_to_server(servicer, server)
    inference_pb2_grpc.add_PipelineCallbackServiceServicer_to_server(
        callback_servicer, server
    )
    bound = server.add_insecure_port(f"{bind}:{port}")
    stop_event = threading.Event()
    pool = ChannelPool(max_message_bytes)
    callback_address = f"{callback_host or _get_local_ip()}:{bound}"
    app = create_app(
        registry, model_registry, result_store, callback_address, pool, http_settings
    )
    return server, registry, model_registry, stop_event, result_store, app, pool


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command line parser.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser(description="PiSSM Orchestrator")
    parser.add_argument("--port", type=int, default=DEFAULT_GRPC_PORT, help="gRPC port")
    parser.add_argument(
        "--http-port", type=int, default=DEFAULT_HTTP_PORT, help="HTTP API port"
    )
    parser.add_argument("--http-host", default="0.0.0.0", help="HTTP bind address")
    parser.add_argument("--bind", default="[::]", help="gRPC bind address")
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=DEFAULT_HEARTBEAT_INTERVAL_S,
        help="Expected heartbeat interval in seconds",
    )
    parser.add_argument(
        "--missed-threshold",
        type=int,
        default=DEFAULT_MISSED_HEARTBEATS_THRESHOLD,
        help="Missed heartbeats before a node is marked unavailable",
    )
    parser.add_argument(
        "--reaper-interval",
        type=float,
        default=DEFAULT_REAPER_INTERVAL_S,
        help="Seconds between reaper cycles",
    )
    parser.add_argument(
        "--callback-host",
        default="",
        help="Address workers use to reach this server (default: auto-detected LAN IP)",
    )
    parser.add_argument(
        "--log-format",
        choices=("text", "json"),
        default="text",
        help="Log format: text, or one JSON object per line",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=None,
        help="Allowed browser origin (repeatable). Default: local development origins",
    )
    parser.add_argument(
        "--max-recoveries",
        type=int,
        default=1,
        help="Times a generation may resume on the remaining nodes after a worker is lost",
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=4, help="Generations that may run at once"
    )
    parser.add_argument(
        "--max-message-mb",
        type=int,
        default=DEFAULT_MAX_MESSAGE_BYTES // (1024 * 1024),
        help="Largest gRPC message accepted",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Refuse repo-id checkpoints and tokenizers (for air-gapped clusters)",
    )
    return parser


def main():
    """
    Entry point for the orchestrator process.

    Starts the gRPC server and reaper in the background, then runs the
    HTTP API under uvicorn as the blocking call. Once uvicorn returns
    after SIGINT or SIGTERM, the gRPC server and reaper stop too.
    """
    args = build_parser().parse_args()
    configure_logging(args.log_format, args.log_level)
    settings = HttpSettings(
        cors_origins=args.cors_origin or list(DEV_ORIGINS),
        max_concurrent_generations=args.max_concurrent,
        allow_download=not args.no_download,
        max_recoveries=args.max_recoveries,
    )

    server, registry, _models, stop_event, _, app, pool = create_server(
        port=args.port,
        heartbeat_interval_s=args.heartbeat_interval,
        missed_threshold=args.missed_threshold,
        reaper_interval_s=args.reaper_interval,
        callback_host=args.callback_host or None,
        http_settings=settings,
        max_message_bytes=args.max_message_mb * 1024 * 1024,
        bind=args.bind,
    )
    server.start()
    logger.info("Orchestrator gRPC server started on port %d", args.port)
    logger.info(
        "Heartbeat interval=%.1fs, missed threshold=%d, timeout=%.1fs",
        args.heartbeat_interval,
        args.missed_threshold,
        registry.timeout_s,
    )
    threading.Thread(
        target=run_reaper,
        args=(registry, args.reaper_interval, stop_event),
        daemon=True,
    ).start()
    logger.info(
        "Orchestrator HTTP API starting on %s:%d", args.http_host, args.http_port
    )
    # uvicorn re-raises the signal it handled once it has shut down, which
    # would kill this process before the cleanup below. Leaving an ignoring
    # handler installed makes that re-raise harmless.
    signal.signal(signal.SIGTERM, lambda signum, frame: None)
    signal.signal(signal.SIGINT, lambda signum, frame: None)
    try:
        uvicorn.run(
            app,
            host=args.http_host,
            port=args.http_port,
            log_level="info",
            access_log=False,
        )
    finally:
        stop_event.set()
        server.stop(grace=5).wait()
        pool.close()
        logger.info("Orchestrator stopped")


if __name__ == "__main__":
    main()

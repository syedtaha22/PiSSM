"""
Worker daemon entry point.

Starts the heartbeat client, which keeps this node registered with the
orchestrator, and the gRPC server that hosts the InferenceService. On
SIGINT or SIGTERM the node stops heartbeating first, so the orchestrator
stops routing to it, then drains in-flight calls and frees its models.
"""

import argparse
import logging
import signal
import threading
from concurrent import futures

import grpc

from cluster.channels import DEFAULT_MAX_MESSAGE_BYTES, ChannelPool, server_options
from cluster.logs import configure_logging
from inference import native
from orchestrator.config import DEFAULT_HEARTBEAT_INTERVAL_S
from proto.generated import inference_pb2_grpc
from worker.heartbeat import HeartbeatClient
from worker.service import WorkerLimits, WorkerService
from worker.system_info import get_node_id

logger = logging.getLogger(__name__)

DEFAULT_INFERENCE_PORT = 50052
RESERVED_RPC_THREADS = 16
CONCURRENCY_FACTOR = 4


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command line parser.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser(description="PiSSM Worker Daemon")
    parser.add_argument(
        "--orchestrator", required=True, help="Orchestrator address (host:port)"
    )
    parser.add_argument("--node-id", default=None, help="Node ID (default: hostname)")
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=DEFAULT_HEARTBEAT_INTERVAL_S,
        help="Seconds between heartbeats",
    )
    parser.add_argument(
        "--inference-port",
        type=int,
        default=DEFAULT_INFERENCE_PORT,
        help="gRPC port to serve on",
    )
    parser.add_argument(
        "--ip",
        default=None,
        help="Address to report to the orchestrator (default: auto-detected, wired preferred)",
    )
    parser.add_argument(
        "--bind", default="[::]", help="Address to bind the gRPC server to"
    )
    parser.add_argument(
        "--threads", type=int, default=0, help="Engine threads (default: all CPUs)"
    )
    parser.add_argument(
        "--memory-budget-mb",
        type=int,
        default=0,
        help="Most memory shards and sessions may reserve (default: 80 percent of RAM)",
    )
    parser.add_argument(
        "--session-ttl", type=float, default=300.0, help="Idle session timeout (s)"
    )
    parser.add_argument(
        "--max-context",
        type=int,
        default=4096,
        help="Longest context a session may use",
    )
    parser.add_argument(
        "--max-sessions", type=int, default=32, help="Most sessions per shard"
    )
    parser.add_argument(
        "--snapshot-mb",
        type=int,
        default=64,
        help="Memory for saved session states that repeated prompt prefixes start from "
        "(0 disables)",
    )
    parser.add_argument(
        "--max-message-mb",
        type=int,
        default=DEFAULT_MAX_MESSAGE_BYTES // (1024 * 1024),
        help="Largest gRPC message accepted",
    )
    parser.add_argument(
        "--batch-window-ms",
        type=float,
        default=4.0,
        help="Time to wait for other sessions' decode steps so they share one pass (0 disables)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Refuse repo-id checkpoints (for nodes without internet access)",
    )
    parser.add_argument(
        "--log-format",
        choices=("text", "json"),
        default="text",
        help="Log format: text, or one JSON object per line",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser


def main() -> None:
    """
    Entry point for the worker daemon process.
    """
    args = build_parser().parse_args()
    configure_logging(args.log_format, args.log_level)

    threads = native.init_threads(args.threads)
    node_id = args.node_id if args.node_id else get_node_id()
    max_message = args.max_message_mb * 1024 * 1024

    pool = ChannelPool(max_message)
    service = WorkerService(
        node_id,
        pool,
        WorkerLimits(
            memory_budget_mb=args.memory_budget_mb,
            session_ttl_s=args.session_ttl,
            max_context=args.max_context,
            max_sessions=args.max_sessions,
            max_generations=args.max_sessions,
            snapshot_mb=args.snapshot_mb,
            allow_download=not args.no_download,
            batch_window_ms=args.batch_window_ms,
        ),
    )
    # Every generation holds a thread for its whole duration, so threads beyond that
    # number stay free for the unary calls and result deliveries the generations wait on.
    rpc_threads = args.max_sessions + RESERVED_RPC_THREADS
    server = grpc.server(
        futures.ThreadPoolExecutor(
            max_workers=rpc_threads, thread_name_prefix="pissm-rpc"
        ),
        options=server_options(max_message),
        maximum_concurrent_rpcs=rpc_threads * CONCURRENCY_FACTOR,
    )
    inference_pb2_grpc.add_InferenceServiceServicer_to_server(service, server)
    inference_pb2_grpc.add_PipelineCallbackServiceServicer_to_server(
        service.callbacks, server
    )
    server.add_insecure_port(f"{args.bind}:{args.inference_port}")

    heartbeat = HeartbeatClient(
        orchestrator_address=args.orchestrator,
        node_id=node_id,
        interval_s=args.heartbeat_interval,
        inference_port=args.inference_port,
        ip_address=args.ip,
        memory_cap_mb=args.memory_budget_mb or None,
    )
    server.start()
    heartbeat.start()
    logger.info(
        "Worker '%s' serving on port %d (engine %s, %d threads, orchestrator %s)",
        node_id,
        args.inference_port,
        native.simd_name(),
        threads,
        args.orchestrator,
    )

    shutdown = threading.Event()

    def handle_signal(signum, frame):
        logger.info("Received signal %d, draining", signum)
        shutdown.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    shutdown.wait()

    heartbeat.stop()
    server.stop(grace=10).wait()
    service.shutdown()
    pool.close()
    native.get_lib().pissm_shutdown()
    logger.info("Worker stopped")


if __name__ == "__main__":
    main()

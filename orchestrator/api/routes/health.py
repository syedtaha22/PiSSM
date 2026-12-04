"""
Liveness, readiness, cluster health and metrics routes.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import grpc
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse

from cluster.channels import ChannelPool
from orchestrator.api.settings import VERSION
from orchestrator.node_registry import NodeRegistry
from proto.generated import inference_pb2 as pb


def register_health_routes(
    app: FastAPI, registry: NodeRegistry, pool: ChannelPool, metrics
) -> None:
    """
    Add the probe, cluster health and metrics routes.

    Parameters
    ----------
    app : FastAPI
        The application.
    registry : NodeRegistry
        Live node registry.
    pool : ChannelPool
        Persistent channels to workers.
    metrics : Metrics
        Metrics registry rendered by /metrics.
    """
    started_at = time.monotonic()

    @app.get("/health/live")
    def health_live() -> dict:
        """
        Liveness probe: the process is running.
        """
        return {
            "status": "ok",
            "version": VERSION,
            "uptime_s": int(time.monotonic() - started_at),
        }

    @app.get("/health/ready")
    def health_ready():
        """
        Readiness probe: at least one worker is available.
        """
        count = len(registry.list_nodes(status_filter="available"))
        body = {"status": "ready" if count else "no_workers", "available_nodes": count}
        return JSONResponse(body, status_code=200 if count else 503)

    def poll_workers() -> list:
        """
        Ask every available worker for its health, concurrently.

        Returns
        -------
        list[dict]
            One entry per worker, with an error field if it did not answer.
        """
        nodes = registry.list_nodes(status_filter="available")

        def ask(node):
            addr = f"{node.ip_address}:{node.inference_port}"
            try:
                h = pool.inference(addr).Health(pb.HealthRequest(), timeout=2)
            except grpc.RpcError as err:
                return {"node_id": node.node_id, "error": err.code().name}
            return {
                "node_id": h.node_id,
                "rss_mb": h.rss_mb,
                "available_ram_mb": h.available_ram_mb,
                "uptime_s": h.uptime_s,
                "engine": h.engine,
                "threads": h.threads,
                "models": [
                    {
                        "model_name": m.model_name,
                        "state": m.state,
                        "error": m.error_message,
                        "layer_start": m.layer_start,
                        "layer_end": m.layer_end,
                        "weights_mb": m.weights_mb,
                        "sessions": m.sessions,
                        "max_sessions": m.max_sessions,
                        "steps_total": m.steps_total,
                        "tokens_total": m.tokens_total,
                    }
                    for m in h.models
                ],
            }

        if not nodes:
            return []
        with ThreadPoolExecutor(max_workers=min(8, len(nodes))) as ex:
            return list(ex.map(ask, nodes))

    @app.get("/cluster/health")
    async def cluster_health() -> list[dict]:
        """
        Resource use and model state reported by every available worker.
        """
        return await run_in_threadpool(poll_workers)

    @app.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        """
        Metrics in Prometheus text format.
        """
        workers = await run_in_threadpool(poll_workers)
        gauges: dict = {
            "pissm_nodes_available": len(
                registry.list_nodes(status_filter="available")
            ),
            "pissm_uptime_seconds": int(time.monotonic() - started_at),
        }
        rss, sessions = [], []
        for w in workers:
            if "error" in w:
                continue
            rss.append(({"node": w["node_id"]}, w["rss_mb"]))
            sessions.append(
                ({"node": w["node_id"]}, sum(m["sessions"] for m in w["models"]))
            )
        gauges["pissm_worker_rss_mb"] = rss
        gauges["pissm_worker_sessions"] = sessions
        return PlainTextResponse(
            metrics.render(gauges), media_type="text/plain; version=0.0.4"
        )

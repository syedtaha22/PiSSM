"""
Assembly of the orchestrator's FastAPI application.

Exposes the node registry, the model registry, generation and the live dispatch topology
over HTTP, so the WebUI and other clients integrate against a single interface without
speaking gRPC. The app runs in the same process as the gRPC server and shares its
registries and result store.

Operational limits: request bodies and prompt, token and stop-string counts are bounded,
concurrent generations are capped and overflow is answered with 429, and CORS is restricted
to configured origins.

Model loading is decoupled from inference: POST /models/{name}/load starts dispatch and
shard loading in a background thread and GET /models/{name}/status reports progress.
POST /infer loads a model on demand if it has not been preloaded.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from cluster.channels import ChannelPool
from cluster.results import ResultStore
from inference.model_registry import ModelRegistry
from orchestrator.api.generation import GenerationService
from orchestrator.api.metrics import Metrics
from orchestrator.api.models import ModelManager
from orchestrator.api.routes.cluster import register_cluster_routes
from orchestrator.api.routes.health import register_health_routes
from orchestrator.api.routes.infer import register_infer_route
from orchestrator.api.settings import HttpSettings
from orchestrator.node_registry import NodeRegistry
from orchestrator.openai_compat import OpenAIContext, register_openai

logger = logging.getLogger(__name__)


def create_app(
    registry: NodeRegistry,
    model_registry: ModelRegistry,
    result_store: ResultStore,
    callback_address: str,
    pool: ChannelPool,
    settings: HttpSettings | None = None,
) -> FastAPI:
    """
    Build the orchestrator's FastAPI application.

    Parameters
    ----------
    registry : NodeRegistry
        Live node registry.
    model_registry : ModelRegistry
        Registered model manifests.
    result_store : ResultStore
        Result store shared with the callback servicer.
    callback_address : str
        Address workers use to reach the callback service.
    pool : ChannelPool
        Persistent channels to workers.
    settings : HttpSettings or None
        Limits.

    Returns
    -------
    FastAPI
        The configured application.
    """
    cfg = settings or HttpSettings()
    metrics = Metrics()
    app = FastAPI(title="PiSSM Orchestrator API", docs_url=None, redoc_url=None)
    app.state.metrics = metrics
    app.state.pool = pool

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        """
        Reject request bodies larger than the configured limit.
        """
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > cfg.max_body_bytes:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    models = ModelManager(
        registry, model_registry, result_store, callback_address, pool, cfg, metrics
    )
    generation = GenerationService(models, model_registry, cfg, metrics)
    app.state.slots = generation.slots

    register_openai(
        app,
        OpenAIContext(
            model_registry=model_registry,
            get_ready_state=models.get_ready_state,
            run=generation.run,
            acquire_slot=generation.acquire_counted,
            release_slot=generation.release_slot,
            max_new_tokens=cfg.max_new_tokens,
            max_prompt_chars=cfg.max_prompt_chars,
            on_error=lambda err: metrics.inc("pissm_generation_errors_total"),
        ),
    )
    register_health_routes(app, registry, pool, metrics)
    register_cluster_routes(app, registry, model_registry, models)
    register_infer_route(app, generation, metrics)

    @asynccontextmanager
    async def lifespan(_app):
        """
        Free loaded models when the HTTP server stops.
        """
        yield
        await run_in_threadpool(models.shutdown)

    app.router.lifespan_context = lifespan

    dashboard_dir = Path(__file__).resolve().parents[2] / "dashboard" / "out"
    if dashboard_dir.is_dir():
        app.mount(
            "/", StaticFiles(directory=dashboard_dir, html=True), name="dashboard"
        )
    else:
        logger.warning(
            "Dashboard build not found at %s - WebUI will not be served. "
            "Run `npm run build` in dashboard/ to generate it.",
            dashboard_dir,
        )
    return app

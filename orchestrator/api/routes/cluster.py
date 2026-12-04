"""
Routes for nodes, models and the dispatch topology.
"""

import os
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException

from inference.checkpoint import allowed_roots
from inference.manifest import ManifestError, manifest_from_dict
from inference.model_registry import ModelRegistry
from orchestrator.api.models import ModelManager
from orchestrator.api.schemas import ModelSubmission
from orchestrator.api.views import manifest_to_dict, node_to_dict, status_body
from orchestrator.node_registry import NodeRegistry


def register_cluster_routes(
    app: FastAPI,
    registry: NodeRegistry,
    model_registry: ModelRegistry,
    models: ModelManager,
) -> None:
    """
    Add the node, model and topology routes.

    Parameters
    ----------
    app : FastAPI
        The application.
    registry : NodeRegistry
        Live node registry.
    model_registry : ModelRegistry
        Registered model manifests.
    models : ModelManager
        Model lifecycle.
    """

    @app.get("/nodes")
    def get_nodes() -> list[dict]:
        """
        List all known worker nodes with their status.
        """
        return [node_to_dict(node) for node in registry.list_nodes()]

    @app.get("/models")
    def get_models() -> list[dict]:
        """
        List all registered model manifests.
        """
        return [manifest_to_dict(m) for m in model_registry.list_models()]

    @app.post("/models", status_code=201)
    def submit_model(submission: ModelSubmission) -> dict:
        """
        Validate and register a model manifest.

        Raises
        ------
        HTTPException
            400 if the YAML or manifest is invalid, 409 if the name is
            already registered.
        """
        try:
            data = yaml.safe_load(submission.manifest_yaml)
        except yaml.YAMLError as err:
            raise HTTPException(status_code=400, detail=f"Invalid YAML: {err}")
        if not isinstance(data, dict):
            raise HTTPException(
                status_code=400, detail="Manifest must be a YAML mapping"
            )
        try:
            manifest = manifest_from_dict(data)
        except ManifestError as err:
            raise HTTPException(status_code=400, detail=str(err))
        roots = allowed_roots()
        if os.path.isdir(manifest.checkpoint) and roots:
            resolved = Path(manifest.checkpoint).resolve()
            if not any(resolved == r or r in resolved.parents for r in roots):
                raise HTTPException(
                    status_code=400,
                    detail="checkpoint path is outside the allowed model roots",
                )
        try:
            model_registry.register(manifest)
        except ValueError as err:
            raise HTTPException(status_code=409, detail=str(err))
        return manifest_to_dict(manifest)

    @app.delete("/models/{name}")
    def delete_model(name: str) -> dict:
        """
        Unregister a model and free it on the workers if it is loaded.

        Raises
        ------
        HTTPException
            404 if the model is not registered.
        """
        if model_registry.get(name) is None:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        state = models.remove(name)
        if state is not None:
            models.unload_state(state)
        model_registry.delete(name)
        return {"deleted": name}

    @app.post("/models/{name}/load")
    def load_model(name: str) -> dict:
        """
        Start (or report on) loading a model onto the workers.

        Idempotent: a load already in progress or complete is reported,
        not repeated.

        Raises
        ------
        HTTPException
            404 if the model is not registered.
        """
        manifest = model_registry.get(name)
        if manifest is None:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        return status_body(models.ensure_loading_started(manifest))

    @app.post("/models/{name}/redistribute")
    def redistribute_model(name: str) -> dict:
        """
        Re-plan a model across the currently available nodes.

        Frees the old shards first (unreachable workers are skipped),
        then dispatches again against the live registry.

        Raises
        ------
        HTTPException
            404 if the model is not registered, 400 if it was never
            loaded, 409 if it is still loading.
        """
        manifest = model_registry.get(name)
        if manifest is None:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        state = models.take_for_redistribution(name)
        models.unload_state(state)
        return status_body(models.ensure_loading_started(manifest))

    @app.get("/models/{name}/status")
    def get_model_status(name: str) -> dict:
        """
        Report a model's load status: not_loaded, loading, ready or error.

        Raises
        ------
        HTTPException
            404 if the model is not registered.
        """
        if model_registry.get(name) is None:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        return status_body(models.state(name))

    @app.get("/topology")
    def get_topology() -> dict:
        """
        The dispatch plan of the loading or loaded model.

        Returns
        -------
        dict
            model_name and assignments, each with node_id, ip_address,
            layer range, first and last flags, and estimated_mb.
        """
        active = models.active()
        if not active:
            return {"model_name": None, "assignments": []}
        name, state = active[0]
        return {
            "model_name": name,
            "quant": state.plan.quant,
            "max_context": state.plan.max_context,
            "assignments": [
                {
                    "node_id": a.node_id,
                    "ip_address": a.ip_address,
                    "layer_start": a.layer_start,
                    "layer_end": a.layer_end,
                    "is_first": a.is_first,
                    "is_last": a.is_last,
                    "estimated_mb": a.estimated_mb,
                }
                for a in state.plan.assignments
            ],
        }

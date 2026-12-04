"""
Per-model load state and the JSON views of nodes, manifests and model status.
"""

from dataclasses import asdict, dataclass

from inference.manifest import ModelManifest
from orchestrator.dispatch import DispatchPlan
from orchestrator.models import ModelInfo, describe_local
from orchestrator.node_registry import NodeInfo
from orchestrator.pipeline import PipelineRunner


@dataclass
class ModelState:
    """
    Dispatch and load progress of one model.

    Parameters
    ----------
    status : str
        "loading", "ready" or "error".
    plan : DispatchPlan or None
        The dispatch plan, known once planning succeeds.
    info : ModelInfo or None
        Resolved spec and tokenizer.
    runner : PipelineRunner or None
        The loaded pipeline, once ready.
    error : str or None
        Failure description for "error".
    """

    status: str
    plan: DispatchPlan | None = None
    info: ModelInfo | None = None
    runner: PipelineRunner | None = None
    error: str | None = None


def node_to_dict(node: NodeInfo) -> dict:
    """
    Convert a NodeInfo into a JSON-serializable dict.

    Parameters
    ----------
    node : NodeInfo
        The node snapshot.

    Returns
    -------
    dict
        All node fields.
    """
    return asdict(node)


def manifest_to_dict(manifest: ModelManifest) -> dict:
    """
    Convert a manifest into a JSON-serializable dict.

    Declared dimensions are used when present, and a local checkpoint's
    config fills in the rest without any network access.

    Parameters
    ----------
    manifest : ModelManifest
        The manifest.

    Returns
    -------
    dict
        Manifest fields with arch, layers, hidden_dim and state_dim
        filled in where known.
    """
    data = asdict(manifest)
    inferred = describe_local(manifest)
    for key in ("layers", "hidden_dim", "state_dim"):
        if data.get(key) is None:
            data[key] = inferred.get(key, 0)
    if data["arch"] == "auto":
        data["arch"] = inferred.get("arch", "auto")
    return data


def status_body(state: ModelState | None) -> dict:
    """
    JSON body describing a model's load state.

    Parameters
    ----------
    state : ModelState or None
        The state, or None if the model was never loaded.

    Returns
    -------
    dict
        status, error and num_nodes.
    """
    if state is None:
        return {"status": "not_loaded", "error": None, "num_nodes": None}
    return {
        "status": state.status,
        "error": state.error,
        "num_nodes": len(state.plan.assignments) if state.plan else None,
    }

"""
Memory-aware layer dispatch for pipeline-parallel inference.

Given a model's spec and the live node registry, the dispatcher chooses
the fewest nodes that can hold the model and splits its layers into
contiguous groups, one per node. Each node's share is sized from the
memory estimate of the quantized shard, including session state and
scratch buffers, so a plan that is returned fits every node it names.
When no plan fits, the error states the memory required and available
and which lower quantizations would fit.
"""

from dataclasses import dataclass

from inference.spec import ModelSpec, estimate_shard_bytes
from orchestrator.node_registry import NodeRegistry

MB = 1024 * 1024
USABLE_FRACTION = 0.80
QUANT_ORDER = ("f32", "f16", "q8", "q4")


class DispatchError(Exception):
    """
    Raised when the dispatcher cannot form a valid shard assignment.
    """


@dataclass(frozen=True)
class ShardAssignment:
    """
    Assignment of a contiguous layer range to one worker node.

    Parameters
    ----------
    node_id : str
        Registry identifier of the worker.
    ip_address : str
        Address of the worker on the cluster network.
    inference_port : int
        gRPC port of the worker's InferenceService.
    layer_start : int
        First layer (inclusive).
    layer_end : int
        Last layer (exclusive).
    is_first : bool
        True if the shard owns the embedding and receives token ids.
    is_last : bool
        True if the shard owns the final norm and head and samples tokens.
    next_worker_address : str
        Address of the next worker, empty for the last shard.
    estimated_mb : int
        Estimated resident memory of the shard in megabytes.
    """

    node_id: str
    ip_address: str
    inference_port: int
    layer_start: int
    layer_end: int
    is_first: bool
    is_last: bool
    next_worker_address: str
    estimated_mb: int = 0

    @property
    def address(self) -> str:
        """
        The worker's gRPC address.

        Returns
        -------
        str
            host:port.
        """
        return f"{self.ip_address}:{self.inference_port}"


@dataclass(frozen=True)
class DispatchPlan:
    """
    Shard topology for one model.

    Parameters
    ----------
    assignments : list[ShardAssignment]
        Assignments from first to last pipeline stage.
    arch : str
        Engine architecture, "mamba" or "llama".
    model_name : str
        Model name from the manifest.
    checkpoint : str
        Local directory or repo id holding the weights.
    total_layers : int
        Layer count of the full model.
    quant : str
        Weight quantization the plan was sized for.
    max_context : int
        Context bound the plan was sized for.
    """

    assignments: list
    arch: str
    model_name: str
    checkpoint: str
    total_layers: int
    quant: str = "q8"
    max_context: int = 2048


def split_layers(total_layers: int, num_nodes: int) -> list[tuple[int, int]]:
    """
    Split layers into contiguous groups of nearly equal size.

    Parameters
    ----------
    total_layers : int
        Number of layers.
    num_nodes : int
        Number of groups.

    Returns
    -------
    list[tuple[int, int]]
        (start, end) pairs, one per group, the last absorbing any
        remainder.

    Raises
    ------
    DispatchError
        If there are more groups than layers.
    """
    if num_nodes > total_layers:
        raise DispatchError(
            f"Cannot assign {num_nodes} nodes to {total_layers} layers: more nodes than layers."
        )
    base = total_layers // num_nodes
    ranges = []
    start = 0
    for i in range(num_nodes):
        end = total_layers if i == num_nodes - 1 else start + base
        ranges.append((start, end))
        start = end
    return ranges


def _shard_bytes(spec, quant, start, end, first, last, max_context, sessions) -> int:
    """
    Estimated bytes of one shard.

    Parameters
    ----------
    spec : ModelSpec
        The model.
    quant : str
        Weight quantization.
    start : int
        First layer.
    end : int
        Last layer (exclusive).
    first : bool
        Owns the embedding.
    last : bool
        Owns the head.
    max_context : int
        Context bound.
    sessions : int
        Sessions to provision.

    Returns
    -------
    int
        Bytes.
    """
    return estimate_shard_bytes(
        spec, quant, start, end, first, last, max_context, max_sessions=sessions
    )["total"]


def _fit(
    spec: ModelSpec, quant: str, capacities: list, max_context: int, sessions: int
):
    """
    Try to place the model on nodes with the given usable capacities.

    Layers are shared out in proportion to each node's capacity, then
    adjusted until every node's estimate fits.

    Parameters
    ----------
    spec : ModelSpec
        The model.
    quant : str
        Weight quantization.
    capacities : list[int]
        Usable bytes per node, in pipeline order.
    max_context : int
        Context bound.
    sessions : int
        Sessions to provision.

    Returns
    -------
    list[tuple[int, int]] or None
        Layer ranges per node, or None if the model does not fit.
    """
    n = len(capacities)
    layers = spec.n_layers
    if n > layers:
        return None
    total_cap = sum(capacities)
    counts = [max(1, int(layers * c / total_cap)) for c in capacities]
    while sum(counts) < layers:
        counts[max(range(n), key=lambda i: capacities[i] / counts[i])] += 1
    while sum(counts) > layers:
        i = max(range(n), key=lambda i: counts[i])
        counts[i] -= 1

    def bytes_for(i, cnt, start):
        return _shard_bytes(
            spec, quant, start, start + cnt, i == 0, i == n - 1, max_context, sessions
        )

    for _ in range(layers * n + 1):
        start = 0
        over = []
        for i, cnt in enumerate(counts):
            need = bytes_for(i, cnt, start)
            if need > capacities[i]:
                over.append((need - capacities[i], i))
            start += cnt
        if not over:
            ranges = []
            start = 0
            for cnt in counts:
                ranges.append((start, start + cnt))
                start += cnt
            return ranges
        _, worst = max(over)
        if counts[worst] <= 1:
            return None
        slack = []
        start = 0
        for i, cnt in enumerate(counts):
            slack.append(
                capacities[i] - bytes_for(i, cnt + 1, start) if i != worst else -1
            )
            start += cnt
        best = max(range(n), key=lambda i: slack[i])
        if slack[best] < 0:
            return None
        counts[worst] -= 1
        counts[best] += 1
    return None


def plan_dispatch(
    manifest,
    registry: NodeRegistry,
    spec: ModelSpec,
    max_sessions: int = 4,
) -> DispatchPlan:
    """
    Build a DispatchPlan from a manifest, a model spec and live nodes.

    Uses the fewest available nodes that can hold the model. Nodes with
    the most available memory are preferred, and a node's usable memory
    is a fixed fraction of what it reports as available.

    Parameters
    ----------
    manifest : ModelManifest
        The model's manifest. Needs name, arch, checkpoint, quant and
        max_context.
    registry : NodeRegistry
        Live registry of worker nodes.
    spec : ModelSpec
        The model specification read from its config.
    max_sessions : int
        Concurrent sessions each shard must be able to hold.

    Returns
    -------
    DispatchPlan
        Ordered shard assignments covering every layer.

    Raises
    ------
    DispatchError
        If no node is available or the model does not fit the cluster.
    """
    nodes = registry.list_nodes(status_filter="available")
    if not nodes:
        raise DispatchError("no available nodes in the registry")
    nodes = sorted(nodes, key=lambda n: n.available_ram_mb, reverse=True)
    quant = manifest.quant
    max_context = manifest.max_context
    if spec.max_context:
        max_context = min(max_context, spec.max_context)

    ranges = None
    chosen = None
    for k in range(1, min(len(nodes), spec.n_layers) + 1):
        subset = nodes[:k]
        capacities = [int(n.available_ram_mb * MB * USABLE_FRACTION) for n in subset]
        ranges = _fit(spec, quant, capacities, max_context, max_sessions)
        if ranges is not None:
            chosen = subset
            break

    if chosen is None:
        total = int(sum(n.available_ram_mb for n in nodes) * USABLE_FRACTION)
        need = (
            _shard_bytes(
                spec, quant, 0, spec.n_layers, True, True, max_context, max_sessions
            )
            // MB
        )
        hints = []
        for q in QUANT_ORDER:
            if QUANT_ORDER.index(q) > QUANT_ORDER.index(quant):
                alt = (
                    _shard_bytes(
                        spec, q, 0, spec.n_layers, True, True, max_context, max_sessions
                    )
                    // MB
                )
                if alt <= total:
                    hints.append(f"'{q}' needs about {alt} MB and would fit")
        suffix = f" ({'; '.join(hints)})" if hints else ""
        raise DispatchError(
            f"model '{manifest.name}' needs about {need} MB as {quant} but the "
            f"{len(nodes)} available node(s) offer about {total} MB usable{suffix}"
        )

    assignments = []
    for i, (node, (start, end)) in enumerate(zip(chosen, ranges)):
        last = i == len(chosen) - 1
        nxt = chosen[i + 1] if not last else None
        assignments.append(
            ShardAssignment(
                node_id=node.node_id,
                ip_address=node.ip_address,
                inference_port=node.inference_port,
                layer_start=start,
                layer_end=end,
                is_first=i == 0,
                is_last=last,
                next_worker_address=(
                    f"{nxt.ip_address}:{nxt.inference_port}" if nxt else ""
                ),
                estimated_mb=_shard_bytes(
                    spec, quant, start, end, i == 0, last, max_context, max_sessions
                )
                // MB,
            )
        )
    return DispatchPlan(
        assignments=assignments,
        arch=spec.arch,
        model_name=manifest.name,
        checkpoint=manifest.checkpoint,
        total_layers=spec.n_layers,
        quant=quant,
        max_context=max_context,
    )

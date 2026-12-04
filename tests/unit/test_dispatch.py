"""
Tests for the memory-aware dispatch engine.

Covers split_layers (contiguous layer range partitioning) and
plan_dispatch (shard assignment sized from memory estimates against a
live NodeRegistry). Both are pure logic with no network or model I/O.
"""

import pytest

from inference.manifest import manifest_from_dict
from inference.spec import estimate_shard_bytes, spec_from_config
from orchestrator.dispatch import (
    DispatchError,
    plan_dispatch,
    split_layers,
)
from orchestrator.node_registry import NodeRegistry


def make_registry(*nodes, ram_mb=3800):
    """
    Build a NodeRegistry pre-populated with the given nodes.

    Parameters
    ----------
    *nodes : tuple[str, str, int]
        Each tuple is (node_id, ip_address, inference_port).
    ram_mb : int or dict
        Available RAM for every node, or a mapping from node_id to RAM.

    Returns
    -------
    NodeRegistry
        Registry with all provided nodes in AVAILABLE status.
    """
    registry = NodeRegistry()
    for node_id, ip, port in nodes:
        registry.update_node(
            node_id=node_id,
            ip_address=ip,
            available_ram_mb=ram_mb[node_id] if isinstance(ram_mb, dict) else ram_mb,
            total_ram_mb=4096,
            cpu_count=4,
            arch="aarch64",
            os_name="Linux",
            os_version="6.6.31",
            inference_port=port,
        )
    return registry


def mamba_spec(layers=24, hidden=768, vocab=50280, state=16, dt_rank=48):
    """
    Build a Mamba spec from a minimal config.

    Parameters
    ----------
    layers : int
        Layer count.
    hidden : int
        Hidden size.
    vocab : int
        Vocabulary size.
    state : int
        State size.
    dt_rank : int
        Time-step rank.

    Returns
    -------
    ModelSpec
        The spec.
    """
    return spec_from_config(
        {
            "model_type": "mamba",
            "hidden_size": hidden,
            "intermediate_size": 2 * hidden,
            "num_hidden_layers": layers,
            "state_size": state,
            "conv_kernel": 4,
            "time_step_rank": dt_rank,
            "vocab_size": vocab,
        }
    )


def make_manifest(quant="q8", max_context=2048, name="mamba-130m"):
    """
    Build a manifest for planning.

    Parameters
    ----------
    quant : str
        Weight quantization.
    max_context : int
        Context bound.
    name : str
        Model name.

    Returns
    -------
    ModelManifest
        The manifest.
    """
    return manifest_from_dict(
        {
            "name": name,
            "checkpoint": "state-spaces/mamba-130m-hf",
            "quant": quant,
            "max_context": max_context,
        }
    )


# ---------------------------------------------------------------------------
# split_layers
# ---------------------------------------------------------------------------


class TestSplitLayers:
    """
    Tests for the split_layers partitioning function.
    """

    def test_even_split(self):
        """
        Even total_layers / num_nodes produces equal-sized ranges.
        """
        result = split_layers(total_layers=24, num_nodes=2)
        assert result == [(0, 12), (12, 24)]

    def test_uneven_split_last_takes_remainder(self):
        """
        When layers do not divide evenly, the last range absorbs the remainder.
        """
        result = split_layers(total_layers=10, num_nodes=3)
        assert result == [(0, 3), (3, 6), (6, 10)]

    def test_single_node_gets_full_range(self):
        """
        A single node receives the full [0, total_layers) range.
        """
        result = split_layers(total_layers=24, num_nodes=1)
        assert result == [(0, 24)]

    def test_raises_when_more_nodes_than_layers(self):
        """
        Raises DispatchError when num_nodes exceeds total_layers.
        """
        with pytest.raises(DispatchError, match="nodes"):
            split_layers(total_layers=2, num_nodes=3)


# ---------------------------------------------------------------------------
# plan_dispatch
# ---------------------------------------------------------------------------

NODES = (("a", "10.0.0.1", 50052), ("b", "10.0.0.2", 50052), ("c", "10.0.0.3", 50052))


class TestPlanDispatch:
    """
    Tests for the plan_dispatch shard assignment function.
    """

    def test_small_model_uses_a_single_node(self):
        """
        A model that fits one node is not split.
        """
        plan = plan_dispatch(make_manifest(), make_registry(*NODES), mamba_spec())

        assert len(plan.assignments) == 1
        only = plan.assignments[0]
        assert (only.layer_start, only.layer_end) == (0, 24)
        assert only.is_first and only.is_last
        assert only.next_worker_address == ""

    def test_picks_the_node_with_the_most_memory(self):
        """
        With several candidates, the freest node takes a single-node plan.
        """
        registry = make_registry(*NODES, ram_mb={"a": 1000, "b": 3000, "c": 2000})

        plan = plan_dispatch(make_manifest(), registry, mamba_spec())

        assert plan.assignments[0].node_id == "b"

    def test_splits_across_nodes_when_one_is_too_small(self):
        """
        When no single node fits, layers are split over the fewest nodes needed.
        """
        spec = mamba_spec(layers=48, hidden=2048, dt_rank=128)
        need = estimate_shard_bytes(
            spec, "q8", 0, 48, True, True, 2048, max_sessions=4
        )["total"]
        per_node_mb = int(need / 1024 / 1024 * 0.8 / 0.8 * 0.55 / 0.8) + 1

        plan = plan_dispatch(
            make_manifest(name="m"), make_registry(*NODES, ram_mb=per_node_mb), spec
        )

        assert len(plan.assignments) == 2
        assert plan.assignments[0].layer_start == 0
        assert plan.assignments[-1].layer_end == 48
        assert plan.assignments[0].layer_end == plan.assignments[1].layer_start

    def test_every_shard_fits_its_node(self):
        """
        Estimated shard sizes never exceed 80 percent of the node's free memory.
        """
        spec = mamba_spec(layers=48, hidden=2048, dt_rank=128)
        registry = make_registry(*NODES, ram_mb=1200)

        plan = plan_dispatch(make_manifest(), registry, spec)

        assert all(a.estimated_mb <= 1200 * 0.8 for a in plan.assignments)
        covered = sum(a.layer_end - a.layer_start for a in plan.assignments)
        assert covered == 48

    def test_flags_and_next_addresses_form_a_chain(self):
        """
        First and last flags, and next addresses, link the stages in order.
        """
        spec = mamba_spec(layers=48, hidden=2048, dt_rank=128)

        plan = plan_dispatch(make_manifest(), make_registry(*NODES, ram_mb=1200), spec)

        assert plan.assignments[0].is_first and not plan.assignments[0].is_last
        assert plan.assignments[-1].is_last and not plan.assignments[-1].is_first
        for current, following in zip(plan.assignments, plan.assignments[1:]):
            assert current.next_worker_address == following.address
        assert plan.assignments[-1].next_worker_address == ""

    def test_rejection_names_required_and_available_memory(self):
        """
        When nothing fits, the error states both figures.
        """
        spec = mamba_spec(layers=48, hidden=2048, dt_rank=128)

        with pytest.raises(
            DispatchError, match=r"needs about \d+ MB .* offer about \d+ MB"
        ):
            plan_dispatch(make_manifest(), make_registry(*NODES, ram_mb=100), spec)

    def test_rejection_suggests_a_smaller_quantization(self):
        """
        If a lower quantization would fit, the error says so.
        """
        spec = mamba_spec(layers=48, hidden=2048, dt_rank=128)
        q8 = estimate_shard_bytes(spec, "q8", 0, 48, True, True, 2048, max_sessions=4)[
            "total"
        ]
        q4 = estimate_shard_bytes(spec, "q4", 0, 48, True, True, 2048, max_sessions=4)[
            "total"
        ]
        ram_mb = int((q8 + q4) / 2 / 1024 / 1024 / 0.8)
        registry = make_registry(("a", "10.0.0.1", 50052), ram_mb=ram_mb)

        with pytest.raises(DispatchError, match="'q4' needs about"):
            plan_dispatch(make_manifest(), registry, spec)

    def test_raises_with_empty_registry(self):
        """
        Raises DispatchError when no node is available.
        """
        with pytest.raises(DispatchError, match="no available nodes"):
            plan_dispatch(make_manifest(), NodeRegistry(), mamba_spec())

    def test_unavailable_nodes_are_skipped(self):
        """
        Nodes marked unavailable never receive a shard.
        """
        registry = make_registry(*NODES, ram_mb={"a": 3000, "b": 3800, "c": 3000})
        registry._nodes["b"].status = "unavailable"

        plan = plan_dispatch(make_manifest(), registry, mamba_spec())

        assert plan.assignments[0].node_id != "b"

    def test_plan_carries_manifest_metadata(self):
        """
        The plan records model name, checkpoint, quantization and context.
        """
        plan = plan_dispatch(
            make_manifest(quant="q4", max_context=512),
            make_registry(*NODES),
            mamba_spec(),
        )

        assert plan.model_name == "mamba-130m"
        assert plan.checkpoint == "state-spaces/mamba-130m-hf"
        assert (plan.arch, plan.total_layers, plan.quant, plan.max_context) == (
            "mamba",
            24,
            "q4",
            512,
        )

    def test_context_is_capped_by_the_model(self):
        """
        A transformer's own context limit bounds the plan.
        """
        spec = spec_from_config(
            {
                "model_type": "llama",
                "hidden_size": 64,
                "intermediate_size": 192,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "vocab_size": 100,
                "max_position_embeddings": 256,
            }
        )

        plan = plan_dispatch(
            make_manifest(max_context=2048), make_registry(*NODES), spec
        )

        assert plan.max_context == 256

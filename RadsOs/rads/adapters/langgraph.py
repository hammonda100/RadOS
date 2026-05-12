"""
LangGraph adapter: Convert RadOS architectures to LangGraph graphs.
"""

from __future__ import annotations
from typing import Any, Optional
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END

from .models import CapabilityContract


class LangGraphState(TypedDict):
    """State schema compatible with LangGraph."""
    messages: list
    data: dict[str, Any]
    metadata: dict[str, Any]


class LangGraphAdapter:
    """Convert RadOS architecture DAGs to LangGraph StateGraphs."""

    @staticmethod
    def to_langgraph(architecture: dict,
                     registry: Any) -> StateGraph:
        """
        Convert a RadOS architecture DAG to a LangGraph StateGraph.
        
        Args:
            architecture: The DAG dict from ArchitectureSynthesizer
            registry: CapabilityRegistry instance
            
        Returns:
            A LangGraph StateGraph ready for compilation
        """
        graph = StateGraph(LangGraphState)
        nodes = {n["id"]: n for n in architecture.get("nodes", [])}
        edges = architecture.get("edges", [])

        # Add nodes
        for node_id, node_config in nodes.items():
            node_type = node_config.get("type", "capability")

            if node_type == "capability":
                cap_id = node_config.get("capability")
                worker = LangGraphNodeAdapter(cap_id, registry, node_config)
                graph.add_node(node_id, worker.execute)
            elif node_type == "human_gate":
                gate_worker = LangGraphGateAdapter(node_config)
                graph.add_node(node_id, gate_worker.execute)
            elif node_type == "adapter":
                adapter_worker = LangGraphAdapterNode(node_config)
                graph.add_node(node_id, adapter_worker.execute)
            elif node_type == "primitive":
                primitive_worker = LangGraphPrimitiveNode(node_config)
                graph.add_node(node_id, primitive_worker.execute)

        # Set entry point
        sources = [nid for nid in nodes if
                   not any(e["target"] == nid for e in edges)]
        if sources:
            graph.set_entry_point(sources[0])

        # Add edges
        for edge in edges:
            source = edge["source"]
            target = edge["target"]
            graph.add_edge(source, target)

        # Set finish point (sinks)
        sinks = [nid for nid in nodes if
                 not any(e["source"] == nid for e in edges)]
        if sinks:
            # If there's a governance gate at the end, route through it
            final_gate = None
            for gate in architecture.get("governance_gates", []):
                if gate.get("position") == "terminal":
                    final_gate = gate["id"]
                    break

            if final_gate and final_gate in nodes:
                # Add edges from sinks to final gate
                for sink in sinks:
                    if sink != final_gate:
                        try:
                            graph.add_edge(sink, final_gate)
                        except ValueError:
                            pass
                graph.set_finish_point(final_gate)
            elif sinks:
                for sink in sinks:
                    try:
                        graph.add_edge(sink, END)
                    except ValueError:
                        pass

        # Handle parallel groups (add conditional edges)
        for group in architecture.get("parallel_groups", []):
            if len(group) > 1:
                # Parallel nodes all start from common predecessors
                # and feed into common successors
                pass  # Handled by the edge structure already

        return graph


class LangGraphNodeAdapter:
    """Wraps a RadOS capability as a LangGraph node worker."""

    def __init__(self, capability_id: str, registry: Any, config: dict):
        self.capability_id = capability_id
        self.registry = registry
        self.config = config

    def execute(self, state: LangGraphState) -> dict:
        """Execute the capability and return updated state."""
        # In production, resolve and invoke the actual capability
        cap = self.registry.get(self.capability_id) if hasattr(self.registry, 'get') else None

        if cap:
            # Build input from state data
            inputs = {}
            input_schema = cap.interface.get("input_schema", {})
            for field in input_schema.get("fields", []):
                fname = field["name"]
                if fname in state.get("data", {}):
                    inputs[fname] = state["data"][fname]

            # Simulated execution (replace with actual invocation)
            result = {"output": f"Executed {self.capability_id}", "inputs_processed": inputs}
        else:
            result = {"output": f"Capability {self.capability_id} not found (simulation)"}

        return {"data": {**state.get("data", {}), self.capability_id: result}}


class LangGraphGateAdapter:
    """Wraps a governance gate as a LangGraph node."""

    def __init__(self, config: dict):
        self.config = config

    def execute(self, state: LangGraphState) -> dict:
        """Perform human review (simulated for now)."""
        return {
            "metadata": {
                **state.get("metadata", {}),
                "review_status": "auto_approved (simulation)",
                "gate_id": self.config.get("id"),
            }
        }


class LangGraphAdapterNode:
    """Wraps a schema adapter node."""

    def __init__(self, config: dict):
        self.config = config

    def execute(self, state: LangGraphState) -> dict:
        """Transform data between incompatible schemas."""
        return {"data": state.get("data", {}), "metadata": {"adapted": True}}


class LangGraphPrimitiveNode:
    """Wraps a primitive operation."""

    def __init__(self, config: dict):
        self.config = config

    def execute(self, state: LangGraphState) -> dict:
        """Execute a primitive operation (math, formatting, etc.)."""
        return {"data": state.get("data", {}), "metadata": {"primitive": True}}
"""
Architecture Synthesizer: Converts a decomposition tree into a validated execution DAG.

This is the core algorithmic contribution — it solves the compositional synthesis problem
using beam search over a capability compatibility graph.

Algorithm:
1. Extract unresolved leaf requirements from decomposition tree
2. For each requirement, find candidate capabilities (registry search)
3. Build a compatibility graph between candidate capabilities (data flow compatibility)
4. Use beam search to find subgraphs that collectively satisfy all requirements
5. Insert governance gates, fallbacks, and parallelization hints
6. Validate and return the Architecture DAG
"""

from __future__ import annotations
from typing import Any, Optional, List, Dict, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict
import heapq

from .models import (
    Intent, CapabilityContract, DataSchema, SchemaField,
    Budget, ResourceCost, QualityGate, NodeType, ExecutionStatus,
)
from .decomposer import DecompositionNode, DecompositionContext
from .registry import CapabilityRegistry
from .dna import ArchitectureDNA, DNARegistry


@dataclass
class SynthesisNode:
    """Node in a candidate architecture during synthesis."""
    node_id: str
    capability_id: str
    output_schema: Optional[DataSchema] = None
    input_schema: Optional[DataSchema] = None
    execution: dict[str, Any] = field(default_factory=dict)
    fitness_score: float = 0.5
    estimated_cost: ResourceCost = field(default_factory=ResourceCost)
    governance: dict[str, Any] = field(default_factory=dict)
    fallback_ids: list[str] = field(default_factory=list)


@dataclass
class SynthesisBeamState:
    """A partial solution in the beam search."""
    nodes: Dict[str, SynthesisNode]
    edges: List[Tuple[str, str]]  # (source_id, target_id)
    covered_requirements: Set[int]  # indices into requirements list
    total_fitness: float = 0.0
    total_cost: ResourceCost = field(default_factory=ResourceCost)
    total_latency_ms: float = 0.0
    depth: int = 0

    @property
    def is_complete(self) -> bool:
        return len(self.covered_requirements) == 0  # All covered when empty

    def score(self) -> float:
        """
        Beam score: higher is better.
        Rewards coverage and fitness; penalizes cost and latency.
        """
        if not self.covered_requirements:
            coverage = 1.0
        else:
            coverage = 0.0  # Not all requirements covered yet

        cost_penalty = min(self.total_cost.estimated_cost_usd * 10, 1.0)
        latency_penalty = min(self.total_latency_ms / 60000, 1.0)

        return (
            0.5 * self.total_fitness +
            0.3 * coverage -
            0.1 * cost_penalty -
            0.1 * latency_penalty
        )


class ArchitectureSynthesizer:
    """
    Synthesizes execution architectures from decomposition trees.
    Uses beam search over the capability compatibility space.
    """

    def __init__(self, registry: CapabilityRegistry,
                 dna_registry: DNARegistry,
                 beam_width: int = 5):
        self.registry = registry
        self.dna_registry = dna_registry
        self.beam_width = beam_width

    def synthesize(self, intent: Intent,
                   decomposition_root: DecompositionNode) -> Tuple[Optional[dict], list[str]]:
        """
        Synthesize an Architecture DAG from a decomposition tree.
        Returns (architecture_dict, list_of_warnings).
        """
        warnings = []

        # Step 1: Check DNA registry for reusable architecture
        dna_match = self._check_dna(intent, decomposition_root)
        if dna_match:
            return dna_match, warnings

        # Step 2: Extract requirements from decomposition tree
        requirements = decomposition_root.subtree_requirements

        if not requirements:
            return None, ["No unresolved requirements from decomposition"]

        # All resolved leaf nodes become direct capability references
        resolved = [r for r in requirements if r.is_resolved]
        unresolved = [r for r in requirements if not r.is_resolved]

        # Step 3: Find candidates for each unresolved requirement
        candidates_map = {}
        for req in unresolved:
            candidates, scores = self.registry.search(
                query=req.description,
                domain=intent.domain,
                semantic=True,
                limit=10,
            )
            if not candidates:
                # Try broader search
                candidates, scores = self.registry.search(
                    query=req.description,
                    semantic=False,
                    limit=10,
                )
            candidates_map[req.id] = list(zip(candidates, scores))

            if not candidates:
                warnings.append(
                    f"No capabilities found for requirement: {req.description}"
                )

        # Step 4: Beam search over compositions
        architecture = self._beam_search(
            intent, requirements, candidates_map, resolved
        )

        if architecture is None:
            return None, warnings + ["Beam search failed to find valid architecture"]

        # Step 5: Post-process into final DAG format
        dag = self._build_dag(intent, architecture, resolved)

        # Step 6: Validate
        validator = ArchitectureValidator(intent)
        validation = validator.validate(dag)

        if not validation["valid"]:
            for issue in validation["issues"]:
                warnings.append(f"Validation: {issue}")

        return dag, warnings

    def _check_dna(self, intent: Intent,
                   root: DecompositionNode) -> Optional[dict]:
        """Check if existing architecture DNA matches this requirement."""
        candidates = self.dna_registry.find_by_pattern(
            task_patterns=[intent.domain],
            required_capabilities=[],
            min_fitness=0.7,
        )

        if candidates:
            best = max(candidates, key=lambda d: d.fitness_score)
            return self._instantiate_dna(intent, best)
        return None

    def _instantiate_dna(self, intent: Intent,
                         dna: ArchitectureDNA) -> Optional[dict]:
        """Instantiate an ArchitectureDNA template with current intent parameters."""
        try:
            dag_nodes = []
            for template_node in dna.template_graph:
                node = {
                    "id": template_node["node"],
                    "type": template_node.get("type", "capability"),
                    "capability": template_node.get("capability"),
                    "depends_on": template_node.get("depends_on", []),
                    "parallel_with": template_node.get("parallel_with", []),
                    "metadata": template_node.get("metadata", {}),
                }
                dag_nodes.append(node)

            return {
                "id": f"arch_{dna.id}",
                "intent_id": intent.id,
                "nodes": dag_nodes,
                "edges": dna._infer_edges(),
                "parallel_groups": [],
                "fallback_chains": dna._infer_fallbacks(),
                "governance_gates": dna._infer_gates(),
                "source": "dna_instantiation",
                "dna_id": dna.id,
            }
        except Exception as e:
            return None

    def _beam_search(self, intent: Intent,
                     requirements: List[DecompositionNode],
                     candidates_map: Dict[str, List[tuple]],
                     resolved: List[DecompositionNode]) -> Optional[SynthesisBeamState]:
        """
        Beam search to find optimal architecture composition.
        Returns best complete state or None.
        """
        import numpy as np

        # Initialize beam with first requirement's candidates
        first_req = unresolved[0] if (unresolved := [
            r for r in requirements if not r.is_resolved
        ]) else None

        if not unresolved:
            # All resolved — build simple architecture
            return self._build_from_resolved(resolved)

        first_req = unresolved[0]
        beam: List[SynthesisBeamState] = []

        for cap, score in candidates_map.get(first_req.id, []):
            node = SynthesisNode(
                node_id=f"node_{cap.id}",
                capability_id=cap.id,
                fitness_score=score * cap.fitness.health_score,
                estimated_cost=ResourceCost(
                    estimated_cost_usd=0.001,  # Default placeholder
                    estimated_compute_ms=cap.execution.timeout_ms,
                ),
                execution={
                    "timeout_ms": cap.execution.timeout_ms,
                    "parallelizable": cap.execution.parallelizable,
                    "deterministic": cap.execution.deterministic,
                },
                output_schema=_parse_schema(cap.interface.get("output_schema")),
                input_schema=_parse_schema(cap.interface.get("input_schema")),
            )

            state = SynthesisBeamState(
                nodes={cap.id: node},
                edges=[],
                covered_requirements={0},
                total_fitness=node.fitness_score,
                total_cost=node.estimated_cost,
                total_latency_ms=cap.execution.timeout_ms,
                depth=1,
            )
            heapq.heappush(beam, (-state.score(), id(state), state))

        # Iterative expansion
        for req_idx, req in enumerate(unresolved[1:], start=1):
            new_beam: list = []

            while beam:
                _, _, state = heapq.heappop(beam)

                # Try adding each candidate for this requirement
                for cap, match_score in candidates_map.get(req.id, []):
                    new_state = self._expand_state(state, req, cap, match_score)
                    if new_state and self._validate_state(new_state, intent.budget):
                        key = id(new_state)
                        heapq.heappush(new_beam, (-new_state.score(), key, new_state))

                # Keep only top-k beams
                top_beams = []
                while new_beam and len(top_beams) < self.beam_width:
                    top_beams.append(heapq.heappop(new_beam))

                beam = [item for item in top_beams]

            if not beam:
                return None

        # Return best complete state
        if beam:
            beam.sort(key=lambda x: x[0])
            return beam[0][2]

        return None

    def _expand_state(self, state: SynthesisBeamState,
                      req: DecompositionNode,
                      cap: CapabilityContract,
                      match_score: float) -> Optional[SynthesisBeamState]:
        """
        Try to add a capability to an existing partial architecture.
        Checks compatibility with existing nodes.
        """
        new_nodes = dict(state.nodes)
        new_edges = list(state.edges)
        new_covered = set(state.covered_requirements)

        node = SynthesisNode(
            node_id=f"node_{cap.id}_{req.id}",
            capability_id=cap.id,
            fitness_score=match_score * cap.fitness.health_score,
            estimated_cost=ResourceCost(
                estimated_cost_usd=0.001 * cap.fitness.invocation_count + 1 or 0.001,
                estimated_compute_ms=cap.execution.timeout_ms,
            ),
            execution={
                "timeout_ms": cap.execution.timeout_ms,
                "parallelizable": cap.execution.parallelizable,
                "deterministic": cap.execution.deterministic,
            },
            output_schema=_parse_schema(cap.interface.get("output_schema")),
            input_schema=_parse_schema(cap.interface.get("input_schema")),
        )

        new_nodes[cap.id] = node

        # Try to connect to existing nodes based on schema compatibility
        connected = False
        for existing_id, existing_node in state.nodes.items():
            if existing_node.output_schema and node.input_schema:
                compatible, _ = existing_node.output_schema.is_compatible(
                    node.input_schema
                )
                if compatible:
                    new_edges.append((existing_id, node.node_id))
                    connected = True
                    break

        if not connected and state.nodes:
            # No schema match found, add as parallel node
            pass

        new_covered.add(
            [r.id for r in [req]].__getitem__(0) if req.id else req.id
        )

        total_cost = state.total_cost + node.estimated_cost
        total_latency = state.total_latency_ms + (
            0 if cap.execution.parallelizable else cap.execution.timeout_ms
        )

        return SynthesisBeamState(
            nodes=new_nodes,
            edges=new_edges,
            covered_requirements=new_covered,
            total_fitness=state.total_fitness + node.fitness_score,
            total_cost=total_cost,
            total_latency_ms=state.total_latency_ms + cap.execution.timeout_ms / max(
                len(state.nodes) + 1, 1
            ),  # Parallelization benefit
            depth=state.depth + 1,
        )

    def _validate_state(self, state: SynthesisBeamState,
                        budget: Optional[Budget]) -> bool:
        if budget is None:
            return True
        if state.total_cost.exceeds(budget):
            return False
        if budget.max_latency_ms and state.total_latency_ms > budget.max_latency_ms:
            return False
        return True

    def _build_dag(self, intent: Intent,
                   state: SynthesisBeamState,
                   resolved: List[DecompositionNode]) -> dict:
        """Convert beam search result to DAG specification."""
        nodes = []
        edges = []
        parallel_groups = []
        governance_gates = []

        for node_id, synth_node in state.nodes.items():
            nodes.append({
                "id": synth_node.node_id,
                "type": "capability",
                "capability": synth_node.capability_id,
                "depends_on": [],
                "input_schema": (
                    synth_node.input_schema.model_dump()
                    if synth_node.input_schema else None
                ),
                "output_schema": (
                    synth_node.output_schema.model_dump()
                    if synth_node.output_schema else None
                ),
                "execution": synth_node.execution,
                "estimated_cost": synth_node.estimated_cost.model_dump(),
            })

        for source, target in state.edges:
            edges.append({
                "source": source,
                "target": target,
            })

        # Add resolved nodes
        for r_node in resolved:
            if r_node.resolved_capability:
                nodes.append({
                    "id": r_node.id,
                    "type": "capability",
                    "capability": r_node.resolved_capability,
                    "depends_on": [],
                })

        # Identify parallel groups (no dependency between nodes)
        node_ids = set(n["id"] for n in nodes)
        connected = set()
        for edge in edges:
            connected.add(edge["source"])
            connected.add(edge["target"])
        isolated = node_ids - connected
        if len(isolated) > 1:
            parallel_groups.append(list(isolated))

        # Governance gates for human oversight
        if intent.human_oversight in (
            HumanOversight.REVIEW_FINAL, HumanOversight.FULL
        ):
            governance_gates.append({
                "id": "final_review",
                "type": "human_review",
                "position": "terminal",
                "description": f"Human review required ({intent.human_oversight.value})",
                "required_approvals": 1,
            })

        fallback_chains = self._build_fallback_chains(nodes, state)

        return {
            "id": f"arch_{intent.id}",
            "intent_id": intent.id,
            "nodes": nodes,
            "edges": edges,
            "parallel_groups": parallel_groups,
            "fallback_chains": fallback_chains,
            "governance_gates": governance_gates,
            "estimated_total_cost": state.total_cost.model_dump(),
            "estimated_total_latency_ms": state.total_latency_ms,
        }

    def _build_fallback_chains(self, nodes: list,
                                state: SynthesisBeamState) -> dict:
        """Build fallback chains for critical nodes."""
        fallbacks = {}
        for node in nodes:
            cap_id = node.get("capability")
            if cap_id:
                # Look for alternative capabilities
                candidates = self.registry.search(
                    query=cap_id,
                    limit=3,
                )
                if candidates:
                    alts = [
                        (c.id, s) for c, s in candidates
                        if c.id != cap_id
                    ]
                    if alts:
                        fallbacks[node["id"]] = [alt[0] for alt in alts[:2]]
        return fallbacks


def _parse_schema(schema_dict: Optional[dict]) -> Optional[DataSchema]:
    """Parse a schema dictionary into a DataSchema object."""
    if not schema_dict:
        return None
    try:
        return DataSchema(
            name=schema_dict.get("name", "unknown"),
            version=schema_dict.get("version", "1.0.0"),
            fields=[SchemaField(**f) for f in schema_dict.get("fields", [])],
        )
    except Exception:
        return None
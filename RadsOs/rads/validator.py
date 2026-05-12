"""
Architecture DAG Validator — comprehensive static analysis
of synthesized architectures before execution.
"""

from __future__ import annotations
from typing import Any, Dict, List, Tuple
from collections import defaultdict

from .models import (
    Intent, CapabilityContract, DataSchema, SchemaField,
    HumanOversight, SideEffects, Budget,
)


class ValidationIssue:
    def __init__(self, severity: str, code: str, message: str, node_id: str = ""):
        self.severity = severity  # "error" | "warning" | "info"
        self.code = code
        self.message = message
        self.node_id = node_id

    def __str__(self):
        return f"[{self.severity.upper()}] {self.code}: {self.message}"


class ArchitectureValidator:
    """Validates a DAG architecture against a set of structural and semantic rules."""

    def __init__(self, intent: Optional[Intent] = None):
        self.intent = intent
        self.issues: List[ValidationIssue] = []

    def validate(self, dag: dict) -> dict:
        """
        Run all validation checks on the architecture DAG.
        Returns dict with 'valid' (bool) and 'issues' (list of issue strings).
        """
        self.issues = []

        nodes = {n["id"]: n for n in dag.get("nodes", [])}
        edges = dag.get("edges", [])
        graph = self._build_adjacency(nodes, edges)
        reverse_graph = self._build_reverse_adjacency(nodes, edges)

        # Run all checks
        self._check_acyclicity(nodes, graph)
        self._check_schema_compatibility(nodes, edges)
        self._check_connectivity(nodes, graph, reverse_graph)
        self._check_governance_compliance(nodes, dag)
        self._check_resource_budget(nodes, dag)
        self._check_fallback_coverage(nodes, dag)
        self._check_security_boundaries(nodes, edges)
        self._check_side_effect_conflicts(nodes, graph)
        self._check_governance_ordering(nodes, edges, dag)

        return {
            "valid": all(i.severity == "info" or i.severity == "warning"
                         for i in self.issues) and
                     not any(i.severity == "error" for i in self.issues),
            "issues": [str(i) for i in self.issues],
            "errors": [str(i) for i in self.issues if i.severity == "error"],
            "warnings": [str(i) for i in self.issues if i.severity == "warning"],
        }

    # ─── Check 1: Acyclicity ──────────────────────────────────

    def _check_acyclicity(self, nodes: dict, graph: dict) -> None:
        """Detect cycles using DFS with coloring."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {nid: WHITE for nid in nodes}

        def dfs(node_id: str, path: list) -> Optional[list]:
            color[node_id] = GRAY
            for neighbor in graph.get(node_id, []):
                if color[neighbor] == GRAY:
                    cycle_start = path.index(neighbor)
                    return path[cycle_start:] + [neighbor]
                if color[neighbor] == WHITE:
                    result = dfs(neighbor, path + [neighbor])
                    if result:
                        return result
            color[node_id] = BLACK
            return None

        for node_id in nodes:
            if color[node_id] == WHITE:
                cycle = dfs(node_id, [node_id])
                if cycle:
                    self.issues.append(ValidationIssue(
                        "error", "CYCLE_DETECTED",
                        f"Cycle in architecture: {' → '.join(cycle)}",
                        node_id=node_id
                    ))
                    return

    # ─── Check 2: Schema Compatibility ────────────────────────

    def _check_schema_compatibility(self, nodes: dict, edges: list) -> None:
        """Verify that outputs of source nodes match inputs of target nodes."""
        for edge in edges:
            source_id = edge["source"]
            target_id = edge["target"]

            source_node = nodes.get(source_id)
            target_node = nodes.get(target_id)
            if not source_node or not target_node:
                continue

            source_schema = source_node.get("output_schema")
            target_schema = target_node.get("input_schema")

            if source_schema and target_schema:
                try:
                    src = DataSchema(
                        name=source_schema.get("name", "output"),
                        fields=[SchemaField(**f) for f in source_schema.get("fields", [])]
                    )
                    tgt = DataSchema(
                        name=target_schema.get("name", "input"),
                        fields=[SchemaField(**f) for f in target_schema.get("fields", [])]
                    )
                    compatible, issues = src.is_compatible(tgt)
                    if not compatible:
                        self.issues.append(ValidationIssue(
                            "error", "SCHEMA_MISMATCH",
                            f"Schema mismatch {source_id} → {target_id}: "
                            + "; ".join(issues),
                            node_id=source_id
                        ))
                except Exception as e:
                    self.issues.append(ValidationIssue(
                        "warning", "SCHEMA_PARSE_ERROR",
                        f"Could not parse schemas on edge {source_id} → {target_id}: {e}",
                        node_id=source_id
                    ))

    # ─── Check 3: Connectivity ────────────────────────────────

    def _check_connectivity(self, nodes: dict, graph: dict,
                            reverse_graph: dict) -> None:
        """Ensure all nodes are reachable from at least one source or are sources."""
        if not nodes:
            return

        # Find sources (nodes with no incoming edges)
        sources = [nid for nid in nodes if not reverse_graph.get(nid)]
        sinks = [nid for nid in nodes if not graph.get(nid)]

        if not sources:
            self.issues.append(ValidationIssue(
                "error", "NO_SOURCE_NODE",
                "Architecture has no source nodes (no entry point)"
            ))

        if not sinks:
            self.issues.append(ValidationIssue(
                "error", "NO_SINK_NODE",
                "Architecture has no sink nodes (no exit point)"
            ))

        # Check for unreachable nodes
        reachable = set()
        queue = list(sources)
        while queue:
            current = queue.pop(0)
            if current in reachable:
                continue
            reachable.add(current)
            queue.extend(graph.get(current, []))

        unreachable = set(nodes.keys()) - reachable
        if unreachable:
            for nid in unreachable:
                self.issues.append(ValidationIssue(
                    "error", "UNREACHABLE_NODE",
                    f"Node '{nid}' is unreachable from any source",
                    node_id=nid
                ))

    # ─── Check 4: Governance Compliance ───────────────────────

    def _check_governance_compliance(self, nodes: dict, dag: dict) -> None:
        """Check governance requirements from human oversight level."""
        if not self.intent:
            return

        required = self.intent.human_oversight in (
            HumanOversight.REVIEW_FINAL, HumanOversight.FULL
        )

        if required and not dag.get("governance_gates"):
            self.issues.append(ValidationIssue(
                "error", "MISSING_GOVERNANCE_GATE",
                f"Intent requires human oversight ({self.intent.human_oversight.value}) "
                "but architecture has no governance gates"
            ))

    # ─── Check 5: Resource Budget ─────────────────────────────

    def _check_resource_budget(self, nodes: dict, dag: dict) -> None:
        """Validate resource estimates against intent budget."""
        if not self.intent or not self.intent.budget:
            return

        budget = self.intent.budget
        est_cost = dag.get("estimated_total_cost", {})
        est_latency = dag.get("estimated_total_latency_ms", 0)

        if budget.max_cost_usd and est_cost.get("estimated_cost_usd", 0) > budget.max_cost_usd:
            self.issues.append(ValidationIssue(
                "error", "BUDGET_EXCEEDED",
                f"Estimated cost ${est_cost.get('estimated_cost_usd', 0):.4f} "
                f"exceeds budget ${budget.max_cost_usd:.4f}"
            ))

        if budget.max_latency_ms and est_latency > budget.max_latency_ms:
            self.issues.append(ValidationIssue(
                "warning" if est_latency < budget.max_latency_ms * 1.5 else "error",
                "LATENCY_BUDGET",
                f"Estimated latency {est_latency}ms "
                f"{'exceeds' if est_latency > budget.max_latency_ms else 'approaches'} "
                f"budget {budget.max_latency_ms}ms"
            ))

    # ─── Check 6: Fallback Coverage ───────────────────────────

    def _check_fallback_coverage(self, nodes: dict, dag: dict) -> None:
        """Warn about critical nodes without fallback alternatives."""
        fallbacks = dag.get("fallback_chains", {})

        for node_id, node in nodes.items():
            if node.get("type") == "capability" and node_id not in fallbacks:
                cap_id = node.get("capability")
                if cap_id:
                    self.issues.append(ValidationIssue(
                        "warning", "NO_FALLBACK",
                        f"Critical capability node '{node_id}' ({cap_id}) has no fallback",
                        node_id=node_id
                    ))

    # ─── Check 7: Security Boundaries ─────────────────────────

    def _check_security_boundaries(self, nodes: dict, edges: list) -> None:
        """Verify that high-side-effect capabilities are behind governance gates."""
        for node_id, node in nodes.items():
            safety = node.get("safety_level", "sandboxed")
            if safety in ("trusted", "restricted"):
                # Check if this node is followed by a governance gate
                has_downstream_gate = any(
                    g.get("position_node") == node_id
                    for g in nodes.values()
                    if g.get("type") == "human_gate"
                )
                if not has_downstream_gate:
                    self.issues.append(ValidationIssue(
                        "warning", "HIGH_SIDE_EFFECT_WITHOUT_GATE",
                        f"Node '{capability_id}' has '{safety}' safety level "
                        "but no downstream governance gate",
                        node_id=node_id
                    ))

    # ─── Check 8: Side Effect Conflicts ───────────────────────

    def _check_side_effect_conflicts(self, nodes: dict, graph: dict) -> None:
        """Detect potential conflicts between parallel nodes with side effects."""
        # Find parallel groups (nodes at same depth with no dependency)
        # This is a simplified check — full analysis requires topological levels
        pass  # Placeholder for deeper analysis

    # ─── Check 9: Governance Ordering ─────────────────────────

    def _check_governance_ordering(self, nodes: dict, edges: list,
                                    dag: dict) -> None:
        """Verify that governance gates are positioned meaningfully."""
        gates = [n for n in nodes.values() if n.get("type") == "human_gate"]

        if gates and not any(
            e["target"] == gate["id"]
            for gate in gates
            for e in edges
        ) and len(nodes) > 1:
            self.issues.append(ValidationIssue(
                "info", "GATE_ISOLATED",
                "Governance gate is not connected to the main data flow"
            ))

    # ─── Helpers ──────────────────────────────────────────────

    def _build_adjacency(self, nodes: dict, edges: list) -> dict:
        graph = defaultdict(list)
        for edge in edges:
            graph[edge["source"]].append(edge["target"])
        return graph

    def _build_reverse_adjacency(self, nodes: dict, edges: list) -> dict:
        graph = defaultdict(list)
        for edge in edges:
            graph[edge["target"]].append(edge["source"])
        return graph
"""
Evaluation Engine: Scores execution against intent.
Drives the evolutionary loop — fitness updates, DNA persistence, self-improvement.
"""

from __future__ import annotations
from typing import Any, Optional
from datetime import datetime

from .models import (
    Intent, CapabilityContract, ExecutionResult, ResourceCost,
    FitnessMetrics, QualityGate,
)
from .memory import EpisodicMemory, SemanticMemory
from .dna import ArchitectureDNA, DNARegistry


class EvaluationResult:
    def __init__(self, intent_id: str, architecture_id: str,
                 execution_result: ExecutionResult):
        self.intent_id = intent_id
        self.architecture_id = architecture_id
        self.execution_result = execution_result

        # Computed scores
        self.functional_score: float = 0.0
        self.quality_score: float = 0.0
        self.efficiency_score: float = 0.0
        self.reliability_score: float = 0.0
        self.composite_score: float = 0.0

        self.gate_results: list[dict] = []
        self.capability_scores: dict[str, dict] = {}
        self.recommendations: list[str] = []

    def compute(self, intent: Optional[Intent] = None) -> None:
        """Compute all evaluation scores."""
        exec_result = self.execution_result

        # Functional score: did it produce outputs?
        num_outputs = len(exec_result.outputs)
        num_errors = len(exec_result.errors)
        if num_outputs > 0:
            self.functional_score = num_outputs / (num_outputs + num_errors)
        else:
            self.functional_score = 0.0 if num_errors > 0 else 0.5

        # Quality score: check quality gates
        if intent and intent.quality_gates:
            gate_passes = 0
            for gate in intent.quality_gates:
                # Use placeholder scores (production: compare against actual metrics)
                metric_value = self._estimate_metric(gate.metric, exec_result)
                if gate.evaluate(metric_value):
                    gate_passes += 1
                self.gate_results.append({
                    "gate": gate.metric,
                    "threshold": gate.threshold,
                    "operator": gate.operator,
                    "actual": metric_value,
                    "passed": gate.evaluate(metric_value),
                })
            self.quality_score = gate_passes / len(intent.quality_gates)
        else:
            self.quality_score = 0.85  # Default if no gates specified

        # Efficiency: actual vs. budgeted resources
        if intent and intent.budget:
            budget = intent.budget
            actual_latency = exec_result.total_latency_ms
            if budget.max_latency_ms:
                self.efficiency_score = min(
                    1.0, budget.max_latency_ms / max(actual_latency, 1)
                )
            else:
                self.efficiency_score = 0.8
        else:
            self.efficiency_score = 0.8

        # Reliability: based on execution status
        status_scores = {
            "completed": 1.0,
            "degraded": 0.6,
            "halted": 0.2,
            "failed": 0.0,
        }
        self.reliability_score = status_scores.get(
            exec_result.status.value, 0.0
        )

        # Composite score (weighted average)
        self.composite_score = (
            0.30 * self.functional_score +
            0.25 * self.quality_score +
            0.15 * self.efficiency_score +
            0.30 * self.reliability_score
        )

    def _estimate_metric(self, metric: str,
                          result: ExecutionResult) -> float:
        """Estimate a metric value from execution results."""
        estimates = {
            "accuracy": 0.90,
            "latency": result.total_latency_ms / 1000,  # seconds
            "tokens": sum(
                len(str(v).split())
                for v in result.outputs.values() if isinstance(v, str)
            ),
            "reliability": 0.95 if result.status.value == "completed" else 0.5,
        }
        return estimates.get(metric, 0.5)


class EvolutionEngine:
    """
    Drives the self-improvement loop.
    Updates fitness, persists DNA, and generates improvement intents.
    """

    def __init__(self, registry: CapabilityRegistry,
                 dna_registry: DNARegistry,
                 semantic_memory: SemanticMemory,
                 episodic_memory: EpisodicMemory):
        self.registry = registry
        self.dna_registry = dna_registry
        self.semantic_memory = semantic_memory
        self.episodic_memory = episodic_memory

    def evaluate_and_evolve(self, intent: Intent,
                            architecture_id: str,
                            execution_result: ExecutionResult) -> EvolutionReport:
        """
        Main entry point: evaluate an execution and evolve the system.
        """
        eval_result = EvaluationResult(intent.id, architecture_id, execution_result)
        eval_result.compute(intent)

        # 1. Update capability fitness
        self._update_capability_fitness(architecture_id, execution_result)

        # 2. Record evaluation in episodic memory
        self.episodic_memory.record(
            execution_result.execution_id,
            architecture_id,
            intent.id,
            "evaluation",
            {
                "composite_score": eval_result.composite_score,
                "functional": eval_result.functional_score,
                "quality": eval_result.quality_score,
                "reliability": eval_result.reliability_score,
                "efficiency": eval_result.efficiency_score,
            },
            eval_result.composite_score,
        )

        # 3. If good enough, persist as DNA
        report = EvolutionReport(evaluation=eval_result)
        if eval_result.composite_score >= 0.85:
            dna = self._maybe_persist_dna(intent, architecture_id, eval_result)
            if dna:
                report.dna_persisted = True
                report.dna_id = dna.id

        # 4. Detect improvement opportunities
        improvements = self._generate_improvement_opportunities(
            intent, architecture_id, execution_result
        )
        report.improvements = improvements

        # 5. Check for self-improvement trigger
        if self._should_self_improve(architecture_id):
            improvement_intent = self._create_improvement_intent(intent, improvements)
            report.self_improvement_intent = improvement_intent

        return report

    def _update_capability_fitness(self, architecture_id: str,
                                    result: ExecutionResult) -> None:
        """Propagate execution results back to capability fitness scores."""
        with self.episodic_memory.session_scope() as session:
            for node_id, error in result.errors.items():
                # Decrease fitness for failed capabilities
                self.registry.update_fitness_from_result(node_id, success=False)

            for node_id, output in result.outputs.items():
                # Increase fitness for successful capabilities
                quality = result.quality_scores.get(node_id, 0.8)
                self.registry.update_fitness_from_result(
                    node_id, success=True, quality=quality
                )

    def _maybe_persist_dna(self, intent: Intent,
                           architecture_id: str,
                           eval_result: EvaluationResult) -> Optional[ArchitectureDNA]:
        """Persist architecture as DNA if it passes quality gates."""
        try:
            dna = ArchitectureDNA.from_evaluation(
                intent=intent,
                architecture_id=architecture_id,
                evaluation=eval_result,
            )

            # Check if similar DNA already exists
            existing = self.dna_registry.find_by_pattern(
                task_patterns=[intent.domain],
                min_fitness=eval_result.composite_score,
            )

            # Only persist if better than existing
            if existing and any(d.fitness_score >= eval_result.composite_score
                                for d in existing):
                return None

            self.dna_registry.store(dna)
            return dna

        except Exception:
            return None

    def _generate_improvement_opportunities(self, intent: Intent,
                                             architecture_id: str,
                                             result: ExecutionResult) -> list[dict]:
        """Analyze execution to find improvement opportunities."""
        opportunities = []

        # Check for slow nodes
        for node_id, telemetry in result.telemetry.get("node_times", {}).items():
            if telemetry > 10000:  # > 10s
                opportunities.append({
                    "type": "performance",
                    "node": node_id,
                    "issue": f"Node took {telemetry}ms",
                    "suggestion": "Consider faster capability or caching",
                })

        # Check for failed nodes with retries
        if result.errors:
            for node_id, error in result.errors.items():
                opportunities.append({
                    "type": "reliability",
                    "node": node_id,
                    "issue": error,
                    "suggestion": "Add fallback capability or improve input",
                })

        # Check for bottleneck nodes (nodes everything depends on)
        # This would need the full DAG — simplified here

        return opportunities

    def _should_self_improve(self, architecture_id: str) -> bool:
        """Decide if the system should trigger self-improvement."""
        # Check recent performance trend
        recent = self.episodic_memory.query_by_intent("self_improvement_recent")
        failures = [r for r in recent if r["event_type"] == "failure"]

        # Trigger if failure rate > 20% in last 10 executions
        if len(recent) >= 5:
            failure_rate = len(failures) / len(recent)
            return failure_rate > 0.2

        return False

    def _create_improvement_intent(self, base_intent: Intent,
                                    improvements: list[dict]) -> Intent:
        """Generate a new intent to improve the system based on findings."""
        improvement_types = set(i["type"] for i in improvements)

        description_parts = []
        if "performance" in improvement_types:
            description_parts.append("optimize performance")
        if "reliability" in improvement_types:
            description_parts.append("improve reliability")
        if "cost" in improvement_types:
            description_parts.append("reduce cost")

        description = " and ".join(description_parts) if description_parts else "improve architecture"

        return Intent(
            description=f"Improve architecture: {description} for {base_intent.domain}",
            domain=base_intent.domain,
            human_oversight=HumanOversight.REVIEW_FINAL,
            uncertainty_tolerance=0.3,
            constraints=[
                "do not modify governance gates",
                "maintain backward compatibility",
                *base_intent.constraints,
            ],
        )


class EvolutionReport:
    """Summary of evolution results."""

    def __init__(self, evaluation):
        self.evaluation = evaluation
        self.dna_persisted: bool = False
        self.dna_id: Optional[str] = None
        self.improvements: list[dict] = []
        self.self_improvement_intent: Optional[Intent] = None
"""
RadOS Orchestrator — the main entry point.
Ties together decomposition, synthesis, validation, execution, and evolution.
"""

from __future__ import annotations
from typing import Any, Optional
import uuid
import logging

from .models import Intent, CapabilityContract, ExecutionStatus
from .registry import CapabilityRegistry
from .decomposer import DecompositionEngine, DecompositionNode
from .synthesizer import ArchitectureSynthesizer
from .validator import ArchitectureValidator
from .executor import ExecutionEngine, ExecutionResult
from .evaluator import EvolutionEngine, EvolutionReport
from .memory import WorkingMemory, EpisodicMemory, SemanticMemory
from .dna import DNARegistry

logger = logging.getLogger("rads.orchestrator")


class RADS:
    """
    Top-level RADS implementation.
    
    Usage:
        rads = RADS()
        rads.registry.register(my_capability)
        intent = Intent(description="...", domain="...")
        result = await rads.process(intent)
    """

    def __init__(self, db_path: str = "sqlite:///rads.db",
                 enable_evolution: bool = True):
        self.db_path = db_path
        self.registry = CapabilityRegistry(db_path=db_path)
        self.dna_registry = DNARegistry(db_path="sqlite:///rads_dna.db")
        self.episodic_memory = EpisodicMemory(db_path="sqlite:///rads_episodic.db")
        self.semantic_memory = SemanticMemory(db_path="sqlite:///rads_semantic.db")

        self.decomposer = DecompositionEngine(
            registry=self.registry,
            dna_registry=self.dna_registry,
        )
        self.synthesizer = ArchitectureSynthesizer(
            registry=self.registry,
            dna_registry=self.dna_registry,
        )
        self.validator = ArchitectureValidator()
        self.executor = ExecutionEngine(registry=self.registry,
                                         episodic_memory=self.episodic_memory)
        self.evolution = EvolutionEngine(
            registry=self.registry,
            dna_registry=self.dna_registry,
            semantic_memory=self.semantic_memory,
            episodic_memory=self.episodic_memory,
        ) if enable_evolution else None

        self.enable_evolution = enable_evolution
        logger.info("RadOS initialized")

    async def process(self, intent: Intent,
                      context: Optional[dict] = None) -> RADSResult:
        """
        Main processing pipeline:
        Intent → Decompose → Synthesize → Validate → Execute → Evaluate → Evolve
        
        This is THE recursive loop.
        """
        context = context or {}
        intent.created_at = intent.created_at or __import__('datetime').datetime.utcnow()

        logger.info(f"Processing intent: {intent.description}")

        # ── Step 1: Decompose ──
        decomposition_tree = self.decomposer.decompose(intent)
        requirements = self.decomposer.get_requirements_list(decomposition_tree)
        
        logger.info(
            f"Decomposition: {len(requirements)} requirements, "
            f"tree depth={self._max_depth(decomposition_tree)}"
        )

        # ── Step 2: Synthesize ──
        architecture, warnings = self.synthesizer.synthesize(intent, decomposition_tree)

        if architecture is None:
            return RADSResult(
                status="failed",
                error="Architecture synthesis failed",
                warnings=warnings,
            )

        logger.info(
            f"Synthesized architecture: {len(architecture['nodes'])} nodes, "
            f"{len(architecture['edges'])} edges, "
            f"{len(warnings)} warnings"
        )

        # ── Step 3: Validate ──
        self.validator.intent = intent
        validation = self.validator.validate(architecture)

        if not validation["valid"]:
            return RADSResult(
                status="validation_failed",
                errors=validation["errors"],
                warnings=validation["warnings"],
            )

        if validation["warnings"]:
            logger.warning(f"Validation warnings: {validation['warnings']}")

        # ── Step 4: Execute ──
        working_memory = WorkingMemory(
            execution_id=f"exec_{uuid.uuid4().hex[:12]}",
            intent_id=intent.id,
        )

        execution_result = await self.executor.execute(
            architecture, context, working_memory
        )

        # ── Step 5: Evaluate ──
        architecture_id = architecture.get("id", "unknown")
        eval_report = None

        if self.evolution:
            eval_report = self.evolution.evaluate_and_evolve(
                intent, architecture_id, execution_result
            )

            # ── Step 6: Recursive Self-Improvement ──
            if eval_report.self_improvement_intent:
                logger.info("Triggering recursive self-improvement")
                # This is the recursive property — RADS improving itself
                improvement_result = await self.process(
                    eval_report.self_improvement_intent,
                    context={"previous_result": eval_report.evaluation},
                )
                eval_report.improvement_execution = improvement_result

        # ── Return Results ──
        return RADSResult(
            status=execution_result.status.value,
            outputs=execution_result.outputs,
            telemetry=execution_result.telemetry,
            errors=execution_result.errors,
            warnings=warnings + validation.get("warnings", []),
            eval_report=eval_report,
            decomposition_tree=decomposition_tree,
            architecture=architecture,
        )

    def register_capability(self, contract: CapabilityContract) -> CapabilityContract:
        """Register a new capability in the registry."""
        return self.registry.register(contract)

    # ─── Sync wrapper ──────────────────────────────────────

    def process_sync(self, intent: Intent, context: Optional[dict] = None) -> RADSResult:
        """Synchronous wrapper for non-async contexts."""
        import asyncio
        return asyncio.run(self.process(intent, context))

    def _max_depth(self, node: DecompositionNode) -> int:
        if not node.children:
            return node.depth
        return max(self._max_depth(c) for c in node.children)


class RADSResult:
    """Container for full pipeline results."""

    def __init__(self, status: str,
                 outputs: Optional[dict] = None,
                 telemetry: Optional[dict] = None,
                 errors: Optional[dict] = None,
                 warnings: Optional[list] = None,
                 eval_report=None,
                 decomposition_tree=None,
                 architecture: Optional[dict] = None,
                 error: Optional[str] = None):
        self.status = status
        self.outputs = outputs or {}
        self.telemetry = telemetry or {}
        self.errors = errors or {}
        self.warnings = warnings or []
        self.error = error
        self.eval_report = eval_report
        self.decomposition_tree = decomposition_tree
        self.architecture = architecture

    def __repr__(self):
        return f"RADSResult(status={self.status}, outputs={len(self.outputs)}, errors={len(self.errors)})"
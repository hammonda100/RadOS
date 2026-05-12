"""
RadOS — Recursive Architecture Development Operating System
v2.0.0 — Deployable implementation
"""

from .models import (
    Intent,
    CapabilityContract,
    DataSchema,
    SchemaField,
    QualityGate,
    Budget,
    ResourceCost,
    HumanOversight,
    DecompositionDepth,
    ExecutionStatus,
    NodeType,
    ExecutionProfile,
    FitnessMetrics,
    RoutingSpec,
    SideEffects,
)
from .registry import CapabilityRegistry
from .decomposer import (
    DecompositionEngine,
    DecompositionNode,
    DecompositionMode,
    DecompositionContext,
)
from .synthesizer import (
    ArchitectureSynthesizer,
    SynthesisBeamState,
    SynthesisNode,
)
from .validator import ArchitectureValidator, ValidationIssue
from .executor import (
    ExecutionEngine,
    ExecutionResult,
    ExecutionNode,
    CircuitBreaker,
)
from .evaluator import EvolutionEngine, EvolutionReport, EvaluationResult
from .dna import DNARegistry, ArchitectureDNA, DNAEncoder
from .memory import (
    WorkingMemory,
    EpisodicMemory,
    SemanticMemory,
)
from .orchestrator import RADS, RADSResult
from .telemetry import Tracer, get_tracer, Trace, Span
from .capabilities.seed import SEED_CAPABILITIES, bootstrap_registry

__version__ = "2.0.0"

__all__ = [
    # Models
    "Intent", "CapabilityContract", "DataSchema", "SchemaField",
    "QualityGate", "Budget", "ResourceCost", "HumanOversight",
    "DecompositionDepth", "ExecutionStatus", "NodeType",
    "ExecutionProfile", "FitnessMetrics", "RoutingSpec", "SideEffects",
    # Core
    "RADS", "RADSResult",
    "CapabilityRegistry",
    "DecompositionEngine", "DecompositionNode", "DecompositionMode",
    "ArchitectureSynthesizer",
    "ArchitectureValidator", "ValidationIssue",
    "ExecutionEngine", "ExecutionResult", "CircuitBreaker",
    "EvolutionEngine", "EvolutionReport", "EvaluationResult",
    # DNA & Memory
    "DNARegistry", "ArchitectureDNA", "DNAEncoder",
    "WorkingMemory", "EpisodicMemory", "SemanticMemory",
    # Telemetry
    "Tracer", "get_tracer", "Trace", "Span",
    # Bootstrap
    "SEED_CAPABILITIES", "bootstrap_registry",
]
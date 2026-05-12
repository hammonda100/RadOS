"""
Architecture DNA: Persisted, reusable architecture templates.
Successful architectures are encoded as DNA for rapid re-instantiation
and evolutionary improvement.
"""

from __future__ import annotations
from typing import Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from .models import (
    Intent, DataSchema, SchemaField, ExecutionStatus,
)


@dataclass
class ArchitectureDNA:
    """
    A blueprint for a known-good architecture pattern.
    Think of it as a reusable template that can be instantiated
    with specific parameters for new intents.
    """
    id: str
    name: str
    pattern_type: str           # e.g., "sequential", "parallel_retrieval", "review_pipeline"
    task_patterns: List[str]    # Domains/task types this DNA applies to
    required_capabilities: List[str]
    template_graph: List[dict]  # Node definitions
    edges: List[Tuple[str, str]]
    parallel_groups: List[List[str]]
    fallback_chains: dict
    governance_gates: List[dict]
    fitness_score: float = 0.0
    execution_count: int = 0
    average_latency_ms: float = 0.0
    average_cost_usd: float = 0.0
    quality_gate_history: List[dict] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def _infer_edges(self) -> List[Tuple[str, str]]:
        """Infer edges from template graph dependencies."""
        edges = []
        node_map = {n["node"]: n for n in self.template_graph if "node" in n}
        for node in self.template_graph:
            if "node" not in node:
                continue
            deps = node.get("depends_on", [])
            for dep in deps:
                edges.append((dep, node["node"]))
        return edges

    def _infer_fallbacks(self) -> dict:
        """Infer fallback chains from template graph."""
        return {}

    def _infer_gates(self) -> List[dict]:
        """Infer governance gates from template graph."""
        return [
            n for n in self.template_graph
            if n.get("type") == "human_checkpoint"
        ]

    def matches_intent(self, intent: Intent, min_fitness: float = 0.7) -> float:
        """
        Check if this DNA matches an intent.
        Returns match score (0-1) or 0 if not applicable.
        """
        # Check task pattern match
        pattern_score = max(
            (1.0 if p in intent.domain else 0.0)
            for p in self.task_patterns
        ) if self.task_patterns else 0.5

        # Check fitness threshold
        fitness_score = 1.0 if self.fitness_score >= min_fitness else 0.0

        # Check capability availability (assumed available for now)
        capability_score = 1.0

        return 0.4 * pattern_score + 0.4 * fitness_score + 0.2 * capability_score


class DNAEncoder:
    """Serialize/deserialize ArchitectureDNA for storage."""

    @staticmethod
    def serialize(dna: ArchitectureDNA) -> dict:
        return {
            "id": dna.id,
            "name": dna.name,
            "pattern_type": dna.pattern_type,
            "task_patterns": dna.task_patterns,
            "required_capabilities": dna.required_capabilities,
            "template_graph": dna.template_graph,
            "edges": [list(e) for e in dna.edges],
            "parallel_groups": dna.parallel_groups,
            "fallback_chains": dna.fallback_chains,
            "governance_gates": dna.governance_gates,
            "fitness_score": dna.fitness_score,
            "execution_count": dna.execution_count,
            "average_latency_ms": dna.average_latency_ms,
            "average_cost_usd": dna.average_cost_usd,
            "quality_gate_history": dna.quality_gate_history,
            "created_at": dna.created_at,
            "updated_at": dna.updated_at,
            "metadata": dna.metadata,
        }

    @staticmethod
    def deserialize(data: dict) -> ArchitectureDNA:
        return ArchitectureDNA(
            id=data["id"],
            name=data["name"],
            pattern_type=data["pattern_type"],
            task_patterns=data.get("task_patterns", []),
            required_capabilities=data.get("required_capabilities", []),
            template_graph=data.get("template_graph", []),
            edges=[tuple(e) for e in data.get("edges", [])],
            parallel_groups=data.get("parallel_groups", []),
            fallback_chains=data.get("fallback_chains", {}),
            governance_gates=data.get("governance_gates", []),
            fitness_score=data.get("fitness_score", 0.0),
            execution_count=data.get("execution_count", 0),
            average_latency_ms=data.get("average_latency_ms", 0.0),
            average_cost_usd=data.get("average_cost_usd", 0.0),
            quality_gate_history=data.get("quality_gate_history", []),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


class DNARegistry:
    """
    Registry of architecture DNA templates.
    Enables rapid architecture instantiation from known patterns.
    """

    def __init__(self, db_path: str = "sqlite:///rads_dna.db"):
        from sqlalchemy import create_engine, Column, String, Text, DateTime, Float, Integer, JSON, Index
        from sqlalchemy.orm import declarative_base, sessionmaker

        self.Base = declarative_base()

        class DNAORM(self.Base):
            __tablename__ = "architecture_dna"
            id = Column(String(128), primary_key=True)
            name = Column(String(256))
            pattern_type = Column(String(64), index=True)
            task_patterns = Column(JSON)
            required_capabilities = Column(JSON)
            template_graph = Column(JSON)
            edges = Column(JSON)
            parallel_groups = Column(JSON)
            fallback_chains = Column(JSON)
            governance_gates = Column(JSON)
            fitness_score = Column(Float, default=0.0)
            execution_count = Column(Integer, default=0)
            avg_latency_ms = Column(Float, default=0.0)
            avg_cost_usd = Column(Float, default=0.0)
            quality_history = Column(JSON)
            created_at = Column(DateTime, default=datetime.utcnow)
            updated_at = Column(DateTime, default=datetime.utcnow)
            metadata_ = Column("metadata", JSON)

            __table_args__ = (
                Index("idx_dna_pattern_fit", "pattern_type", "fitness_score"),
                Index("idx_dna_tasks", "task_patterns"),
            )

        self.engine = create_engine(db_path, echo=False)
        self.Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def store(self, dna: ArchitectureDNA) -> ArchitectureDNA:
        with self.Session() as session:
            existing = session.get(self.__class__.DNAORM, dna.id) if hasattr(self, 'DNAORM') else None
            orm = self._dna_to_orm(dna)
            if existing:
                orm.created_at = existing.created_at
            session.merge(orm)
            session.commit()
        return dna

    def find_by_pattern(self, task_patterns: List[str],
                        required_capabilities: List[str] = None,
                        min_fitness: float = 0.5) -> List[ArchitectureDNA]:
        """Find DNA templates matching task patterns and capabilities."""
        with self.Session() as session:
            results = session.query(self.__class__.DNAORM).filter(
                self.__class__.DNAORM.fitness_score >= min_fitness
            ).all()

            matched = []
            for orm in results:
                dna = DNAEncoder.deserialize(self._orm_to_dict(orm))
                score = dna.matches_intent(
                    type('Intent', (), {'domain': task_patterns[0] if task_patterns else ''})(),
                    min_fitness,
                )
                if score > 0:
                    matched.append(dna)

            matched.sort(key=lambda d: d.fitness_score, reverse=True)
            return matched

    def update_fitness(self, dna_id: str, execution_score: float,
                       latency_ms: float, cost_usd: float) -> None:
        """Update DNA fitness after successful execution."""
        with self.Session() as session:
            orm = session.get(self.__class__.DNAORM, dna_id)
            if not orm:
                return

            alpha = 0.3
            orm.fitness_score = (
                alpha * execution_score + (1 - alpha) * orm.fitness_score
            )
            orm.execution_count += 1

            # Exponential moving average for latency and cost
            orm.avg_latency_ms = (
                alpha * latency_ms + (1 - alpha) * orm.avg_latency_ms
            )
            orm.avg_cost_usd = (
                alpha * cost_usd + (1 - alpha) * orm.avg_cost_usd
            )

            # Track quality gate history
            orm.quality_history = orm.quality_history or []
            orm.quality_history.append({
                "score": execution_score,
                "latency_ms": latency_ms,
                "cost_usd": cost_usd,
                "timestamp": datetime.utcnow().isoformat(),
            })
            # Keep last 100
            orm.quality_history = orm.quality_history[-100:]
            orm.updated_at = datetime.utcnow()
            session.commit()

    def _dna_to_orm(self, dna: ArchitectureDNA) -> Any:
        from sqlalchemy import null
        return self.__class__.DNAORM(
            id=dna.id,
            name=dna.name,
            pattern_type=dna.pattern_type,
            task_patterns=dna.task_patterns,
            required_capabilities=dna.required_capabilities,
            template_graph=dna.template_graph,
            edges=[list(e) for e in dna.edges],
            parallel_groups=dna.parallel_groups,
            fallback_chains=dna.fallback_chains,
            governance_gates=dna.governance_gates,
            fitness_score=dna.fitness_score,
            execution_count=dna.execution_count,
            avg_latency_ms=dna.average_latency_ms,
            avg_cost_usd=dna.average_cost_usd,
            quality_history=dna.quality_gate_history,
            created_at=datetime.utcnow() if not dna.created_at else datetime.fromisoformat(dna.created_at),
            updated_at=datetime.utcnow() if not dna.updated_at else datetime.fromisoformat(dna.updated_at),
            metadata_=dna.metadata,
        )

    def _orm_to_dict(self, orm) -> dict:
        from sqlalchemy import inspect
        return {
            "id": orm.id,
            "name": orm.name,
            "pattern_type": orm.pattern_type,
            "task_patterns": orm.task_patterns or [],
            "required_capabilities": orm.required_capabilities or [],
            "template_graph": orm.template_graph or [],
            "edges": orm.edges or [],
            "parallel_groups": orm.parallel_groups or [],
            "fallback_chains": orm.fallback_chains or {},
            "governance_gates": orm.governance_gates or [],
            "fitness_score": orm.fitness_score,
            "execution_count": orm.execution_count,
            "average_latency_ms": orm.avg_latency_ms,
            "average_cost_usd": orm.avg_cost_usd,
            "quality_gate_history": orm.quality_history or [],
            "created_at": orm.created_at.isoformat() if orm.created_at else "",
            "updated_at": orm.updated_at.isoformat() if orm.updated_at else "",
            "metadata": orm.metadata_ or {},
        }
"""
Capability Registry: The heart of the resolution engine.
Supports exact match, semantic search, and typed filtering.
"""

from __future__ import annotations
from typing import Any, Optional, List, Dict, Tuple
from datetime import datetime
import hashlib
import numpy as np
from dataclasses import dataclass

from sqlalchemy import (
    create_engine, Column, String, Text, DateTime, Float,
    Integer, JSON, Index, or_
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from .models import CapabilityContract, ResourceCost, Budget

Base = declarative_base()


class CapabilityORM(Base):
    __tablename__ = "capabilities"

    id = Column(String(128), primary_key=True)
    name = Column(String(256), index=True)
    version = Column(String(32))
    description = Column(Text)
    contract_json = Column(JSON)
    tags = Column(JSON)
    domain = Column(String(128), index=True)
    embedding = Column(JSON, nullable=True)  # stored as list of floats
    fitness_reliability = Column(Float, default=0.5)
    fitness_accuracy = Column(Float, default=0.5)
    fitness_health = Column(Float, default=0.5)
    invocation_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        Index("idx_cap_domain_health", "domain", "fitness_health"),
        Index("idx_cap_tags", "tags", sqlite_with_using="gin"),
    )


class CompatibilityORM(Base):
    """Pre-computed compatibility edges between capabilities."""
    __tablename__ = "capability_compatibility"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_id = Column(String(128), index=True)
    target_id = Column(String(128), index=True)
    compatibility_score = Column(Float)
    data_flow = Column(JSON)  # {"output_field": ..., "input_field": ...}
    metadata_ = Column("metadata", JSON)

    __table_args__ = (
        Index("idx_compat_pair", "source_id", "target_id", unique=True),
    )


class CapabilityRegistry:
    """
    Central registry for all capabilities.
    Supports:
    - Registration with contract validation
    - Exact ID lookup
    - Semantic search via embeddings
    - Metadata/tag filtering
    - Compatibility queries
    - Fitness updates
    """

    def __init__(self, db_path: str = "sqlite:///rados_registry.db",
                 embedding_model: Optional[str] = None):
        self.engine = create_engine(db_path, echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.embedding_model = embedding_model or "openai:text-embedding-3-small"
        self._embedding_cache: dict[str, list[float]] = {}

    # ─── Registration ────────────────────────────────────────

    def register(self, contract: CapabilityContract) -> CapabilityContract:
        """Register a capability, validating its contract."""
        with self.Session() as session:
            existing = session.get(CapabilityORM, contract.id)
            if existing:
                # Update existing
                existing.contract_json = contract.model_dump()
                existing.version = contract.version
                existing.description = contract.description
                existing.tags = contract.tags
                existing.updated_at = datetime.utcnow()
                session.commit()
                return contract

            orm = CapabilityORM(
                id=contract.id,
                name=contract.name,
                version=contract.version,
                description=contract.description,
                contract_json=contract.model_dump(),
                tags=contract.tags,
                domain=contract.routing.domains[0] if contract.routing.domains else contract.routing.task_types[0] if contract.routing.task_types else "general",
                fitness_reliability=contract.fitness.reliability,
                fitness_accuracy=contract.fitness.accuracy,
                fitness_health=contract.fitness.health_score,
            )
            session.add(orm)
            session.commit()

            # Update semantic memory with this capability
            self._record_in_semantic_graph(contract)

        return contract

    def deregister(self, capability_id: str) -> bool:
        with self.Session() as session:
            orm = session.get(CapabilityORM, capability_id)
            if not orm:
                return False
            session.delete(orm)
            session.commit()
        return True

    # ─── Lookup ───────────────────────────────────────────────

    def get(self, capability_id: str) -> Optional[CapabilityContract]:
        """Get capability by exact ID."""
        with self.Session() as session:
            orm = session.get(CapabilityORM, capability_id)
            if not orm:
                return None
            return CapabilityContract(**orm.contract_json)

    def get_batch(self, capability_ids: list[str]) -> list[CapabilityContract]:
        """Batch lookup for efficiency."""
        with self.Session() as session:
            orms = session.query(CapabilityORM).filter(
                CapabilityORM.id.in_(capability_ids)
            ).all()
            return [CapabilityContract(**o.contract_json) for o in orms]

    # ─── Search ───────────────────────────────────────────────

    def search(self, query: str, *,
               domain: Optional[str] = None,
               task_types: Optional[list[str]] = None,
               min_health: float = 0.0,
               limit: int = 10,
               semantic: bool = True) -> list[Tuple[CapabilityContract, float]]:
        """
        Search capabilities with combined:
        1. Metadata filtering (domain, task_types, health)
        2. Semantic similarity (if semantic=True)
        Returns list of (CapabilityContract, score) pairs, highest first.
        """
        with self.Session() as session:
            query_obj = session.query(CapabilityORM)

            # Hard filters first
            if domain:
                query_obj = query_obj.filter(CapabilityORM.domain == domain)
            if min_health > 0:
                query_obj = query_obj.filter(CapabilityORM.fitness_health >= min_health)

            candidates = query_obj.all()

            # Tag / task_type matching
            if task_types:
                filtered = []
                for c in candidates:
                    contract = CapabilityContract(**c.contract_json)
                    if set(task_types) & set(contract.routing.task_types):
                        filtered.append(c)
                    elif set(task_types) & set(contract.routing.domains):
                        filtered.append(c)
                candidates = filtered if filtered else candidates

            if not semantic:
                # Keyword-based ranking
                scored = []
                for c in candidates:
                    score = self._keyword_relevance(query, c.name, c.description or "", c.tags or [])
                    if score > 0:
                        scored.append((CapabilityContract(**c.contract_json), score))
                scored.sort(key=lambda x: x[1], reverse=True)
                return scored[:limit]

            # Semantic search via embedding
            query_embedding = self._get_embedding(query)
            scored = []
            for c in candidates:
                if c.embedding:
                    sim = self._cosine_similarity(query_embedding, c.embedding)
                    # Blend semantic similarity with fitness (health as boost)
                    blended = 0.7 * sim + 0.3 * c.fitness_health
                    scored.append((CapabilityContract(**c.contract_json), blended))
                else:
                    # Fallback for unembedded capabilities
                    score = self._keyword_relevance(query, c.name, c.description or "", c.tags or [])
                    if score > 0:
                        scored.append((CapabilityContract(**c.contract_json), score * 0.5))

            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:limit]

    def search_by_role(self, task_type: str, domain: str,
                       min_confidence: float = 0.5) -> list[CapabilityContract]:
        """Find capabilities that claim to handle this task type in this domain."""
        contracts, _ = self.search(
            query=f"{task_type} in {domain}",
            domain=domain,
            task_types=[task_type],
            semantic=True,
            limit=20,
        )
        return [c for c in contracts if c.routing.confidence_threshold >= min_confidence]

    # ─── Compatibility ────────────────────────────────────────

    def get_compatible_successors(self, capability_id: str,
                                   output_schema_name: Optional[str] = None) -> list[Tuple[str, float]]:
        """
        Find capabilities that can accept the output of `capability_id` as input.
        Returns list of (capability_id, compatibility_score).
        """
        source = self.get(capability_id)
        if not source:
            return []

        source_schema = source.interface.get("output_schema")
        if not source_schema:
            return []

        candidates, _ = self.search(
            query="",
            semantic=False,
            limit=50,
        )

        results = []
        for candidate in candidates:
            if candidate.id == capability_id:
                continue
            input_schema = candidate.interface.get("input_schema")
            if input_schema:
                src_schema = DataSchema(
                    name=source_schema.get("name", "output"),
                    version=source_schema.get("version", "1.0.0"),
                    fields=[SchemaField(**f) for f in source_schema.get("fields", [])]
                )
                tgt_schema = DataSchema(
                    name=input_schema.get("name", "input"),
                    version=input_schema.get("version", "1.0.0"),
                    fields=[SchemaField(**f) for f in input_schema.get("fields", [])]
                )
                compatible, _ = src_schema.is_compatible(tgt_schema)
                if compatible:
                    # Score by fitness
                    results.append((candidate.id, candidate.fitness.health_score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def update_fitness(self, capability_id: str, reliability: Optional[float] = None,
                       accuracy: Optional[float] = None,
                       latency_ms: Optional[int] = None) -> None:
        """Update fitness metrics with EMA smoothing (α=0.3)."""
        with self.Session() as session:
            orm = session.get(CapabilityORM, capability_id)
            if not orm:
                return

            alpha = 0.3
            contract = CapabilityContract(**orm.contract_json)

            if reliability is not None:
                contract.fitness.reliability = (
                    alpha * reliability + (1 - alpha) * contract.fitness.reliability
                )
            if accuracy is not None:
                contract.fitness.accuracy = (
                    alpha * accuracy + (1 - alpha) * contract.fitness.accuracy
                )
            if latency_ms is not None:
                contract.fitness.latency_p50_ms = latency_ms
                contract.fitness.latency_p99_ms = max(
                    contract.fitness.latency_p99_ms, int(latency_ms * 1.5)
                )

            contract.fitness.invocation_count += 1
            contract.fitness.last_evaluated = datetime.utcnow()

            orm.contract_json = contract.model_dump()
            orm.fitness_reliability = contract.fitness.reliability
            orm.fitness_accuracy = contract.fitness.accuracy
            orm.fitness_health = contract.fitness.health_score
            orm.updated_at = datetime.utcnow()
            session.commit()

    # ─── Utilities ────────────────────────────────────────────

    def list_capabilities(self, domain: Optional[str] = None) -> list[CapabilityContract]:
        with self.Session() as session:
            query = session.query(CapabilityORM)
            if domain:
                query = query.filter_by(domain=domain)
            return [
                CapabilityContract(**o.contract_json)
                for o in query.order_by(CapabilityORM.fitness_health.desc()).all()
            ]

    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding for text, with caching."""
        if text in self._embedding_cache:
            return self._embedding_cache[text]

        try:
            # Try OpenAI embedding; fallback to random initialization for testing
            import os
            if os.environ.get("OPENAI_API_KEY"):
                import openai
                response = openai.embeddings.create(
                    input=text,
                    model=self.embedding_model.split(":")[-1],
                )
                embedding = response.data[0].embedding
            else:
                # Deterministic random embedding for testing
                np.random.seed(hash(text) % (2**32))
                embedding = np.random.randn(1536).tolist()
        except Exception:
            np.random.seed(hash(text) % (2**32))
            embedding = np.random.randn(1536).tolist()

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = (np.array(embedding) / norm).tolist()

        self._embedding_cache[text] = embedding
        return embedding

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        return float(np.dot(np.array(a), np.array(b)))

    @staticmethod
    def _keyword_relevance(query: str, name: str, description: str, tags: list) -> float:
        """Simple keyword relevance scoring."""
        q_words = set(query.lower().split())
        searchable = f"{name} {description} {' '.join(tags)}".lower()
        s_words = set(searchable.split())
        matches = q_words & s_words
        return len(matches) / max(len(q_words), 1)

    def _record_in_semantic_graph(self, contract: CapabilityContract) -> None:
        """Record capability in semantic memory for pattern matching."""
        try:
            from .memory import SemanticMemory
            mem = SemanticMemory()
            mem.add_concept(
                contract.id,
                category="capability",
                data={
                    "name": contract.name,
                    "domain": contract.routing.domains[0] if contract.routing.domains else None,
                    "task_types": contract.routing.task_types,
                },
            )
            for tag in (contract.tags or []):
                mem.add_relationship(contract.id, f"tag:{tag}", "tagged")
            for tt in (contract.routing.task_types or []):
                mem.add_relationship(contract.id, f"task:{tt}", "handles")
        except Exception:
            pass  # Non-critical; registry works without semantic memory
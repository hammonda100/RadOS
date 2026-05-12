"""
Multi-layer memory system: Working, Episodic, Semantic.
Persistent storage via SQLAlchemy with clean query interface.
"""

from __future__ import annotations
from typing import Any, Optional, List, Dict
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, String, Text, DateTime, Float,
    Integer, JSON, ForeignKey, Index
)
from sqlalchemy.orm import (
    declarative_base, sessionmaker, Session, relationship
)
from sqlalchemy.dialects.sqlite import JSON as SQLiteJSON

Base = declarative_base()


# ─── Working Memory (Ephemeral, single execution) ─────────

class WorkingMemory:
    """
    In-memory scope for a single architecture execution.
    Not persisted — dies with the execution.
    """

    def __init__(self, execution_id: str, intent_id: str):
        self.execution_id = execution_id
        self.intent_id = intent_id
        self._store: dict[str, Any] = {}
        self._timestamps: dict[str, datetime] = {}

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value
        self._timestamps[key] = datetime.utcnow()

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def keys(self) -> list[str]:
        return list(self._store.keys())

    def snapshot(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "intent_id": self.intent_id,
            "keys": list(self._store.keys()),
            "timestamp": datetime.utcnow().isoformat(),
        }


# ─── Episodic Memory (Persistent, cross-execution) ─────────

class EpisodicRecordORM(Base):
    __tablename__ = "episodic_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    execution_id = Column(String(64), index=True)
    architecture_id = Column(String(64), index=True)
    intent_id = Column(String(64), index=True)
    node_id = Column(String(128), index=True, nullable=True)
    event_type = Column(String(64), index=True)  # execution, failure, fallback, gate
    payload = Column(SQLiteJSON)
    quality_score = Column(Float, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("idx_epi_exec_type", "execution_id", "event_type"),
        Index("idx_epi_arch_ts", "architecture_id", "timestamp"),
    )


class EpisodicMemory:
    """Persistent execution history — learns from every run."""

    def __init__(self, db_path: str = "sqlite:///rados_episodic.db"):
        self.engine = create_engine(db_path, echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def record(self, execution_id: str, architecture_id: str, intent_id: str,
               event_type: str, payload: dict, quality_score: Optional[float] = None,
               node_id: Optional[str] = None) -> None:
        with self.Session() as session:
            record = EpisodicRecordORM(
                execution_id=execution_id,
                architecture_id=architecture_id,
                intent_id=intent_id,
                node_id=node_id,
                event_type=event_type,
                payload=payload,
                quality_score=quality_score,
            )
            session.add(record)
            session.commit()

    def query_by_execution(self, execution_id: str) -> list[dict]:
        with self.Session() as session:
            records = session.query(EpisodicRecordORM).filter_by(
                execution_id=execution_id
            ).order_by(EpisodicRecordORM.timestamp).all()
            return [self._orm_to_dict(r) for r in records]

    def query_by_intent(self, intent_id: str) -> list[dict]:
        with self.Session() as session:
            records = session.query(EpisodicRecordORM).filter_by(
                intent_id=intent_id
            ).order_by(EpisodicRecordORM.timestamp.desc()).all()
            return [self._orm_to_dict(r) for r in records]

    def query_by_architecture(self, architecture_id: str) -> list[dict]:
        with self.Session() as session:
            records = session.query(EpisodicRecordORM).filter_by(
                architecture_id=architecture_id
            ).order_by(EpisodicRecordORM.timestamp.desc()).limit(100).all()
            return [self._orm_to_dict(r) for r in records]

    def get_failure_patterns(self, architecture_id: str, limit: int = 50) -> list[dict]:
        with self.Session() as session:
            records = session.query(EpisodicRecordORM).filter_by(
                architecture_id=architecture_id,
                event_type="failure"
            ).order_by(EpisodicRecordORM.timestamp.desc()).limit(limit).all()
            return [self._orm_to_dict(r) for r in records]

    def _orm_to_dict(self, record: EpisodicRecordORM) -> dict:
        return {
            "id": record.id,
            "execution_id": record.execution_id,
            "architecture_id": record.architecture_id,
            "intent_id": record.intent_id,
            "node_id": record.node_id,
            "event_type": record.event_type,
            "payload": record.payload,
            "quality_score": record.quality_score,
            "timestamp": record.timestamp.isoformat(),
        }


# ─── Semantic Memory (Global knowledge graph) ──────────────

class SemanticNodeORM(Base):
    __tablename__ = "semantic_nodes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    concept = Column(String(256), unique=True, index=True)
    category = Column(String(64), index=True)
    data = Column(SiteJSON)  # changed from SiteJSON - using SQLiteJSON
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class SemanticRelationshipORM(Base):
    __tablename__ = "semantic_relationships"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_id = Column(Integer, ForeignKey("semantic_nodes.id"))
    target_id = Column(Integer, ForeignKey("semantic_nodes.id"))
    relationship_type = Column(String(64), index=True)
    strength = Column(Float, default=1.0)
    metadata_ = Column("metadata", SQLiteJSON)

    source = relationship("SemanticNodeORM", foreign_keys=[source_id])
    target = relationship("SemanticNodeORM", foreign_keys=[target_id])


class SemanticMemory:
    """
    Global knowledge store: capability relationships, domain knowledge,
    provenance chains, and architectural patterns.
    """

    def __init__(self, db_path: str = "sqlite:///rados_semantic.db"):
        self.engine = create_engine(db_path, echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def add_concept(self, concept: str, category: str, data: Optional[dict] = None) -> int:
        with self.Session() as session:
            existing = session.query(SemanticNodeORM).filter_by(concept=concept).first()
            if existing:
                if data:
                    existing.data = {**(existing.data or {}), **data}
                existing.updated_at = datetime.utcnow()
                session.commit()
                return existing.id
            node = SemanticNodeORM(concept=concept, category=category, data=data or {})
            session.add(node)
            session.commit()
            return node.id

    def add_relationship(self, source: str, target: str,
                          rel_type: str, strength: float = 1.0,
                          metadata: Optional[dict] = None) -> None:
        with self.Session() as session:
            src = session.query(SemanticNodeORM).filter_by(concept=source).first()
            tgt = session.query(SemanticNodeORM).filter_by(concept=target).first()
            if not src or not tgt:
                raise ValueError(f"Concepts must exist before relating: {source} → {target}")
            rel = SemanticRelationshipORM(
                source_id=src.id,
                target_id=tgt.id,
                relationship_type=rel_type,
                strength=strength,
                metadata_=metadata or {},
            )
            session.add(rel)
            session.commit()

    def find_related(self, concept: str, max_depth: int = 2) -> list[dict]:
        """Walk the knowledge graph outward from a concept."""
        with self.Session() as session:
            start = session.query(SemanticNodeORM).filter_by(concept=concept).first()
            if not start:
                return []

            results = []
            visited = set()
            frontier = [(start.id, 0)]

            while frontier:
                node_id, depth = frontier.pop(0)
                if node_id in visited or depth > max_depth:
                    continue
                visited.add(node_id)

                node = session.query(SemanticNodeORM).get(node_id)
                if node and node_id != start.id:
                    results.append({
                        "concept": node.concept,
                        "category": node.category,
                        "data": node.data,
                    })

                if depth < max_depth:
                    # Follow both directions
                    outgoing = session.query(SemanticRelationshipORM).filter_by(
                        source_id=node_id
                    ).all()
                    incoming = session.query(SemanticRelationshipORM).filter_by(
                        target_id=node_id
                    ).all()
                    for rel in outgoing + incoming:
                        other_id = rel.target_id if rel.source_id == node_id else rel.source_id
                        if other_id not in visited:
                            frontier.append((other_id, depth + 1))

            return results

    def pattern_match(self, category: str, **filters) -> list[dict]:
        """Query semantic memories by category and data filters."""
        with self.Session() as session:
            nodes = session.query(SemanticNodeORM).filter_by(category=category).all()
            results = []
            for node in nodes:
                data = node.data or {}
                if all(data.get(k) == v for k, v in filters.items()):
                    results.append({
                        "concept": node.concept,
                        "category": node.category,
                        "data": data,
                    })
            return results
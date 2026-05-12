"""
Core data models for RadOS.
Every architectural element in the system is typed, versioned, and serializable.
"""

from __future__ import annotations
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator
import hashlib
import json
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from uuid import uuid4, UUID


# ─── Enums ────────────────────────────────────────────────────

class HumanOversight(str, Enum):
    NONE = "none"
    CHECKPOINT = "checkpoint"
    REVIEW_FINAL = "review_final"
    FULL = "full"


class DecompositionDepth(str, Enum):
    AUTO = "auto"
    SHALLOW = "shallow"
    DEEP = "deep"
    ATOMIC = "atomic"


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    HALTED = "halted"
    DEGRADED = "degraded"


class CircuitState(str, Enum):
    CLOSED = "closed"       # Normal operation
    OPEN = "open"           # Failing — reject calls
    HALF_OPEN = "half_open" # Testing recovery


class NodeType(str, Enum):
    CAPABILITY = "capability"
    PRIMITIVE = "primitive"
    HUMAN_GATE = "human_gate"
    ADAPTER = "adapter"      # Schema transform node


# ─── Schema Specifications ────────────────────────────────────

class SchemaField(BaseModel):
    """A single field in an input/output schema."""
    name: str
    type: str                      # JSON Schema type string
    required: bool = True
    description: str = ""
    default: Optional[Any] = None
    constraints: dict[str, Any] = Field(default_factory=dict)

    def to_json_schema(self) -> dict:
        schema: dict[str, Any] = {"type": self.type}
        if self.description:
            schema["description"] = self.description
        if self.constraints:
            schema.update(self.constraints)
        if self.default is not None:
            schema["default"] = self.default
        return schema


class DataSchema(BaseModel):
    """Complete schema for a data contract between capabilities."""
    name: str
    version: str = "1.0.0"
    fields: list[SchemaField] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def as_json_schema(self) -> dict:
        return {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "title": self.name,
            "type": "object",
            "properties": {
                f.name: f.to_json_schema()
                for f in self.fields
            },
            "required": [f.name for f in self.fields if f.required],
        }

    def is_compatible(self, other: DataSchema, direction: str = "output→input") -> tuple[bool, list[str]]:
        """
        Check if self is compatible feeding into `other`.
        Returns (compatible, list_of_issues).
        """
        issues: list[str] = []
        self_fields = {f.name: f for f in self.fields}
        other_fields = {f.name: f for f in other.fields}

        # All required fields in target must be present in source
        for fname, ffield in other_fields.items():
            if ffield.required and fname not in self_fields:
                issues.append(f"Missing required field '{fname}' in source")

        # Type matching for shared fields
        for fname in set(self_fields) & set(other_fields):
            if self_fields[fname].type != other_fields[fname].type:
                issues.append(
                    f"Type mismatch for '{fname}': "
                    f"{self_fields[fname].type} != {other_fields[fname].type}"
                )

        return (len(issues) == 0, issues)


# ─── Cost and Resource Models ─────────────────────────────────

class ResourceCost(BaseModel):
    """Estimated cost for executing a single capability invocation."""
    estimated_tokens: int = 0
    estimated_compute_ms: int = 0
    estimated_api_calls: int = 0
    estimated_cost_usd: float = 0.0

    def __add__(self, other: ResourceCost) -> ResourceCost:
        return ResourceCost(
            estimated_tokens=self.estimated_tokens + other.estimated_tokens,
            estimated_compute_ms=self.estimated_compute_ms + other.estimated_compute_ms,
            estimated_api_calls=self.estimated_api_calls + other.estimated_api_calls,
            estimated_cost_usd=self.estimated_cost_usd + other.estimated_cost_usd,
        )

    def exceeds(self, budget: Optional[Budget]) -> bool:
        if budget is None:
            return False
        if budget.max_tokens and self.estimated_tokens > budget.max_tokens:
            return True
        if budget.max_latency_ms and self.estimated_compute_ms > budget.max_latency_ms:
            return True
        if budget.max_cost_usd and self.estimated_cost_usd > budget.max_cost_usd:
            return True
        return False


class Budget(ResourceCost):
    """Hard limits for an architecture execution."""
    max_latency_ms: Optional[int] = None
    max_cost_usd: Optional[float] = None
    max_tokens: Optional[int] = None


# ─── Intent ───────────────────────────────────────────────────

class QualityGate(BaseModel):
    metric: str
    operator: str  # ">", "<", "==", ">=", "<="
    threshold: float

    def evaluate(self, actual: float) -> bool:
        import operator
        ops = {
            ">": operator.gt, "<": operator.lt,
            "==": operator.eq, ">=": operator.ge,
            "<=": operator.le,
        }
        return ops.get(self.operator, operator.eq)(actual, self.threshold)

    def __str__(self) -> str:
        return f"{self.metric} {self.operator} {self.threshold}"


class Intent(BaseModel):
    """The structured expression of what needs to be accomplished."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    description: str
    domain: str
    quality_gates: list[QualityGate] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    uncertainty_tolerance: float = Field(default=0.5, ge=0.0, le=1.0)
    human_oversight: HumanOversight = HumanOversight.REVIEW_FINAL
    decomposition_depth: DecompositionDepth = DecompositionDepth.AUTO
    max_depth: int = Field(default=8, ge=1, le=20)
    budget: Optional[Budget] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("description")
    @classmethod
    def reject_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Intent description cannot be empty")
        return v


# ─── Capability Contract ─────────────────────────────────────

class SideEffects(BaseModel):
    filesystem_read: bool = False
    filesystem_write: bool = False
    network: bool = False
    environment: bool = False
    memory_mutation: bool = False

    @property
    def risk_level(self) -> str:
        if self.network or self.environment:
            return "high"
        if self.filesystem_write or self.memory_mutation:
            return "medium"
        return "low"


class ExecutionProfile(BaseModel):
    deterministic: bool = False
    parallelizable: bool = True
    idempotent: bool = False
    retryable: bool = True
    timeout_ms: int = 30000
    retry_policy: dict[str, Any] = Field(default_factory=lambda: {
        "max_attempts": 3,
        "backoff_ms": [1000, 5000, 15000],
    })


class FitnessMetrics(BaseModel):
    reliability: float = Field(default=0.5, ge=0.0, le=1.0)
    accuracy: float = Field(default=0.5, ge=0.0, le=1.0)
    latency_p50_ms: int = 0
    latency_p99_ms: int = 0
    invocation_count: int = 0
    failure_count: int = 0
    last_evaluated: Optional[datetime] = None

    @property
    def health_score(self) -> float:
        """Composite health: 0.4 * reliability + 0.3 * accuracy + 0.3 * latency_score"""
        lat_score = max(0.0, 1.0 - (self.latency_p99_ms / 60000))
        return (0.4 * self.reliability + 0.3 * self.accuracy + 0.3 * lat_score)


class RoutingSpec(BaseModel):
    task_types: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    cost_weight: float = Field(default=0.2, ge=0.0, le=1.0)


class CapabilityContract(BaseModel):
    """The formal contract that every capability in the registry must satisfy."""
    id: str
    name: str
    version: str = "1.0.0"
    interface: dict[str, Any]  # input_schema, output_schema, side_effects
    execution: ExecutionProfile
    fitness: FitnessMetrics = Field(default_factory=FitnessMetrics)
    routing: RoutingSpec
    dependencies: list[str] = Field(default_factory=list)
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    owner: str = "system"
    safety_level: str = Field(default="sandboxed")  # sandboxed | trusted | restricted

    def validate_input(self, data: dict) -> tuple[bool, list[str]]:
        """Validate input data against the interface input schema."""
        return self._validate_schema_match(data, "input_schema", "input")

    def validate_output(self, data: dict) -> tuple[bool, list[str]]:
        """Validate output data against the interface output schema."""
        return self._validate_schema_match(data, "output_schema", "output")

    def _validate_schema_match(
        self, data: dict, schema_key: str, label: str
    ) -> tuple[bool, list[str]]:
        schema = self.interface.get(schema_key)
        if not schema:
            return True, []
        issues: list[str] = []
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        for prop_name, prop_schema in properties.items():
            if prop_name in required and prop_name not in data:
                issues.append(f"Missing required {label} field: {prop_name}")
            elif prop_name in data:
                expected_type = prop_schema.get("type", "any")
                val = data[prop_name]
                type_map = {
                    "string": str, "integer": int, "number": (int, float),
                    "boolean": bool, "array": list, "object": dict,
                }
                if expected_type in type_map and not isinstance(val, type_map[expected_type]):
                    issues.append(
                        f"Type mismatch for '{prop_name}': "
                        f"expected {expected_type}, got {type(val).__name__}"
                    )
        return (len(issues) == 0, issues)

    @property
    def side_effects(self) -> SideEffects:
        raw = self.interface.get("side_effects", {})
        return SideEffects(**raw) if raw and isinstance(raw, dict) else SideEffects()

    @property
    def id_version(self) -> str:
        return f"{self.id}@{self.version}"

    def capability_hash(self) -> str:
        """Stable hash for change detection."""
        raw = self.model_dump_json(exclude={"fitness", "last_evaluated"})
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
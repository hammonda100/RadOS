"""
Hybrid Decomposition Engine.
Three-tier approach:
  1. DNA pattern matching (cached architecture reuse)
  2. Template-based decomposition (rule + heuristic driven)
  3. LLM-based decomposition (structured prompting with validation)
"""

from __future__ import annotations
from typing import Any, Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from enum import Enum
import re
import json

from .models import Intent, CapabilityContract, DataSchema, SchemaField
from .registry import CapabilityRegistry
from .dna import DNARegistry, ArchitectureDNA


class DecompositionNode(BaseModel):
    """A single node in the decomposition tree."""
    id: str
    description: str
    required_input_schema: Optional[DataSchema] = None
    expected_output_schema: Optional[DataSchema] = None
    estimated_complexity: str = "medium"  # low / medium / high
    capability_hint: Optional[str] = None  # suggestion, not binding
    resolved_capability: Optional[str] = None  # matched capability ID
    termination_candidate: bool = False
    human_gate_required: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    children: list[DecompositionNode] = Field(default_factory=list)
    depth: int = 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_resolved(self) -> bool:
        return self.resolved_capability is not None

    @property
    def subtree_requirements(self) -> list["DecompositionNode"]:
        """Return all unresolved leaf nodes."""
        if self.is_leaf and not self.is_resolved:
            return [self]
        reqs = []
        for child in self.children:
            reqs.extend(child.subtree_requirements)
        return reqs


class DecompositionStrategy(str, Enum):
    DNA_MATCH = "dna_match"
    TEMPLATE = "template"
    LLM = "llm"


class DecompositionMode(str, Enum):
    """How aggressively to decompose."""
    PATTERN_FIRST = "pattern_first"     # Try DNA first, then template, then LLM
    TEMPLATE_FIRST = "template_first"   # Try template matching, then LLM
    LLM_ONLY = "llm_only"               # Direct LLM prompt (for benchmarking)


@dataclass
class DecompositionContext:
    """Mutable context passed through the decomposition process."""
    registry: CapabilityRegistry
    dna_registry: DNARegistry
    domain_knowledge: Dict[str, Any] = field(default_factory=dict)
    depth_limit: int = 8
    mode: DecompositionMode = DecompositionMode.PATTERN_FIRST
    stats: Dict[str, int] = field(default_factory=lambda: {
        "dna_hits": 0, "template_hits": 0, "llm_calls": 0, "resolved_primitives": 0
    })


class DecompositionEngine:
    """
    Core decomposition engine.
    Transforms an Intent into a tree of DecompositionNodes.
    """

    def __init__(self, registry: CapabilityRegistry,
                 dna_registry: DNARegistry,
                 llm_client: Optional[Any] = None,
                 mode: DecompositionMode = DecompositionMode.PATTERN_FIRST):
        self.registry = registry
        self.dna_registry = dna_registry
        self.llm_client = llm_client  # Optional — can be set later
        self.mode = mode

    def decompose(self, intent: Intent, llm_client: Optional[Any] = None) -> DecompositionNode:
        """
        Main entry point: decompose an Intent into a tree of requirements.
        Returns root node with children.
        """
        if llm_client:
            self.llm_client = llm_client

        ctx = DecompositionContext(
            registry=self.registry,
            dna_registry=self.dna_registry,
            domain_knowledge={},
            depth_limit=intent.max_depth,
            mode=self.mode,
        )

        root = DecompositionNode(
            id="root",
            description=intent.description,
            estimated_complexity="high",
            depth=0,
        )

        self._decompose_node(root, intent, ctx)

        return root

    def get_requirements_list(self, root: DecompositionNode) -> list[DecompositionNode]:
        """Flatten tree into list of unresolved requirements."""
        return root.subtree_requirements

    # ─── Internal Methods ──────────────────────────────────────

    def _decompose_node(self, node: DecompositionNode,
                         intent: Intent, ctx: DecompositionContext) -> None:
        """Recursively decompose a single node."""

        # Termination: depth limit
        if node.depth > ctx.depth_limit:
            node.termination_candidate = True
            node.metadata["termination_reason"] = "depth_limit"
            return

        # Strategy 1: Check DNA registry for matching pattern
        if ctx.mode in (DecompositionMode.PATTERN_FIRST, DecompositionMode.PATTERN_FIRST):
            dna_match = self._try_dna_match(node, intent, ctx)
            if dna_match:
                ctx.stats["dna_hits"] += 1
                return

        # Strategy 2: Attempt to resolve directly from capability registry
        direct_match = self._try_direct_resolution(node, intent, ctx)
        if direct_match:
            return

        # Strategy 3: Template-based decomposition
        if ctx.mode in (DecompositionMode.PATTERN_FIRST, DecompositionMode.TEMPLATE_FIRST):
            template_match = self._try_template_decomposition(node, intent, ctx)
            if template_match:
                ctx.stats["template_hits"] += 1
                return

        # Strategy 4: LLM-based decomposition
        if self.llm_client:
            self._try_llm_decomposition(node, intent, ctx)
        else:
            # Mark as terminal requirement if no LLM available
            node.termination_candidate = True
            node.metadata["termination_reason"] = "no_llm_client"

    def _try_dna_match(self, node: DecompositionNode,
                        intent: Intent, ctx: DecompositionContext) -> bool:
        """Check if there's an existing Architecture DNA for this pattern."""
        candidates = self.dna_registry.find_by_pattern(
            task_patterns=[intent.domain],
            required_capabilities=[],
            min_fitness=0.7,
        )

        if candidates:
            best = max(candidates, key=lambda d: d.fitness_score)
            node.metadata["dna_match"] = best.id
            node.metadata["dna_template"] = best.template_graph
            node.termination_candidate = True
            node.estimated_complexity = "low"
            return True
        return False

    def _try_direct_resolution(self, node: DecompositionNode,
                                intent: Intent, ctx: DecompositionContext) -> bool:
        """Try to find a single capability that handles the whole requirement."""
        candidates, scores = ctx.registry.search(
            query=node.description,
            domain=intent.domain,
            semantic=True,
            limit=5,
        )

        # Accept if confidence exceeds routing threshold
        if candidates and scores[0] >= candidates[0].routing.confidence_threshold:
            node.resolved_capability = candidates[0].id
            node.capability_hint = candidates[0].id
            node.termination_candidate = True
            node.estimated_complexity = "low"
            node.metadata["resolution_strategy"] = "direct_match"
            node.metadata["match_score"] = scores[0]
            return True
        return False

    def _try_template_decomposition(self, node: DecompositionNode,
                                      intent: Intent, ctx: DecompositionContext) -> bool:
        """
        Template-based decomposition for known task patterns.
        Uses hardcoded templates before falling back to LLM.
        """
        domain = intent.domain.lower()

        # Register known decomposition templates
        template = self._get_template(domain, node.description)
        if template:
            for i, sub_task_desc in enumerate(template["subtasks"]):
                child = DecompositionNode(
                    id=f"{node.id}.{i+1}",
                    description=sub_task_desc["description"],
                    capability_hint=sub_task_desc.get("capability_hint"),
                    estimated_complexity=sub_task_desc.get("complexity", "medium"),
                    depth=node.depth + 1,
                )
                # Recurse into child
                self._decompose_node(child, intent, ctx)
                node.children.append(child)
            return True
        return False

    def _try_llm_decomposition(self, node: DecompositionNode,
                                intent: Intent, ctx: DecompositionContext) -> None:
        """LLM-based decomposition with structured output and validation."""

        # Build registry summary for context
        capabilities = ctx.registry.list_capabilities(domain=intent.domain)
        registry_summary = ", ".join(
            f"{c.id} ({', '.join(c.routing.task_types)})"
            for c in capabilities[:20]
        )

        prompt = self._build_decomposition_prompt(
            task_description=node.description,
            domain=intent.domain,
            constraints=intent.constraints,
            registry_summary=registry_summary,
        )

        # Structured output schema for LLM
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "description": {"type": "string"},
                    "required_input_schema": {"type": "object", "properties": {
                        "fields": {"type": "array", "items": {"type": "object"}}
                    }},
                    "expected_output_schema": {"type": "object", "properties": {
                        "fields": {"type": "array", "items": {"type": "object"}}
                    }},
                    "estimated_complexity": {"type": "string", "enum": ["low", "medium", "high"]},
                    "capability_hint": {"type": "string"},
                    "termination_candidate": {"type": "boolean"},
                    "human_gate_required": {"type": "boolean"},
                },
                "required": ["id", "description", "estimated_complexity"],
            },
        }

        try:
            import json as json_mod

            response = self.llm_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a task decomposition engine. Output valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )

            raw = json_mod.loads(response.choices[0].message.content)
            ctx.stats["llm_calls"] += 1

            for i, item in enumerate(raw.get("subtasks", [])):
                # Validate against schema
                validated = self._validate_decomposition_item(item, schema["items"]["properties"])

                child = DecompositionNode(
                    id=f"{node.id}.{i+1}",
                    description=validated.get("description", item.get("description", "unknown")),
                    estimated_complexity=validated.get("estimated_complexity", "medium"),
                    capability_hint=validated.get("capability_hint"),
                    termination_candidate=validated.get("termination_candidate", False),
                    human_gate_required=validated.get("human_gate_required", False),
                    metadata={"source": "llm"},
                    depth=node.depth + 1,
                )

                # Validate schemas if provided
                for schema_key in ("required_input_schema", "expected_output_schema"):
                    if schema_key in validated:
                        try:
                            child.__dict__[schema_key] = DataSchema(
                                name=f"{child.id}_{schema_key}",
                                fields=[
                                    SchemaField(**f)
                                    for f in validated[schema_key].get("fields", [])
                                ],
                            )
                        except Exception:
                            pass  # Schema validation failed; leave as None

                # Recurse
                self._decompose_node(child, intent, ctx)
                node.children.append(child)

        except Exception as e:
            # LLM decomposition failed — mark as requiring human attention
            node.termination_candidate = True
            node.metadata["decomposition_error"] = str(e)
            node.metadata["termination_reason"] = "llm_error"

    def _build_decomposition_prompt(self, task_description: str, domain: str,
                                     constraints: list[str], registry_summary: str) -> str:
        return f"""You are decomposing a task for an autonomous agent system.
The system has capabilities it can invoke. Your job is to break this task into
2-5 sub-tasks that the system can execute or further decompose.

TASK: {task_description}
DOMAIN: {domain}
CONSTRAINTS: {json.dumps(constraints)}
AVAILABLE CAPABILITIES IN REGISTRY: {registry_summary}

Rules:
1. Each sub-task must be simpler than the parent task
2. Sub-tasks should be maximally independent (minimize data dependencies)
3. Each sub-task should map to a known capability if possible
4. If a sub-task is primitive (e.g., arithmetic, data formatting), mark it as termination_candidate
5. If a sub-task requires human judgment, mark human_gate_required as true

Respond with ONLY valid JSON:
{{
  "subtasks": [
    {{
      "id": "unique_id",
      "description": "What this sub-task does",
      "estimated_complexity": "low|medium|high",
      "capability_hint": "suggested_capability_id_or_null",
      "termination_candidate": true|false,
      "human_gate_required": true|false,
      "required_input_schema": {{
        "fields": [
          {{"name": "field_name", "type": "string", "required": true}}
        ]
      }},
      "expected_output_schema": {{
        "fields": [
          {{"name": "field_name", "type": "string", "required": true}}
        ]
      }}
    }}
  ]
}}"""

    @staticmethod
    def _validate_decomposition_item(item: dict, schema_props: dict) -> dict:
        """Validate and coerce a decomposition item against expected schema."""
        validated = {}
        for key, prop_def in schema_props.items():
            if key in item:
                expected_type = prop_def.get("type", "string")
                value = item[key]
                # Type coercion / validation
                if expected_type == "string" and isinstance(value, str):
                    validated[key] = value
                elif expected_type == "boolean" and isinstance(value, bool):
                    validated[key] = value
                elif expected_type == "array" and isinstance(value, list):
                    validated[key] = value
                elif expected_type == "object" and isinstance(value, dict):
                    validated[key] = value
        return validated

    # ─── Template Library ──────────────────────────────────────

    TEMPLATES = {
        "research": {
            "subtasks": [
                {"id": "search", "description": "Search for relevant information",
                 "estimated_complexity": "low", "capability_hint": "web_search",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "analyze", "description": "Analyze retrieved information",
                 "estimated_complexity": "medium", "capability_hint": "text_analyzer",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "synthesize", "description": "Synthesize findings into summary",
                 "estimated_complexity": "medium", "capability_hint": "report_generator",
                 "termination_candidate": False, "human_gate_required": False},
            ]
        },
        "content_generation": {
            "subtasks": [
                {"id": "research", "description": "Gather context and source material",
                 "estimated_complexity": "low", "capability_hint": "web_search",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "outline", "description": "Create content outline/structure",
                 "estimated_complexity": "medium", "capability_hint": "content_planner",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "draft", "description": "Generate initial content draft",
                 "estimated_complexity": "medium", "capability_hint": "text_generator",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "review", "description": "Review and refine content quality",
                 "estimated_complexity": "medium", "capability_hint": "content_reviewer",
                 "termination_candidate": False, "human_gate_required": True},
            ]
        },
        "data_analysis": {
            "subtasks": [
                {"id": "collect", "description": "Collect and retrieve relevant data",
                 "estimated_complexity": "low", "capability_hint": "data_retriever",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "clean", "description": "Clean and validate data",
                 "estimated_complexity": "low", "capability_hint": "data_validator",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "analyze", "description": "Perform analytical operations",
                 "estimated_complexity": "high", "capability_hint": "data_analyzer",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "visualize", "description": "Generate visualizations or reports",
                 "estimated_complexity": "medium", "capability_hint": "report_generator",
                 "termination_candidate": False, "human_gate_required": False},
            ]
        },
        "financial_analysis": {
            "subtasks": [
                {"id": "data_retrieval", "description": "Retrieve financial data from sources",
                 "estimated_complexity": "low", "capability_hint": "sec_filing_retriever",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "analysis", "description": "Analyze earnings quality and financials",
                 "estimated_complexity": "high", "capability_hint": "earnings_analyzer",
                 "termination_candidate": False, "human_gate_required": False},
                {"id": "compliance_review", "description": "Compliance review of findings",
                 "estimated_complexity": "medium", "capability_hint": None,
                 "termination_candidate": False, "human_gate_required": True},
                {"id": "memo_generation", "description": "Generate investor memo",
                 "estimated_complexity": "medium", "capability_hint": "report_generator",
                 "termination_candidate": False, "human_gate_required": False},
            ]
        },
    }

    def _get_template(self, domain: str, description: str) -> Optional[dict]:
        """Check if a template matches this domain/description."""
        desc_lower = description.lower()

        # Direct domain match
        if domain in self.TEMPLATES:
            return self.TEMPLATES[domain]

        # Keyword matching
        for template_name, template in self.TEMPLATES.items():
            keywords = template_name.split("_")
            if any(kw in desc_lower for kw in keywords):
                return template

        return None
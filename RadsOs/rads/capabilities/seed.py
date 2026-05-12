"""
Seed capabilities — the bootstrap library that makes RADS
useful out of the box. These are the "primitive" capabilities
that the system can compose to solve higher-level problems.
"""

from .models import CapabilityContract, ExecutionProfile, FitnessMetrics, RoutingSpec


# ─── Text Processing ────────────────────────────────────────

TEXT_SUMMARIZER = CapabilityContract(
    id="text_summarizer_v1",
    name="Text Summarizer",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "text_summary_input",
            "fields": [
                {"name": "text", "type": "string", "required": True,
                 "description": "Text to summarize"},
                {"name": "max_length", "type": "integer", "required": False,
                 "default": 100},
            ],
        },
        "output_schema": {
            "name": "text_summary_output",
            "fields": [
                {"name": "summary", "type": "string", "required": True},
                {"name": "compression_ratio", "type": "number", "required": True},
            ],
        },
        "side_effects": {
            "filesystem_read": False,
            "filesystem_write": False,
            "network": False,
        },
    },
    execution=ExecutionProfile(
        deterministic=False,
        parallelizable=True,
        retryable=True,
        timeout_ms=15000,
    ),
    routing=RoutingSpec(
        task_types=["text_summarization", "text_processing", "content_generation"],
        confidence_threshold=0.8,
    ),
    fitness=FitnessMetrics(
        reliability=0.95,
        accuracy=0.88,
        latency_p50_ms=3000,
        latency_p99_ms=8000,
    ),
    description="Summarizes long text into concise summaries of specified length.",
    tags=["text", "nlp", "summarization"],
)

TEXT_CLASSIFIER = CapabilityContract(
    id="text_classifier_v1",
    name="Text Classifier",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "text_classifier_input",
            "fields": [
                {"name": "text", "type": "string", "required": True},
                {"name": "categories", "type": "array", "required": False,
                 "default": ["positive", "negative", "neutral"]},
            ],
        },
        "output_schema": {
            "name": "text_classifier_output",
            "fields": [
                {"name": "category", "type": "string", "required": True},
                {"name": "confidence", "type": "number", "required": True},
                {"name": "all_scores", "type": "object", "required": False},
            ],
        },
        "side_effects": {"filesystem_read": False, "filesystem_write": False, "network": False},
    },
    execution=ExecutionProfile(deterministic=False, parallelizable=True, timeout_ms=5000),
    routing=RoutingSpec(
        task_types=["text_classification", "sentiment_analysis", "content_moderation"],
        confidence_threshold=0.85,
    ),
    fitness=FitnessMetrics(reliability=0.92, accuracy=0.89, latency_p50_ms=1500),
    description="Classifies text into predefined or discovered categories.",
    tags=["text", "nlp", "classification"],
)

ENTITY_EXTRACTOR = CapabilityContract(
    id="entity_extractor_v1",
    name="Entity Extractor",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "entity_extraction_input",
            "fields": [
                {"name": "text", "type": "string", "required": True},
                {"name": "entity_types", "type": "array", "required": False},
            ],
        },
        "output_schema": {
            "name": "entity_extraction_output",
            "fields": [
                {"name": "entities", "type": "array", "required": True},
                {"name": "extraction_confidence", "type": "number", "required": True},
            ],
        },
        "side_effects": {"filesystem_read": False, "filesystem_write": False, "network": False},
    },
    execution=ExecutionProfile(deterministic=False, parallelizable=True, timeout_ms=8000),
    routing=RoutingSpec(
        task_types=["entity_extraction", "nlp", "information_extraction"],
        confidence_threshold=0.8,
    ),
    fitness=FitnessMetrics(reliability=0.90, accuracy=0.86, latency_p50_ms=4000),
    description="Extracts named entities (people, organizations, locations, etc.) from text.",
    tags=["text", "nlp", "entities"],
)

# ─── Data Processing ────────────────────────────────────────

DATA_VALIDATOR = CapabilityContract(
    id="data_validator_v1",
    name="Data Validator",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "data_validator_input",
            "fields": [
                {"name": "data", "type": "object", "required": True},
                {"name": "schema", "type": "object", "required": True},
            ],
        },
        "output_schema": {
            "name": "data_validator_output",
            "fields": [
                {"name": "valid", "type": "boolean", "required": True},
                {"name": "errors", "type": "array", "required": True},
            ],
        },
        "side_effects": {"filesystem_read": False, "filesystem_write": False, "network": False},
    },
    execution=ExecutionProfile(deterministic=True, parallelizable=True, timeout_ms=2000),
    routing=RoutingSpec(
        task_types=["data_validation", "schema_validation", "data_quality"],
        confidence_threshold=0.95,
    ),
    fitness=FitnessMetrics(reliability=0.99, accuracy=0.98, latency_p50_ms=500),
    description="Validates data against a JSON schema, returning validation results.",
    tags=["data", "validation", "primitive"],
    dependencies=[],
)

DATA_TRANSFORMER = CapabilityContract(
    id="data_transformer_v1",
    name="Data Transformer",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "data_transformer_input",
            "fields": [
                {"name": "data", "type": "object", "required": True},
                {"name": "transformation_rules", "type": "object", "required": True},
            ],
        },
        "output_schema": {
            "name": "data_transformer_output",
            "fields": [
                {"name": "transformed_data", "type": "object", "required": True},
                {"name": "transformation_log", "type": "array", "required": False},
            ],
        },
        "side_effects": {"filesystem_read": False, "filesystem_write": False, "network": False},
    },
    execution=ExecutionProfile(deterministic=True, parallelizable=True, timeout_ms=5000),
    routing=RoutingSpec(
        task_types=["data_transformation", "data_processing", "etl"],
        confidence_threshold=0.9,
    ),
    fitness=FitnessMetrics(reliability=0.97, accuracy=0.96, latency_p50_ms=1500),
    description="Transforms structured data according to specified rules.",
    tags=["data", "transformation", "etl"],
)

# ─── Retrieval ──────────────────────────────────────────────

WEB_SEARCH = CapabilityContract(
    id="web_search_v1",
    name="Web Search",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "web_search_input",
            "fields": [
                {"name": "query", "type": "string", "required": True},
                {"name": "max_results", "type": "integer", "required": False, "default": 10},
            ],
        },
        "output_schema": {
            "name": "web_search_output",
            "fields": [
                {"name": "results", "type": "array", "required": True},
                {"name": "source_count", "type": "integer", "required": True},
            ],
        },
        "side_effects": {"filesystem_read": False, "filesystem_write": False, "network": True},
    },
    execution=ExecutionProfile(deterministic=False, parallelizable=True, retryable=True, timeout_ms=10000),
    routing=RoutingSpec(
        task_types=["web_search", "information_retrieval", "research"],
        confidence_threshold=0.7,
    ),
    fitness=FitnessMetrics(reliability=0.88, accuracy=0.82, latency_p50_ms=4000),
    description="Searches the web for information matching a query.",
    tags=["search", "retrieval", "web", "network"],
    safety_level="sandboxed",
)

DOCUMENT_RETRIEVER = CapabilityContract(
    id="document_retriever_v1",
    name="Document Retriever",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "doc_retrieval_input",
            "fields": [
                {"name": "query", "type": "string", "required": True},
                {"name": "knowledge_base_id", "type": "string", "required": True},
                {"name": "top_k", "type": "integer", "required": False, "default": 5},
            ],
        },
        "output_schema": {
            "name": "doc_retrieval_output",
            "fields": [
                {"name": "documents", "type": "array", "required": True},
                {"name": "relevance_scores", "type": "array", "required": True},
            ],
        },
        "side_effects": {"filesystem_read": True, "filesystem_write": False, "network": False},
    },
    execution=ExecutionProfile(deterministic=False, parallelizable=True, timeout_ms=5000),
    routing=RoutingSpec(
        task_types=["document_retrieval", "rag", "knowledge_lookup"],
        confidence_threshold=0.75,
    ),
    fitness=FitnessMetrics(reliability=0.91, accuracy=0.87, latency_p50_ms=2500),
    description="Retrieves relevant documents from a knowledge base using semantic search.",
    tags=["retrieval", "rag", "knowledge", "search"],
)

# ─── Content Generation ─────────────────────────────────────

REPORT_GENERATOR = CapabilityContract(
    id="report_generator_v1",
    name="Report Generator",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "report_input",
            "fields": [
                {"name": "data", "type": "object", "required": True},
                {"name": "template", "type": "string", "required": False},
                {"name": "format", "type": "string", "required": False, "default": "markdown"},
            ],
        },
        "output_schema": {
            "name": "report_output",
            "fields": [
                {"name": "report", "type": "string", "required": True},
                {"name": "metadata", "type": "object", "required": False},
            ],
        },
        "side_effects": {"filesystem_read": False, "filesystem_write": True, "network": False},
    },
    execution=ExecutionProfile(deterministic=False, parallelizable=False, retryable=False, timeout_ms=30000),
    routing=RoutingSpec(
        task_types=["report_generation", "content_generation", "writing"],
        confidence_threshold=0.8,
    ),
    fitness=FitnessMetrics(reliability=0.93, accuracy=0.87, latency_p50_ms=12000),
    description="Generates structured reports from structured data and templates.",
    tags=["writing", "generation", "reports"],
)

# ─── Human Gate ─────────────────────────────────────────────

HUMAN_REVIEW_GATE = CapabilityContract(
    id="human_review_gate_v1",
    name="Human Review Gate",
    version="1.0.0",
    interface={
        "input_schema": {
            "name": "human_review_input",
            "fields": [
                {"name": "content", "type": "object", "required": True},
                {"name": "review_instructions", "type": "string", "required": True},
            ],
        },
        "output_schema": {
            "name": "human_review_output",
            "fields": [
                {"name": "approved", "type": "boolean", "required": True},
                {"name": "reviewer", "type": "string", "required": True},
                {"name": "comments", "type": "string", "required": False},
            ],
        },
        "side_effects": {"filesystem_read": False, "filesystem_write": False, "network": False, "memory_mutation": True},
    },
    execution=ExecutionProfile(
        deterministic=False,
        parallelizable=False,
        retryable=False,
        timeout_ms=3600000,  # 1 hour — wait for human
    ),
    routing=RoutingSpec(
        task_types=["human_review", "governance", "approval"],
        confidence_threshold=1.0,  # Only matches when explicitly requested
    ),
    fitness=FitnessMetrics(reliability=0.99, accuracy=1.0, latency_p50_ms=600000),
    description="Pauses execution for human review and approval.",
    tags=["governance", "human", "gate"],
    owner="human",
    safety_level="trusted",
)


# ─── Bootstrap Loader ──────────────────────────────────────

SEED_CAPABILITIES = [
    TEXT_SUMMARIZER,
    TEXT_CLASSIFIER,
    ENTITY_EXTRACTOR,
    DATA_VALIDATOR,
    DATA_TRANSFORMER,
    WEB_SEARCH,
    DOCUMENT_RETRIEVER,
    REPORT_GENERATOR,
    HUMAN_REVIEW_GATE,
]


def bootstrap_registry(registry: CapabilityRegistry) -> int:
    """Load all seed capabilities into the registry. Returns count registered."""
    count = 0
    for cap in SEED_CAPABILITIES:
        try:
            registry.register(cap)
            count += 1
        except Exception as e:
            logger = __import__('logging').getLogger("rads.seed")
            logger.warning(f"Failed to register {cap.id}: {e}")
    return count
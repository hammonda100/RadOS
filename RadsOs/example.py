"""
Full end-to-end example of RadOS in action.
Demonstrates the complete pipeline: register → intent → decompose → 
synthesize → validate → execute → evaluate → evolve.
"""

import asyncio
from rads import RADS, Intent, CapabilityContract, ExecutionProfile
from rads.models import FitnessMetrics, RoutingSpec, SchemaField, HumanOversight
from rads.capabilities.seed import bootstrap_registry


async def main():
    # ── Initialize RadOS ──
    rads = RADS(enable_evolution=True)
    
    # Bootstrap with seed capabilities
    count = bootstrap_registry(rads.registry)
    print(f"✓ Registered {count} seed capabilities")
    
    # Register a custom capability
    custom_analyzer = CapabilityContract(
        id="custom_earnings_analyzer",
        name="Earnings Analyzer",
        interface={
            "input_schema": {
                "fields": [
                    SchemaField(name="earnings_data", type="object", required=True),
                    SchemaField(name="metrics", type="array", required=False, default=[]),
                ]
            },
            "output_schema": {
                "fields": [
                    SchemaField(name="analysis", type="object", required=True),
                    SchemaField(name="risk_flags", type="array", required=True),
                ]
            },
            "side_effects": {},
        },
        execution=ExecutionProfile(
            deterministic=False,
            parallelizable=False,
            timeout_ms=15000,
        ),
        routing=RoutingSpec(
            task_types=["financial_analysis", "earnings_analysis"],
            confidence_threshold=0.8,
        ),
        fitness=FitnessMetrics(
            reliability=0.93, accuracy=0.90,
            latency_p50_ms=8000, invocation_count=42,
        ),
        tags=["finance", "analysis"],
    )
    rads.register_capability(custom_analyzer)
    print("✓ Registered custom earnings analyzer")
    
    # ── Define an intent ──
    intent = Intent(
        description="Analyze Q3 earnings data and generate investor memo",
        domain="financial_analysis",
        quality_gates=[
            {"metric": "accuracy", "operator": ">", "threshold": 0.85},
            {"metric": "latency", "operator": "<", "threshold": 30.0},
        ],
        constraints=["use_only_public_data", "no_forward_looking_statements"],
        human_oversight=HumanOversight.REVIEW_FINAL,
        budget={"max_latency_ms": 60000, "max_cost_usd": 0.50},
    )
    
    print(f"\n→ Processing intent: {intent.description}")
    print(f"  Domain: {intent.domain}")
    print(f"  Quality gates: {intent.quality_gates}")
    
    # ── Execute the pipeline ──
    result = await rads.process(
        intent,
        context={"earnings_data": {"revenue": 1.2e9, "quarter": "Q3"}}
    )
    
    # ── Display results ──
    print(f"\n{'='*60}")
    print(f"  RESULT: {result.status}")
    print(f"{'='*60}")
    
    if result.warnings:
        print(f"\n⚠ Warnings ({len(result.warnings)}):")
        for w in result.warnings:
            print(f"  - {w}")
    
    if result.errors:
        print(f"\n✗ Errors ({len(result.errors)}):")
        for k, v in result.errors.items():
            print(f"  {k}: {v}")
    
    if result.architecture:
        print(f"\n📐 Architecture ({len(result.architecture.get('nodes', []))} nodes, "
              f"{len(result.architecture.get('edges', []))} edges):")
        for node in result.architecture.get("nodes", []):
            cap = node.get("capability", "—")
            deps = node.get("depends_on", [])
            dep_str = f" (after {deps})" if deps else ""
            print(f"  ▸ {node['id']} [{cap}]{dep_str}")
        
        if result.architecture.get("parallel_groups"):
            print(f"  ‖ Parallel: {result.architecture['parallel_groups']}")
        
        if result.architecture.get("governance_gates"):
            for gate in result.architecture["governance_gates"]:
                print(f"  🔒 Gate: {gate.get('id')} — {gate.get('type')}")
    
    if result.eval_report:
        eval_result = result.eval_report.evaluation
        print(f"\n📊 Evaluation:")
        print(f"  Functional:   {eval_result.functional_score:.2f}")
        print(f"  Quality:      {eval_result.quality_score:.2f}")
        print(f"  Efficiency:   {eval_result.efficiency_score:.2f}")
        print(f"  Reliability:  {eval_result.reliability_score:.2f}")
        print(f"  ──────────────────────────")
        print(f"  Composite:    {eval_result.composite_score:.2f}")
        
        if result.eval_report.dna_persisted:
            print(f"  ✅ Architecture DNA persisted: {result.eval_report.dna_id}")
        
        if result.eval_report.improvements:
            print(f"\n  💡 Improvement opportunities:")
            for imp in result.eval_report.improvements:
                print(f"     [{imp['type']}] {imp['node']}: {imp['suggestion']}")
    
    if result.outputs:
        print(f"\n📤 Outputs:")
        for key, value in result.outputs.items():
            preview = str(value)[:100] + ("..." if len(str(value)) > 100 else "")
            print(f"  {key}: {preview}")
    
    print(f"\n{'='*60}")
    return result


if __name__ == "__main__":
    asyncio.run(main())
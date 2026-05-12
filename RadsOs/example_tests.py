"""
Example test suite demonstrating the regression testing framework.
"""

import asyncio
from rads import RADS, Intent
from rads.testing import TestCase, ArchitectureTester
from rads.models import HumanOversight
from rads.capabilities.seed import bootstrap_registry


async def main():
    rads = RADS(enable_evolution=True)
    bootstrap_registry(rads.registry)
    tester = ArchitectureTester(rads)

    test_cases = [
        TestCase(
            name="Simple data validation",
            intent=Intent(
                description="Validate a JSON data object against a schema",
                domain="data_validation",
                quality_gates=[{"metric": "accuracy", "operator": ">", "threshold": 0.8}],
            ),
            context={
                "data": {"name": "Test", "value": 42, "active": True},
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "value": {"type": "integer"},
                        "active": {"type": "boolean"},
                    },
                    "required": ["name", "value", "active"],
                },
            },
            expected_status=ExecutionStatus.COMPLETED,
            expected_outputs_contain=["validation_result"],
        ),

        TestCase(
            name="Text processing pipeline",
            intent=Intent(
                description="Classify the sentiment of customer feedback texts",
                domain="text_classification",
                quality_gates=[{"metric": "accuracy", "operator": ">", "threshold": 0.7}],
                human_oversight=HumanOversight.NONE,
            ),
            context={
                "texts": [
                    "This product is amazing and exceeded my expectations!",
                    "Terrible experience, would not recommend.",
                    "The service was okay, nothing special.",
                ]
            },
            expected_status=ExecutionStatus.COMPLETED,
            max_latency_ms=10000,
        ),

        TestCase(
            name="Governance-gated report",
            intent=Intent(
                description="Generate and review a financial analysis report",
                domain="financial_analysis",
                human_oversight=HumanOversight.REVIEW_FINAL,
                budget={"max_latency_ms": 30000, "max_cost_usd": 0.25},
            ),
            context={
                "metrics": {"revenue": 1000000, "growth": 0.15},
            },
            expected_status=ExecutionStatus.COMPLETED,
            min_composite_score=0.7,
        ),
    ]

    report = await tester.run_suite(test_cases)
    tester.print_report(report)


from rads.models import ExecutionStatus

if __name__ == "__main__":
    asyncio.run(main())
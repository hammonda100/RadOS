"""
Testing framework for RadOS architectures.
Enables regression testing, performance benchmarking, and DNA validation.
"""

from __future__ import annotations
from typing import Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import asyncio

from .models import Intent, ExecutionStatus
from .orchestrator import RADS, RADSResult


@dataclass
class TestCase:
    """A single test case for architecture regression."""
    name: str
    intent: Intent
    context: dict[str, Any]
    expected_status: ExecutionStatus
    min_composite_score: float = 0.7
    max_latency_ms: Optional[int] = None
    expected_outputs_contain: Optional[list[str]] = None
    must_not_error_on: Optional[list[str]] = None
    tags: list[str] = field(default_factory=list)


@dataclass
class TestResult:
    """Result of a single test execution."""
    name: str
    passed: bool
    duration_ms: float
    result: RADSResult
    checks: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class TestReport:
    """Aggregate test report."""
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    avg_duration_ms: float = 0.0
    results: list[TestResult] = field(default_factory=list)
    generated_at: str = ""


class ArchitectureTester:
    """
    Regression and performance testing for RadOS architectures.
    Run tests to ensure DNA persistence doesn't introduce regressions.
    """

    def __init__(self, rads: RADS):
        self.rads = rads

    async def run_test(self, test_case: TestCase) -> TestResult:
        """Execute a single test case and validate results."""
        start = datetime.now()
        result = await self.rads.process(test_case.intent, test_case.context)
        duration = (datetime.now() - start).total_seconds() * 1000

        checks = []
        errors = []

        # Check 1: Status
        status_pass = result.status == test_case.expected_status.value
        checks.append({"check": "status", "expected": test_case.expected_status.value,
                        "actual": result.status, "passed": status_pass})
        if not status_pass:
            errors.append(f"Expected status {test_case.expected_status.value}, got {result.status}")

        # Check 2: Composite score
        if test_case.min_composite_score and result.eval_report:
            score = result.eval_report.evaluation.composite_score
            score_pass = score >= test_case.min_composite_score
            checks.append({"check": "min_composite_score", "threshold": test_case.min_composite_score,
                            "actual": score, "passed": score_pass})
            if not score_pass:
                errors.append(f"Composite score {score:.3f} below threshold {test_case.min_composite_score}")

        # Check 3: Latency
        if test_case.max_latency_ms and result.telemetry:
            latency = result.telemetry.get("total_latency_ms", 0)
            latency_pass = latency <= test_case.max_latency_ms
            checks.append({"check": "max_latency", "threshold_ms": test_case.max_latency_ms,
                            "actual_ms": latency, "passed": latency_pass})
            if not latency_pass:
                errors.append(f"Latency {latency}ms exceeds budget {test_case.max_latency_ms}ms")

        # Check 4: Expected outputs
        if test_case.expected_outputs_contain:
            for expected_key in test_case.expected_outputs_contain:
                present = expected_key in result.outputs
                checks.append({"check": f"output_{expected_key}", "expected": True,
                                "actual": present, "passed": present})
                if not present:
                    errors.append(f"Missing expected output: {expected_key}")

        # Check 5: Must-not-error
        if test_case.must_not_error_on:
            for node_id in test_case.must_not_error_on:
                has_error = node_id in result.errors
                checks.append({"check": f"no_error_on_{node_id}", "expected": False,
                                "actual": has_error, "passed": not has_error})
                if has_error:
                    errors.append(f"Unexpected error on node: {node_id}")

        passed = len(errors) == 0
        return TestResult(
            name=test_case.name,
            passed=passed,
            duration_ms=duration,
            result=result,
            checks=checks,
            errors=errors,
        )

    async def run_suite(self, test_cases: list[TestCase]) -> TestReport:
        """Execute a full test suite."""
        results = []
        total_duration = 0

        for tc in test_cases:
            result = await self.run_test(tc)
            results.append(result)
            total_duration += result.duration_ms

        passed = sum(1 for r in results if r.passed)
        failed = sum(1 for r in results if not r.passed)

        return TestReport(
            total=len(test_cases),
            passed=passed,
            failed=failed,
            avg_duration_ms=total_duration / max(len(test_cases), 1),
            results=results,
            generated_at=datetime.utcnow().isoformat(),
        )

    def print_report(self, report: TestReport) -> None:
        """Pretty-print a test report."""
        print(f"\n{'='*70}")
        print(f"  RadOS Test Report — {report.generated_at}")
        print(f"  {report.passed}/{report.total} passed, {report.failed} failed")
        print(f"  Avg duration: {report.avg_duration_ms:.0f}ms")
        print(f"{'='*70}")

        for result in report.results:
            status = "✅ PASS" if result.passed else "❌ FAIL"
            print(f"\n  {status} — {result.name} ({result.duration_ms:.0f}ms)")

            if result.errors:
                for err in result.errors:
                    print(f"       ⚠ {err}")

            for check in result.checks:
                c = "✓" if check["passed"] else "✗"
                print(f"     {c} {check['check']}")
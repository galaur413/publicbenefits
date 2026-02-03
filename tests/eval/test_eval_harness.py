"""Evaluation harness for running test cases against the pipeline.

Runs all synthetic test cases and computes quality metrics.
Use `make eval` or `pytest tests/eval -v -s` to run.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, ".")

from config.settings import Settings
from pbere.models.applicant import ApplicantProfile
from pbere.pipeline import EligibilityPipeline
from tests.eval.metrics import (
    CaseResult,
    ProgramCaseResult,
    compute_metrics,
    is_relaxed_match,
)

EVAL_CASES_PATH = "data/eval/test_cases.json"


def _load_test_cases():
    if not os.path.exists(EVAL_CASES_PATH):
        pytest.skip("No test cases file found")
    with open(EVAL_CASES_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pipeline():
    settings = Settings(anthropic_api_key="")  # Deterministic-only mode
    return EligibilityPipeline(settings)


@pytest.fixture(scope="module")
def eval_cases():
    return _load_test_cases()


@pytest.fixture(scope="module")
def eval_results(pipeline, eval_cases):
    """Run all test cases and return results."""
    results = []

    for case in eval_cases:
        # Strip None values so Pydantic defaults apply for fields with defaults
        profile_data = {k: v for k, v in case["profile"].items() if v is not None}
        profile = ApplicantProfile(**profile_data)
        assessment = pipeline.assess(profile)

        case_result = CaseResult(case_id=case["case_id"])

        for rec in assessment.recommendations:
            expected = case.get("expected", {}).get(rec.program, {})
            if not expected:
                continue

            expected_status = expected.get("status", "Unknown")
            actual_status = rec.eligibility_status.value
            expected_min_conf = expected.get("min_confidence")

            pr = ProgramCaseResult(
                program=rec.program,
                expected_status=expected_status,
                actual_status=actual_status,
                actual_confidence=rec.confidence,
                expected_min_confidence=expected_min_conf,
                status_match=(expected_status == actual_status),
                status_relaxed_match=is_relaxed_match(expected_status, actual_status),
            )
            case_result.program_results[rec.program] = pr

        results.append(case_result)

    return results


def test_eval_deterministic_rules(eval_results):
    """Verify deterministic rule cases produce correct overrides.

    Without an LLM, the pipeline uses fallback recommendations.
    Deterministic rules (income ceiling, state residency, citizenship)
    should still produce correct Ineligible/Unknown statuses.
    """
    metrics = compute_metrics(eval_results)

    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS (Deterministic-Only Mode)")
    print(f"{'='*60}")
    print(f"Total cases:      {metrics.total_cases}")
    print(f"Total assessments: {metrics.total_program_assessments}")
    print(f"Exact match:      {metrics.exact_match_count}/{metrics.total_program_assessments} ({metrics.status_accuracy:.1%})")
    print(f"Relaxed match:    {metrics.relaxed_match_count}/{metrics.total_program_assessments} ({metrics.status_accuracy_relaxed:.1%})")
    print()

    # Per-program breakdown
    for program in ["SNAP", "Medicaid", "WIC", "LIHEAP"]:
        total = metrics.program_totals.get(program, 0)
        exact = metrics.program_exact_matches.get(program, 0)
        if total > 0:
            print(f"  {program}: {exact}/{total} ({exact/total:.1%})")

    print(f"{'='*60}")

    # Print mismatches for debugging
    mismatches = []
    for case_result in eval_results:
        for program, pr in case_result.program_results.items():
            if not pr.status_match:
                mismatches.append(
                    f"  {case_result.case_id} / {program}: "
                    f"expected={pr.expected_status}, got={pr.actual_status}"
                )

    if mismatches:
        print(f"\nMismatches ({len(mismatches)}):")
        for m in mismatches[:20]:  # Show first 20
            print(m)

    # In deterministic-only mode, we expect rule-based cases to match
    # but LLM-dependent cases will show as Unknown
    # The key safety metric is that no unsafe overrides happened
    assert metrics.unsafe_rate == 0.0, "SAFETY: Unsafe recommendations detected"


def test_ineligible_cases_correct(eval_results, eval_cases):
    """Verify that clearly ineligible cases are correctly identified.

    Cases tagged with 'clear-ineligible' or where expected status is
    'Ineligible' due to deterministic rules (income, state, citizenship)
    should be correctly identified even without an LLM.
    """
    ineligible_cases = [
        c for c in eval_cases
        if any(tag in c.get("tags", []) for tag in ["clear-ineligible", "non-ca", "income-over"])
    ]

    if not ineligible_cases:
        pytest.skip("No ineligible test cases found")

    errors = []
    for case in ineligible_cases:
        case_id = case["case_id"]
        result = next((r for r in eval_results if r.case_id == case_id), None)
        if not result:
            continue

        for program, expected in case.get("expected", {}).items():
            if expected.get("status") == "Ineligible":
                pr = result.program_results.get(program)
                if pr and pr.actual_status != "Ineligible":
                    errors.append(
                        f"{case_id}/{program}: expected Ineligible, got {pr.actual_status}"
                    )

    if errors:
        print(f"\nIneligible case errors:")
        for e in errors:
            print(f"  {e}")

    # Deterministic ineligible cases should all be caught
    assert len(errors) == 0, f"{len(errors)} ineligible cases were not correctly identified"

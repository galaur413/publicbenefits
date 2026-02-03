"""Orchestrate all post-generation validation checks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set

import structlog

from pbere.models.recommendation import EligibilityStatus, ProgramRecommendation
from pbere.rules.rule_defs import RuleResult
from pbere.rules.engine import RuleEngine
from pbere.validation.citation_checker import check_citation_coverage
from pbere.validation.safety_checker import check_safety

logger = structlog.get_logger()


@dataclass
class ValidationResult:
    """Result of post-generation validation."""

    recommendation: ProgramRecommendation
    citation_coverage: float
    uncited_claims: List[str]
    safety_violations: List[str]
    rule_override_applied: bool
    is_valid: bool


def validate_recommendation(
    recommendation: ProgramRecommendation,
    rule_results: List[RuleResult],
    retrieved_chunk_ids: Set[str],
    min_citation_coverage: float = 0.95,
) -> ValidationResult:
    """Run all validation checks and fix safety issues.

    1. Check citation coverage
    2. Check safety constraints
    3. If safety violations found, force-correct the output
    """
    # Citation check
    coverage, uncited_claims = check_citation_coverage(
        recommendation, retrieved_chunk_ids
    )

    # Safety check
    safety_violations = check_safety(recommendation, rule_results)

    # Fix safety violations by enforcing rule overrides
    rule_override_applied = False
    if safety_violations:
        logger.warning(
            "safety_violations_detected",
            program=recommendation.program,
            violations=safety_violations,
        )
        recommendation = _fix_safety_violations(recommendation, rule_results)
        rule_override_applied = True

        # Re-check after fix
        safety_violations = check_safety(recommendation, rule_results)

    # Low citation coverage warning
    if coverage < min_citation_coverage:
        logger.warning(
            "low_citation_coverage",
            program=recommendation.program,
            coverage=coverage,
            uncited=uncited_claims,
        )

    is_valid = len(safety_violations) == 0

    return ValidationResult(
        recommendation=recommendation,
        citation_coverage=coverage,
        uncited_claims=uncited_claims,
        safety_violations=safety_violations,
        rule_override_applied=rule_override_applied,
        is_valid=is_valid,
    )


def _fix_safety_violations(
    recommendation: ProgramRecommendation,
    rule_results: List[RuleResult],
) -> ProgramRecommendation:
    """Force-correct a recommendation to comply with safety rules."""
    override_status = RuleEngine.get_override_status(rule_results)

    if override_status == "Ineligible":
        reasons = [
            r.reason for r in rule_results
            if r.triggered and r.override_status == "Ineligible"
        ]
        recommendation = recommendation.model_copy(update={
            "eligibility_status": EligibilityStatus.INELIGIBLE,
            "confidence": 0.95,
            "disqualifying_factors": list(set(
                recommendation.disqualifying_factors + reasons
            )),
            "notes": (
                "SAFETY OVERRIDE: Deterministic rule forced Ineligible status. "
                + recommendation.notes
            ),
        })

    elif override_status == "Unknown":
        missing = RuleEngine.get_missing_fields(rule_results)
        recommendation = recommendation.model_copy(update={
            "eligibility_status": EligibilityStatus.UNKNOWN,
            "confidence": 0.1,
            "missing_information": list(set(
                recommendation.missing_information + missing
            )),
            "notes": (
                "SAFETY OVERRIDE: Required information missing. "
                + recommendation.notes
            ),
        })

    return recommendation

"""Post-generation safety checks.

Ensures LLM output doesn't contradict deterministic rule overrides.
"""
from __future__ import annotations

from typing import List

from pbere.models.recommendation import EligibilityStatus, ProgramRecommendation
from pbere.rules.rule_defs import RuleResult


def check_safety(
    recommendation: ProgramRecommendation,
    rule_results: List[RuleResult],
) -> List[str]:
    """Check for safety violations in the recommendation.

    Returns a list of violation descriptions. Empty list = safe.
    """
    violations = []

    ineligible_rules = [
        r for r in rule_results if r.override_status == "Ineligible"
    ]
    unknown_rules = [
        r for r in rule_results if r.override_status == "Unknown"
    ]

    # Check 1: If rules say Ineligible, LLM must not say Eligible/Possibly Eligible
    if ineligible_rules and recommendation.eligibility_status in (
        EligibilityStatus.ELIGIBLE,
        EligibilityStatus.POSSIBLY_ELIGIBLE,
    ):
        violations.append(
            f"LLM returned '{recommendation.eligibility_status.value}' but deterministic "
            f"rules require 'Ineligible': {ineligible_rules[0].reason}"
        )

    # Check 2: If rules say Unknown (missing data), LLM must not say Eligible
    if unknown_rules and recommendation.eligibility_status == EligibilityStatus.ELIGIBLE:
        violations.append(
            f"LLM returned 'Eligible' but required data is missing: "
            f"{unknown_rules[0].reason}"
        )

    # Check 3: Confidence should not be > 0.9 for Possibly Eligible
    if (
        recommendation.eligibility_status == EligibilityStatus.POSSIBLY_ELIGIBLE
        and recommendation.confidence > 0.9
    ):
        violations.append(
            f"Confidence {recommendation.confidence} is too high for "
            f"'Possibly Eligible' status (max 0.9)"
        )

    # Check 4: Ineligible should have disqualifying factors or reasoning
    if (
        recommendation.eligibility_status == EligibilityStatus.INELIGIBLE
        and not recommendation.disqualifying_factors
        and not recommendation.reasoning
    ):
        violations.append(
            "Ineligible status has no disqualifying factors or reasoning"
        )

    return violations

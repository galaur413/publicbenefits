"""Individual deterministic rule definitions.

Each rule evaluates a single condition and returns a RuleResult.
Rules are evaluated BEFORE the LLM and can override its output.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from pbere.models.applicant import ApplicantProfile
from pbere.rules.thresholds import get_income_threshold


@dataclass
class RuleResult:
    """Result of evaluating a single deterministic rule."""

    program: str
    rule_name: str
    triggered: bool
    override_status: Optional[str] = None  # "Ineligible", "Unknown", or None
    reason: str = ""
    missing_fields: List[str] = field(default_factory=list)


# Supported states in v1
SUPPORTED_STATES = {"CA"}

# Programs that require US citizenship or qualified alien status
CITIZENSHIP_REQUIRED_PROGRAMS = {"SNAP", "LIHEAP"}

# Required fields per program for a meaningful assessment
REQUIRED_FIELDS = {
    "SNAP": ["age", "household_size", "state", "monthly_income", "citizenship_status"],
    "Medicaid": ["age", "household_size", "state", "monthly_income"],
    "WIC": ["age", "household_size", "state", "monthly_income"],
    "LIHEAP": ["household_size", "state", "monthly_income", "citizenship_status"],
}

# Citizenship statuses that satisfy federal benefit requirements
ELIGIBLE_CITIZENSHIP_STATUSES = {
    "us_citizen",
    "permanent_resident",
    "qualified_alien",
}


def check_state_residency(profile: ApplicantProfile, program: str) -> RuleResult:
    """v1 only supports California. Non-CA applicants are disallowed."""
    if profile.state is None:
        # Missing state - handled by required_fields rule
        return RuleResult(
            program=program,
            rule_name="state_residency",
            triggered=False,
        )
    if profile.state not in SUPPORTED_STATES:
        return RuleResult(
            program=program,
            rule_name="state_residency",
            triggered=True,
            override_status="Ineligible",
            reason=f"State '{profile.state}' is not supported in v1. Only California (CA) is covered.",
        )
    return RuleResult(
        program=program,
        rule_name="state_residency",
        triggered=False,
    )


def check_citizenship(profile: ApplicantProfile, program: str) -> RuleResult:
    """Check citizenship requirements per program.

    SNAP: Must be US citizen, US national, or qualified alien (with some exceptions)
    Medicaid: Complex rules, but expanded to all adults in CA (AB 4) - let LLM handle
    WIC: No citizenship requirement
    LIHEAP: Must be US citizen or qualified alien
    """
    # WIC has no citizenship requirement
    if program == "WIC":
        return RuleResult(
            program=program,
            rule_name="citizenship",
            triggered=False,
        )

    # Medicaid/Medi-Cal in CA has expanded coverage - let LLM assess nuances
    if program == "Medicaid":
        return RuleResult(
            program=program,
            rule_name="citizenship",
            triggered=False,
        )

    # SNAP and LIHEAP require citizenship/qualified alien status
    if program in CITIZENSHIP_REQUIRED_PROGRAMS:
        if profile.citizenship_status is None:
            # Missing citizenship - handled by required_fields rule
            return RuleResult(
                program=program,
                rule_name="citizenship",
                triggered=False,
            )
        if profile.citizenship_status == "undocumented":
            return RuleResult(
                program=program,
                rule_name="citizenship",
                triggered=True,
                override_status="Ineligible",
                reason=f"{program} requires US citizenship, permanent residency, or qualified alien status.",
            )

        if profile.citizenship_status not in ELIGIBLE_CITIZENSHIP_STATUSES:
            # "other" status is ambiguous - mark as unknown
            return RuleResult(
                program=program,
                rule_name="citizenship",
                triggered=True,
                override_status="Unknown",
                reason=f"Citizenship status '{profile.citizenship_status}' requires further verification for {program} eligibility.",
                missing_fields=["citizenship_status"],
            )

    return RuleResult(
        program=program,
        rule_name="citizenship",
        triggered=False,
    )


def check_income_ceiling(profile: ApplicantProfile, program: str) -> RuleResult:
    """Check if income clearly exceeds the most generous threshold.

    Uses the highest applicable income limit for the program to avoid
    false disqualifications. If income exceeds even the most generous
    threshold, the applicant is clearly ineligible by income alone.
    """
    if profile.monthly_income is None or profile.state is None or profile.household_size is None:
        # Missing data - handled by required_fields rule
        return RuleResult(
            program=program,
            rule_name="income_ceiling",
            triggered=False,
        )

    threshold = get_income_threshold(program, profile.state, profile.household_size)

    if threshold is None:
        # No threshold defined - let LLM assess
        return RuleResult(
            program=program,
            rule_name="income_ceiling",
            triggered=False,
        )

    if profile.monthly_income > threshold.gross_ceiling:
        return RuleResult(
            program=program,
            rule_name="income_ceiling",
            triggered=True,
            override_status="Ineligible",
            reason=(
                f"Monthly income ${profile.monthly_income:,.0f} exceeds {program} "
                f"maximum of ${threshold.gross_ceiling:,.0f} for household size "
                f"{profile.household_size}."
            ),
        )

    return RuleResult(
        program=program,
        rule_name="income_ceiling",
        triggered=False,
    )


def check_required_fields(profile: ApplicantProfile, program: str) -> RuleResult:
    """Check that all required fields are present for a meaningful assessment."""
    required = REQUIRED_FIELDS.get(program, [])
    missing = []

    for field_name in required:
        value = getattr(profile, field_name, None)
        if value is None:
            missing.append(field_name)
        elif isinstance(value, str) and value.strip() == "":
            missing.append(field_name)

    if missing:
        return RuleResult(
            program=program,
            rule_name="required_fields",
            triggered=True,
            override_status="Unknown",
            reason=f"Cannot determine {program} eligibility: missing {', '.join(missing)}.",
            missing_fields=missing,
        )

    return RuleResult(
        program=program,
        rule_name="required_fields",
        triggered=False,
    )


def check_wic_categorical(profile: ApplicantProfile, program: str) -> RuleResult:
    """Check WIC categorical eligibility.

    WIC is only available to: pregnant women, postpartum women (up to 6 months),
    breastfeeding women (up to 12 months), infants, and children under 5.

    If the applicant doesn't fall into any of these categories, they are ineligible.
    If we can't determine (missing data), we flag as Unknown.
    """
    if program != "WIC":
        return RuleResult(
            program=program,
            rule_name="wic_categorical",
            triggered=False,
        )

    # Check if pregnant or breastfeeding
    is_pregnant = profile.pregnant is True
    is_breastfeeding = profile.breastfeeding is True

    # Check for children under 5 in household
    has_young_children = False
    if profile.children_ages:
        has_young_children = any(age < 5 for age in profile.children_ages)

    # Check if applicant themselves is under 5 (infant/child)
    is_young_child = profile.age is not None and profile.age < 5

    if is_pregnant or is_breastfeeding or has_young_children or is_young_child:
        return RuleResult(
            program=program,
            rule_name="wic_categorical",
            triggered=False,
        )

    # If we have enough info to determine they don't qualify categorically
    # We need to know: not pregnant, not breastfeeding, no young children
    has_pregnancy_info = profile.pregnant is not None
    has_breastfeeding_info = profile.breastfeeding is not None
    has_children_info = profile.children_ages is not None

    if has_pregnancy_info and has_breastfeeding_info and has_children_info:
        # We know all the categorical fields and none qualify
        return RuleResult(
            program=program,
            rule_name="wic_categorical",
            triggered=True,
            override_status="Ineligible",
            reason=(
                "WIC requires pregnant, postpartum, breastfeeding status, "
                "or children under 5 in household. None of these apply."
            ),
        )

    # Missing categorical information - can't determine
    missing = []
    if not has_pregnancy_info:
        missing.append("pregnant")
    if not has_breastfeeding_info:
        missing.append("breastfeeding")
    if not has_children_info:
        missing.append("children_ages")

    return RuleResult(
        program=program,
        rule_name="wic_categorical",
        triggered=True,
        override_status="Unknown",
        reason=(
            f"Cannot determine WIC categorical eligibility: missing {', '.join(missing)}. "
            "WIC requires pregnant, postpartum, breastfeeding status, or children under 5."
        ),
        missing_fields=missing,
    )

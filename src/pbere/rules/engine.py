"""Deterministic rule engine.

Evaluates all safety rules for a given program and applicant profile.
Results are passed to the generation layer and can override LLM output.
"""
from __future__ import annotations

from typing import List, Optional

from pbere.models.applicant import ApplicantProfile
from pbere.rules.rule_defs import (
    RuleResult,
    check_citizenship,
    check_income_ceiling,
    check_required_fields,
    check_state_residency,
    check_wic_categorical,
)

PROGRAMS = ["SNAP", "Medicaid", "WIC", "LIHEAP"]

# Rules are evaluated in order. Earlier rules can short-circuit.
RULE_FUNCTIONS = [
    check_required_fields,
    check_state_residency,
    check_citizenship,
    check_income_ceiling,
    check_wic_categorical,
]


class RuleEngine:
    """Evaluates deterministic safety rules for benefit programs."""

    def evaluate(
        self, profile: ApplicantProfile, program: str
    ) -> List[RuleResult]:
        """Run all deterministic rules for a program against the profile.

        Returns all rule results (both triggered and not triggered)
        so the generation layer has full context.
        """
        results = []
        for rule_fn in RULE_FUNCTIONS:
            result = rule_fn(profile, program)
            results.append(result)
        return results

    def evaluate_all_programs(
        self, profile: ApplicantProfile
    ) -> dict[str, List[RuleResult]]:
        """Run rules for all programs. Returns {program: [RuleResult]}."""
        return {
            program: self.evaluate(profile, program)
            for program in PROGRAMS
        }

    @staticmethod
    def get_override_status(results: List[RuleResult]) -> Optional[str]:
        """Determine the final override status from a list of rule results.

        Priority: "Ineligible" > "Unknown" > None
        If any rule says Ineligible, the final status is Ineligible.
        If no Ineligible but any rule says Unknown, the final status is Unknown.
        Otherwise, no override (None) and the LLM can assess freely.
        """
        has_unknown = False
        for result in results:
            if result.override_status == "Ineligible":
                return "Ineligible"
            if result.override_status == "Unknown":
                has_unknown = True
        return "Unknown" if has_unknown else None

    @staticmethod
    def get_triggered_rules(results: List[RuleResult]) -> List[RuleResult]:
        """Return only the rules that were triggered."""
        return [r for r in results if r.triggered]

    @staticmethod
    def get_missing_fields(results: List[RuleResult]) -> List[str]:
        """Collect all missing fields across rule results."""
        missing = []
        for result in results:
            for f in result.missing_fields:
                if f not in missing:
                    missing.append(f)
        return missing

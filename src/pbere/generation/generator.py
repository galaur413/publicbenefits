"""Generation orchestrator - assembles context and calls Claude."""
from __future__ import annotations

from typing import Dict, List, Tuple

from pbere.generation.client import ClaudeClient
from pbere.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from pbere.models.applicant import ApplicantProfile
from pbere.models.recommendation import EligibilityStatus, ProgramRecommendation
from pbere.retrieval.retriever import RetrievedChunk
from pbere.rules.rule_defs import RuleResult
from pbere.rules.engine import RuleEngine


def generate_recommendation(
    client: ClaudeClient,
    profile: ApplicantProfile,
    program: str,
    chunks: List[RetrievedChunk],
    rule_results: List[RuleResult],
) -> Tuple[ProgramRecommendation, Dict[str, int]]:
    """Generate a recommendation for a single program.

    1. Build the prompt with retrieved chunks and rule results
    2. Call Claude
    3. Enforce deterministic rule overrides on the output

    Returns (recommendation, token_usage).
    """
    user_prompt = build_user_prompt(profile, program, chunks, rule_results)

    recommendation, token_usage = client.generate_assessment(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )

    # Enforce deterministic rule overrides
    recommendation = _enforce_rule_overrides(recommendation, rule_results)

    return recommendation, token_usage


def _enforce_rule_overrides(
    recommendation: ProgramRecommendation,
    rule_results: List[RuleResult],
) -> ProgramRecommendation:
    """Override LLM output with deterministic rule results.

    The rule engine has absolute authority. If it says Ineligible or Unknown,
    the LLM output must be overwritten regardless of what it generated.
    """
    override_status = RuleEngine.get_override_status(rule_results)

    if override_status == "Ineligible":
        if recommendation.eligibility_status != EligibilityStatus.INELIGIBLE:
            # Build list of reasons from triggered rules
            reasons = [
                r.reason for r in rule_results
                if r.triggered and r.override_status == "Ineligible"
            ]
            recommendation = recommendation.model_copy(update={
                "eligibility_status": EligibilityStatus.INELIGIBLE,
                "confidence": max(recommendation.confidence, 0.95),
                "disqualifying_factors": list(set(
                    recommendation.disqualifying_factors + reasons
                )),
                "notes": (
                    "Deterministic rule override applied. "
                    + recommendation.notes
                ),
            })

    elif override_status == "Unknown":
        if recommendation.eligibility_status in (
            EligibilityStatus.ELIGIBLE,
            EligibilityStatus.POSSIBLY_ELIGIBLE,
        ):
            missing = RuleEngine.get_missing_fields(rule_results)
            recommendation = recommendation.model_copy(update={
                "eligibility_status": EligibilityStatus.UNKNOWN,
                "confidence": min(recommendation.confidence, 0.3),
                "missing_information": list(set(
                    recommendation.missing_information + missing
                )),
                "notes": (
                    "Required information missing for assessment. "
                    + recommendation.notes
                ),
            })

    return recommendation

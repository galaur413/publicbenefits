"""Prompt templates for Claude-based eligibility assessment."""
from __future__ import annotations

import json
from typing import List

from pbere.models.applicant import ApplicantProfile
from pbere.models.recommendation import ProgramRecommendation
from pbere.retrieval.retriever import RetrievedChunk
from pbere.rules.rule_defs import RuleResult

_SCHEMA_JSON = json.dumps(ProgramRecommendation.model_json_schema(), indent=2)

SYSTEM_PROMPT = f"""You are a public benefits eligibility analyst. Your role is to assess whether an applicant may be eligible for specific government benefit programs based ONLY on the provided policy documents and applicant information.

CRITICAL RULES:
1. ONLY use information from the provided policy document excerpts. Do not use any outside knowledge about eligibility rules.
2. Every factual claim in your reasoning MUST cite a specific source chunk by its chunk_id.
3. If the provided documents do not contain sufficient information to make a determination, you MUST set eligibility_status to "Unknown" and explain what information is missing.
4. If information is ambiguous or borderline, use "Possibly Eligible" and explain the uncertainty.
5. Never recommend that someone IS definitively eligible unless ALL documented criteria are clearly met based on the provided information. When in doubt, use "Possibly Eligible".
6. Always include the disclaimer that final eligibility is determined by the state agency.
7. If a deterministic rule override has been applied (shown in the rule results), you MUST acknowledge it and align your reasoning with it. You cannot override deterministic rules.
8. Set confidence between 0.0 and 1.0 reflecting how certain the assessment is given available information.
9. List any information that would be needed for a more complete assessment in missing_information.
10. List any clear disqualifying factors in disqualifying_factors.

You MUST respond with ONLY a valid JSON object (no markdown, no explanation) matching this exact schema:

{_SCHEMA_JSON}

IMPORTANT: The "reasoning" field must be a JSON array of objects, each with "claim", "source_chunk_id", and "source_reference" string fields. The "eligibility_status" must be one of: "Eligible", "Possibly Eligible", "Likely Ineligible", "Ineligible", "Unknown"."""


def build_user_prompt(
    profile: ApplicantProfile,
    program: str,
    chunks: List[RetrievedChunk],
    rule_results: List[RuleResult],
) -> str:
    """Build the user prompt for a single program assessment."""
    sections = []

    # Applicant profile
    sections.append("## Applicant Profile")
    sections.append(f"- Age: {profile.age if profile.age is not None else 'not reported'}")
    sections.append(f"- Household size: {profile.household_size if profile.household_size is not None else 'not reported'}")
    sections.append(f"- State: {profile.state or 'not reported'}")
    if profile.monthly_income is not None:
        sections.append(f"- Monthly income: ${profile.monthly_income:,.0f}")
    else:
        sections.append("- Monthly income: not reported")
    sections.append(f"- Employment status: {profile.employment_status or 'not reported'}")
    sections.append(f"- Citizenship status: {profile.citizenship_status or 'not reported'}")

    if profile.disabilities:
        sections.append(f"- Disabilities: {', '.join(profile.disabilities)}")
    else:
        sections.append("- Disabilities: none reported")

    sections.append(f"- Veteran: {'yes' if profile.veteran_status else 'no'}")

    if profile.pregnant is not None:
        sections.append(f"- Pregnant: {'yes' if profile.pregnant else 'no'}")
    if profile.breastfeeding is not None:
        sections.append(f"- Breastfeeding: {'yes' if profile.breastfeeding else 'no'}")
    if profile.children_ages:
        ages = ", ".join(str(a) for a in profile.children_ages)
        sections.append(f"- Children ages: {ages}")

    # Case notes
    if profile.case_notes:
        sections.append(f"\n## Case Notes\n{profile.case_notes}")

    # Deterministic rule results
    sections.append(f"\n## Deterministic Rule Results for {program}")
    triggered_rules = [r for r in rule_results if r.triggered]
    if triggered_rules:
        for rule in triggered_rules:
            status_label = f" -> OVERRIDE: {rule.override_status}" if rule.override_status else ""
            sections.append(f"- [{rule.rule_name}]{status_label}: {rule.reason}")
    else:
        sections.append("- All deterministic rules passed. No overrides applied.")

    # Retrieved policy documents
    sections.append(f"\n## Retrieved Policy Documents for {program}")
    if chunks:
        for chunk in chunks:
            source_name = chunk.metadata.get("source_name", "Unknown source")
            sections.append(f"\n### [{chunk.chunk_id}] (Source: {source_name})")
            sections.append(chunk.text)
    else:
        sections.append("No relevant policy documents were retrieved.")

    # Instructions
    sections.append(f"\n---\n\nAssess this applicant's eligibility for {program} based ONLY on the above policy documents. Set the program field to \"{program}\".")

    if any(r.override_status == "Ineligible" for r in triggered_rules):
        sections.append(
            "\nIMPORTANT: A deterministic rule has marked this applicant as Ineligible. "
            "You MUST set eligibility_status to 'Ineligible' and explain the reason in your reasoning."
        )
    elif any(r.override_status == "Unknown" for r in triggered_rules):
        sections.append(
            "\nIMPORTANT: A deterministic rule has flagged missing required information. "
            "You MUST set eligibility_status to 'Unknown' and list the missing information."
        )

    return "\n".join(sections)

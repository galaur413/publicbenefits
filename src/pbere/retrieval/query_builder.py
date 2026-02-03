"""Build retrieval queries from applicant profiles."""
from __future__ import annotations

from typing import Dict

from pbere.models.applicant import ApplicantProfile

PROGRAMS = ["SNAP", "Medicaid", "WIC", "LIHEAP"]


def build_queries(profile: ApplicantProfile) -> Dict[str, str]:
    """Generate one retrieval query per program from an applicant profile.

    Returns {program_name: query_string}.
    """
    base_context = _build_base_context(profile)

    queries = {}
    for program in PROGRAMS:
        query = f"{program} eligibility rules for: {base_context}"

        # Add program-specific context
        if program == "WIC":
            wic_context = _build_wic_context(profile)
            if wic_context:
                query += f". {wic_context}"

        if program == "LIHEAP":
            query += ". Energy assistance, utility bills, heating cooling."

        # Append case notes (truncated)
        if profile.case_notes:
            query += f". Case notes: {profile.case_notes[:200]}"

        queries[program] = query

    return queries


def build_single_query(profile: ApplicantProfile, program: str) -> str:
    """Build a retrieval query for a single program."""
    queries = build_queries(profile)
    return queries.get(program, f"{program} eligibility rules")


def _build_base_context(profile: ApplicantProfile) -> str:
    """Build the common applicant context string."""
    parts = [
        f"{profile.state} resident" if profile.state else "state unknown",
        f"age {profile.age}" if profile.age is not None else "age unknown",
        f"household size {profile.household_size}" if profile.household_size is not None else "household size unknown",
        f"monthly income ${profile.monthly_income:,.0f}" if profile.monthly_income is not None else "income not reported",
        profile.employment_status or "employment unknown",
        f"citizenship: {profile.citizenship_status}" if profile.citizenship_status else "citizenship unknown",
    ]

    if profile.disabilities:
        parts.append(f"disabilities: {', '.join(profile.disabilities)}")

    if profile.veteran_status:
        parts.append("veteran")

    return ", ".join(parts)


def _build_wic_context(profile: ApplicantProfile) -> str:
    """Build WIC-specific context."""
    parts = []
    if profile.pregnant:
        parts.append("pregnant")
    if profile.breastfeeding:
        parts.append("breastfeeding")
    if profile.children_ages:
        ages = ", ".join(str(a) for a in profile.children_ages)
        parts.append(f"children ages: {ages}")
    return "; ".join(parts)

"""Hard-coded income thresholds for deterministic eligibility checks.

These thresholds use the MOST GENEROUS applicable limit per program to avoid
false disqualifications. The LLM can apply more nuanced analysis (deductions,
categorical exceptions) but these ceilings are absolute.

Sources:
- SNAP: 200% FPL (CA BBCE), FY2025 (Oct 2024 - Sep 2025)
  https://www.fns.usda.gov/snap/recipient/eligibility
- Medi-Cal: 138% FPL for adults, 266% FPL for children, 213% FPL for pregnant
  https://www.dhcs.ca.gov/services/medi-cal/eligibility
- WIC: 185% FPL, effective July 2024
  https://www.fns.usda.gov/wic/fr-021324
- LIHEAP: 60% State Median Income (SMI), FY2025
  https://www.csd.ca.gov/Pages/LIHEAP-Income-Eligibility.aspx
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class IncomeThreshold:
    """Monthly income ceiling for a given household size."""

    gross_ceiling: float  # Maximum gross monthly income
    net_ceiling: Optional[float] = None  # Maximum net monthly income (SNAP only)


# Federal Poverty Level (FPL) 2024 annual figures for 48 contiguous states
# Source: https://aspe.hhs.gov/topics/poverty-economic-mobility/poverty-guidelines
_FPL_2024_ANNUAL = {
    1: 15060,
    2: 20440,
    3: 25820,
    4: 31200,
    5: 36580,
    6: 41960,
    7: 47340,
    8: 52720,
}
_FPL_PER_ADDITIONAL = 5380


def _fpl_monthly(household_size: int, percentage: float) -> float:
    """Calculate monthly income at a given FPL percentage."""
    if household_size <= 8:
        annual = _FPL_2024_ANNUAL[household_size]
    else:
        annual = _FPL_2024_ANNUAL[8] + _FPL_PER_ADDITIONAL * (household_size - 8)
    return round(annual * percentage / 100 / 12)


# SNAP/CalFresh - California uses BBCE: 200% FPL gross, 100% FPL net
# These are the most generous thresholds; the rule engine uses gross_ceiling
def _snap_ca_thresholds() -> Dict[int, IncomeThreshold]:
    thresholds = {}
    for hs in range(1, 11):
        thresholds[hs] = IncomeThreshold(
            gross_ceiling=_fpl_monthly(hs, 200),
            net_ceiling=_fpl_monthly(hs, 100),
        )
    return thresholds


# Medi-Cal - Use the HIGHEST applicable limit (266% FPL for children)
# The rule engine uses this as a ceiling; if income exceeds even the most
# generous category, the applicant is clearly ineligible
def _medicaid_ca_thresholds() -> Dict[int, IncomeThreshold]:
    thresholds = {}
    for hs in range(1, 11):
        # Use 266% FPL (children's threshold) as the ceiling since any
        # household with children could qualify at this level
        thresholds[hs] = IncomeThreshold(
            gross_ceiling=_fpl_monthly(hs, 266),
        )
    return thresholds


# WIC - 185% FPL
def _wic_ca_thresholds() -> Dict[int, IncomeThreshold]:
    thresholds = {}
    for hs in range(1, 11):
        thresholds[hs] = IncomeThreshold(
            gross_ceiling=_fpl_monthly(hs, 185),
        )
    return thresholds


# LIHEAP - 60% State Median Income (SMI)
# CA SMI values for FY2025 (approximate, from HHS guidelines)
_LIHEAP_CA_SMI_60_MONTHLY = {
    1: 3112,
    2: 4069,
    3: 5026,
    4: 5983,
    5: 6940,
    6: 7897,
    7: 8081,
    8: 8265,
}


def _liheap_ca_thresholds() -> Dict[int, IncomeThreshold]:
    thresholds = {}
    for hs in range(1, 9):
        thresholds[hs] = IncomeThreshold(
            gross_ceiling=_LIHEAP_CA_SMI_60_MONTHLY[hs],
        )
    # Extrapolate for larger households
    per_additional = 184  # approximate
    for hs in range(9, 11):
        thresholds[hs] = IncomeThreshold(
            gross_ceiling=_LIHEAP_CA_SMI_60_MONTHLY[8] + per_additional * (hs - 8),
        )
    return thresholds


# Master threshold lookup: {program: {state: {household_size: IncomeThreshold}}}
INCOME_THRESHOLDS: Dict[str, Dict[str, Dict[int, IncomeThreshold]]] = {
    "SNAP": {"CA": _snap_ca_thresholds()},
    "Medicaid": {"CA": _medicaid_ca_thresholds()},
    "WIC": {"CA": _wic_ca_thresholds()},
    "LIHEAP": {"CA": _liheap_ca_thresholds()},
}


def get_income_threshold(
    program: str, state: str, household_size: int
) -> Optional[IncomeThreshold]:
    """Look up the income threshold for a program/state/household size.

    Returns None if no threshold is defined (allows LLM to assess).
    For household sizes larger than defined, uses the largest defined size
    plus per-person extrapolation.
    """
    program_thresholds = INCOME_THRESHOLDS.get(program, {}).get(state, {})
    if not program_thresholds:
        return None

    if household_size in program_thresholds:
        return program_thresholds[household_size]

    # Extrapolate for larger households using the two largest defined sizes
    max_defined = max(program_thresholds.keys())
    if household_size > max_defined and max_defined >= 2:
        prev = program_thresholds[max_defined - 1]
        last = program_thresholds[max_defined]
        per_person_gross = last.gross_ceiling - prev.gross_ceiling
        extra = household_size - max_defined
        gross = last.gross_ceiling + per_person_gross * extra

        net = None
        if last.net_ceiling is not None and prev.net_ceiling is not None:
            per_person_net = last.net_ceiling - prev.net_ceiling
            net = last.net_ceiling + per_person_net * extra

        return IncomeThreshold(gross_ceiling=gross, net_ceiling=net)

    return None

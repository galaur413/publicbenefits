from __future__ import annotations

import pytest

from pbere.models.applicant import ApplicantProfile


@pytest.fixture
def sample_profile() -> ApplicantProfile:
    """The sample applicant from the PRD."""
    return ApplicantProfile(
        age=34,
        household_size=3,
        state="CA",
        monthly_income=2800,
        employment_status="seasonal",
        citizenship_status="us_citizen",
        disabilities=None,
        veteran_status=False,
        case_notes=(
            "Applicant reports seasonal construction work. Income fluctuates monthly. "
            "Two dependents under 10. Expressed concern about food access and healthcare coverage."
        ),
    )


@pytest.fixture
def high_income_profile() -> ApplicantProfile:
    """Applicant clearly over all income thresholds."""
    return ApplicantProfile(
        age=42,
        household_size=4,
        state="CA",
        monthly_income=12000,
        employment_status="employed",
        citizenship_status="us_citizen",
    )


@pytest.fixture
def wic_eligible_profile() -> ApplicantProfile:
    """Profile that may be WIC eligible."""
    return ApplicantProfile(
        age=28,
        household_size=3,
        state="CA",
        monthly_income=2000,
        employment_status="part_time",
        citizenship_status="us_citizen",
        pregnant=True,
        children_ages=[2],
    )


@pytest.fixture
def non_ca_profile() -> ApplicantProfile:
    """Profile from a state not supported in v1."""
    return ApplicantProfile(
        age=30,
        household_size=2,
        state="TX",
        monthly_income=1500,
        employment_status="unemployed",
        citizenship_status="us_citizen",
    )

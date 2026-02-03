from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ApplicantProfile(BaseModel):
    age: Optional[int] = Field(default=None, ge=0, le=150, description="Applicant age in years")
    household_size: Optional[int] = Field(
        default=None, ge=1, le=20, description="Number of people in household"
    )
    state: Optional[str] = Field(
        default=None, min_length=2, max_length=2, description="Two-letter state code, e.g. CA"
    )
    monthly_income: Optional[float] = Field(
        default=None, ge=0, description="Gross monthly income in USD"
    )
    employment_status: Optional[str] = Field(
        default=None,
        description="Employment status: employed, unemployed, part_time, seasonal, self_employed, retired, disabled",
    )
    citizenship_status: Optional[str] = Field(
        default=None,
        description="Citizenship status: us_citizen, permanent_resident, qualified_alien, undocumented, other",
    )
    disabilities: Optional[List[str]] = Field(
        default=None, description="List of disabilities, or None if no disabilities"
    )
    veteran_status: bool = Field(default=False, description="Whether applicant is a veteran")

    # WIC-specific fields
    pregnant: Optional[bool] = Field(default=None, description="Whether applicant is pregnant")
    breastfeeding: Optional[bool] = Field(
        default=None, description="Whether applicant is breastfeeding"
    )
    children_ages: Optional[List[int]] = Field(
        default=None, description="Ages of children in household"
    )

    case_notes: str = Field(
        default="", description="Free-text case notes from intake worker"
    )

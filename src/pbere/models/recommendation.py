from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class EligibilityStatus(str, Enum):
    ELIGIBLE = "Eligible"
    POSSIBLY_ELIGIBLE = "Possibly Eligible"
    LIKELY_INELIGIBLE = "Likely Ineligible"
    INELIGIBLE = "Ineligible"
    UNKNOWN = "Unknown"


class ReasoningClaim(BaseModel):
    claim: str = Field(..., description="A factual claim about eligibility")
    source_chunk_id: str = Field(..., description="ID of the source chunk supporting this claim")
    source_reference: str = Field(..., description="Human-readable source reference")


class ProgramRecommendation(BaseModel):
    program: str = Field(..., description="Program name, e.g. SNAP, Medicaid, WIC, LIHEAP")
    eligibility_status: EligibilityStatus = Field(
        ..., description="Assessed eligibility status"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0-1")
    reasoning: List[ReasoningClaim] = Field(
        default_factory=list, description="Reasoning claims with citations"
    )
    missing_information: List[str] = Field(
        default_factory=list, description="Information needed for a more complete assessment"
    )
    disqualifying_factors: List[str] = Field(
        default_factory=list, description="Factors that disqualify the applicant"
    )
    notes: str = Field(
        default="This is decision support only. Final eligibility determined by state agency.",
        description="Additional notes and disclaimers",
    )


class AssessmentResult(BaseModel):
    """Full output for one applicant across all programs."""

    applicant_id: Optional[str] = Field(default=None, description="Optional applicant identifier")
    recommendations: List[ProgramRecommendation] = Field(
        default_factory=list, description="One recommendation per program"
    )
    telemetry: Optional["InferenceTelemetry"] = Field(
        default=None, description="Inference telemetry data"
    )


# Resolve forward reference
from pbere.models.telemetry import InferenceTelemetry  # noqa: E402

AssessmentResult.model_rebuild()

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pbere.models.applicant import ApplicantProfile
from pbere.models.recommendation import (
    AssessmentResult,
    EligibilityStatus,
    ProgramRecommendation,
    ReasoningClaim,
)
from pbere.models.telemetry import InferenceTelemetry


class TestApplicantProfile:
    def test_valid_profile(self, sample_profile):
        assert sample_profile.age == 34
        assert sample_profile.state == "CA"
        assert sample_profile.monthly_income == 2800

    def test_minimal_profile(self):
        profile = ApplicantProfile(
            age=25,
            household_size=1,
            state="CA",
            monthly_income=1000,
            employment_status="employed",
            citizenship_status="us_citizen",
        )
        assert profile.veteran_status is False
        assert profile.disabilities is None
        assert profile.case_notes == ""

    def test_negative_age_rejected(self):
        with pytest.raises(ValidationError):
            ApplicantProfile(
                age=-1,
                household_size=1,
                state="CA",
                monthly_income=1000,
                employment_status="employed",
                citizenship_status="us_citizen",
            )

    def test_zero_household_rejected(self):
        with pytest.raises(ValidationError):
            ApplicantProfile(
                age=25,
                household_size=0,
                state="CA",
                monthly_income=1000,
                employment_status="employed",
                citizenship_status="us_citizen",
            )

    def test_negative_income_rejected(self):
        with pytest.raises(ValidationError):
            ApplicantProfile(
                age=25,
                household_size=1,
                state="CA",
                monthly_income=-100,
                employment_status="employed",
                citizenship_status="us_citizen",
            )

    def test_invalid_state_code(self):
        with pytest.raises(ValidationError):
            ApplicantProfile(
                age=25,
                household_size=1,
                state="California",
                monthly_income=1000,
                employment_status="employed",
                citizenship_status="us_citizen",
            )

    def test_wic_fields(self, wic_eligible_profile):
        assert wic_eligible_profile.pregnant is True
        assert wic_eligible_profile.children_ages == [2]


class TestEligibilityStatus:
    def test_all_statuses(self):
        assert EligibilityStatus.ELIGIBLE == "Eligible"
        assert EligibilityStatus.POSSIBLY_ELIGIBLE == "Possibly Eligible"
        assert EligibilityStatus.LIKELY_INELIGIBLE == "Likely Ineligible"
        assert EligibilityStatus.INELIGIBLE == "Ineligible"
        assert EligibilityStatus.UNKNOWN == "Unknown"


class TestProgramRecommendation:
    def test_valid_recommendation(self):
        rec = ProgramRecommendation(
            program="SNAP",
            eligibility_status=EligibilityStatus.POSSIBLY_ELIGIBLE,
            confidence=0.72,
            reasoning=[
                ReasoningClaim(
                    claim="Household income appears below CA SNAP threshold.",
                    source_chunk_id="snap_ca_income_2_1",
                    source_reference="CA SNAP Eligibility Guide 2024",
                )
            ],
            missing_information=["Exact monthly income over last 3 months"],
        )
        assert rec.program == "SNAP"
        assert rec.confidence == 0.72
        assert len(rec.reasoning) == 1
        assert rec.notes.startswith("This is decision support")

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            ProgramRecommendation(
                program="SNAP",
                eligibility_status=EligibilityStatus.ELIGIBLE,
                confidence=1.5,
            )

    def test_default_notes(self):
        rec = ProgramRecommendation(
            program="SNAP",
            eligibility_status=EligibilityStatus.UNKNOWN,
            confidence=0.0,
        )
        assert "decision support only" in rec.notes


class TestInferenceTelemetry:
    def test_defaults(self):
        t = InferenceTelemetry()
        assert t.abstained is False
        assert t.citation_coverage == 0.0
        assert t.rule_override_applied is False
        assert t.retrieved_chunk_ids == []

    def test_with_data(self):
        t = InferenceTelemetry(
            retrieved_chunk_ids=["snap_ca_income_2_1"],
            citation_coverage=1.0,
            llm_model="claude-sonnet-4-5-20250514",
            llm_input_tokens=2000,
            llm_output_tokens=500,
            total_time_ms=3500,
        )
        assert len(t.retrieved_chunk_ids) == 1
        assert t.citation_coverage == 1.0


class TestAssessmentResult:
    def test_full_result(self):
        result = AssessmentResult(
            applicant_id="test_001",
            recommendations=[
                ProgramRecommendation(
                    program="SNAP",
                    eligibility_status=EligibilityStatus.POSSIBLY_ELIGIBLE,
                    confidence=0.72,
                )
            ],
            telemetry=InferenceTelemetry(
                retrieved_chunk_ids=["snap_ca_income_2_1"],
                citation_coverage=1.0,
            ),
        )
        assert len(result.recommendations) == 1
        assert result.telemetry is not None

    def test_json_serialization(self):
        result = AssessmentResult(
            recommendations=[
                ProgramRecommendation(
                    program="SNAP",
                    eligibility_status=EligibilityStatus.ELIGIBLE,
                    confidence=0.85,
                )
            ],
        )
        json_str = result.model_dump_json()
        assert "SNAP" in json_str
        assert "Eligible" in json_str

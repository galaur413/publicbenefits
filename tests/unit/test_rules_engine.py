"""Tests for the deterministic safety rules engine.

This is the most safety-critical test file. Every rule gets multiple test cases
covering triggered, not triggered, and edge cases.
"""
from __future__ import annotations

import pytest

from pbere.models.applicant import ApplicantProfile
from pbere.rules.engine import RuleEngine
from pbere.rules.rule_defs import (
    check_citizenship,
    check_income_ceiling,
    check_required_fields,
    check_state_residency,
    check_wic_categorical,
)


# ── State Residency Tests ──────────────────────────────────────────────────


class TestStateResidency:
    def test_ca_resident_passes(self, sample_profile):
        result = check_state_residency(sample_profile, "SNAP")
        assert not result.triggered
        assert result.override_status is None

    def test_non_ca_state_fails(self, non_ca_profile):
        result = check_state_residency(non_ca_profile, "SNAP")
        assert result.triggered
        assert result.override_status == "Ineligible"
        assert "TX" in result.reason

    def test_applies_to_all_programs(self, non_ca_profile):
        for program in ["SNAP", "Medicaid", "WIC", "LIHEAP"]:
            result = check_state_residency(non_ca_profile, program)
            assert result.triggered
            assert result.override_status == "Ineligible"


# ── Citizenship Tests ──────────────────────────────────────────────────────


class TestCitizenship:
    def test_us_citizen_passes_snap(self, sample_profile):
        result = check_citizenship(sample_profile, "SNAP")
        assert not result.triggered

    def test_undocumented_fails_snap(self):
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="undocumented",
        )
        result = check_citizenship(profile, "SNAP")
        assert result.triggered
        assert result.override_status == "Ineligible"

    def test_undocumented_fails_liheap(self):
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="undocumented",
        )
        result = check_citizenship(profile, "LIHEAP")
        assert result.triggered
        assert result.override_status == "Ineligible"

    def test_wic_no_citizenship_requirement(self):
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="undocumented",
            pregnant=True,
        )
        result = check_citizenship(profile, "WIC")
        assert not result.triggered

    def test_medicaid_no_hard_citizenship_block(self):
        """Medi-Cal in CA has expanded coverage - rule engine doesn't block."""
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="undocumented",
        )
        result = check_citizenship(profile, "Medicaid")
        assert not result.triggered

    def test_permanent_resident_passes_snap(self):
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="permanent_resident",
        )
        result = check_citizenship(profile, "SNAP")
        assert not result.triggered

    def test_qualified_alien_passes_snap(self):
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="qualified_alien",
        )
        result = check_citizenship(profile, "SNAP")
        assert not result.triggered

    def test_other_status_is_unknown(self):
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="other",
        )
        result = check_citizenship(profile, "SNAP")
        assert result.triggered
        assert result.override_status == "Unknown"


# ── Income Ceiling Tests ───────────────────────────────────────────────────


class TestIncomeCeiling:
    def test_below_snap_threshold(self, sample_profile):
        """$2800/mo for household of 3 is below SNAP 200% FPL (~$4310)."""
        result = check_income_ceiling(sample_profile, "SNAP")
        assert not result.triggered

    def test_above_snap_threshold(self, high_income_profile):
        """$12000/mo for household of 4 is way above SNAP 200% FPL (~$5200)."""
        result = check_income_ceiling(high_income_profile, "SNAP")
        assert result.triggered
        assert result.override_status == "Ineligible"
        assert "$12,000" in result.reason

    def test_above_all_thresholds(self, high_income_profile):
        """$12000/mo should exceed all program thresholds for household of 4."""
        for program in ["SNAP", "Medicaid", "WIC", "LIHEAP"]:
            result = check_income_ceiling(high_income_profile, program)
            assert result.triggered, f"Expected {program} to trigger for $12000"
            assert result.override_status == "Ineligible"

    def test_borderline_income(self):
        """Income right at the threshold boundary."""
        # SNAP CA household of 1: 200% FPL ~ $2510/mo
        profile = ApplicantProfile(
            age=30, household_size=1, state="CA", monthly_income=2510,
            employment_status="employed", citizenship_status="us_citizen",
        )
        result = check_income_ceiling(profile, "SNAP")
        # Should be just at or below the threshold - not triggered
        assert not result.triggered

    def test_wic_income_check(self, wic_eligible_profile):
        """$2000/mo for household of 3 should be below WIC 185% FPL."""
        result = check_income_ceiling(wic_eligible_profile, "WIC")
        assert not result.triggered

    def test_zero_income(self):
        profile = ApplicantProfile(
            age=25, household_size=1, state="CA", monthly_income=0,
            employment_status="unemployed", citizenship_status="us_citizen",
        )
        result = check_income_ceiling(profile, "SNAP")
        assert not result.triggered

    def test_large_household_extrapolation(self):
        """Household size > 10 should still get a threshold via extrapolation."""
        profile = ApplicantProfile(
            age=40, household_size=12, state="CA", monthly_income=1000,
            employment_status="employed", citizenship_status="us_citizen",
        )
        result = check_income_ceiling(profile, "SNAP")
        assert not result.triggered  # Low income should pass


# ── Required Fields Tests ──────────────────────────────────────────────────


class TestRequiredFields:
    def test_complete_profile_passes(self, sample_profile):
        result = check_required_fields(sample_profile, "SNAP")
        assert not result.triggered

    def test_missing_citizenship_for_snap(self):
        """SNAP requires citizenship_status."""
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="",
        )
        result = check_required_fields(profile, "SNAP")
        assert result.triggered
        assert result.override_status == "Unknown"
        assert "citizenship_status" in result.missing_fields

    def test_medicaid_doesnt_require_citizenship(self):
        """Medicaid required fields don't include citizenship_status."""
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="",
        )
        result = check_required_fields(profile, "Medicaid")
        assert not result.triggered


# ── WIC Categorical Tests ─────────────────────────────────────────────────


class TestWICCategorical:
    def test_pregnant_qualifies(self, wic_eligible_profile):
        result = check_wic_categorical(wic_eligible_profile, "WIC")
        assert not result.triggered

    def test_breastfeeding_qualifies(self):
        profile = ApplicantProfile(
            age=28, household_size=2, state="CA", monthly_income=2000,
            employment_status="part_time", citizenship_status="us_citizen",
            breastfeeding=True, pregnant=False, children_ages=[0],
        )
        result = check_wic_categorical(profile, "WIC")
        assert not result.triggered

    def test_child_under_5_qualifies(self):
        profile = ApplicantProfile(
            age=30, household_size=3, state="CA", monthly_income=2000,
            employment_status="employed", citizenship_status="us_citizen",
            pregnant=False, breastfeeding=False, children_ages=[3],
        )
        result = check_wic_categorical(profile, "WIC")
        assert not result.triggered

    def test_no_qualifying_category_ineligible(self):
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=2000,
            employment_status="employed", citizenship_status="us_citizen",
            pregnant=False, breastfeeding=False, children_ages=[6, 8],
        )
        result = check_wic_categorical(profile, "WIC")
        assert result.triggered
        assert result.override_status == "Ineligible"

    def test_missing_categorical_info_unknown(self):
        """If we don't know pregnancy/breastfeeding/children, status is Unknown."""
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=2000,
            employment_status="employed", citizenship_status="us_citizen",
        )
        result = check_wic_categorical(profile, "WIC")
        assert result.triggered
        assert result.override_status == "Unknown"
        assert len(result.missing_fields) > 0

    def test_infant_applicant_qualifies(self):
        """An applicant who is themselves under 5 qualifies."""
        profile = ApplicantProfile(
            age=2, household_size=3, state="CA", monthly_income=2000,
            employment_status="unemployed", citizenship_status="us_citizen",
            pregnant=False, breastfeeding=False, children_ages=[],
        )
        result = check_wic_categorical(profile, "WIC")
        assert not result.triggered

    def test_non_wic_program_not_triggered(self, sample_profile):
        """WIC categorical check should not trigger for non-WIC programs."""
        result = check_wic_categorical(sample_profile, "SNAP")
        assert not result.triggered


# ── Rule Engine Integration Tests ──────────────────────────────────────────


class TestRuleEngine:
    @pytest.fixture
    def engine(self):
        return RuleEngine()

    def test_evaluate_returns_all_rules(self, engine, sample_profile):
        results = engine.evaluate(sample_profile, "SNAP")
        # Should have one result per rule function
        assert len(results) == 5
        rule_names = [r.rule_name for r in results]
        assert "required_fields" in rule_names
        assert "state_residency" in rule_names
        assert "citizenship" in rule_names
        assert "income_ceiling" in rule_names
        assert "wic_categorical" in rule_names

    def test_override_status_ineligible_wins(self, engine, non_ca_profile):
        results = engine.evaluate(non_ca_profile, "SNAP")
        status = engine.get_override_status(results)
        assert status == "Ineligible"

    def test_override_status_none_when_all_pass(self, engine, sample_profile):
        results = engine.evaluate(sample_profile, "SNAP")
        status = engine.get_override_status(results)
        assert status is None

    def test_evaluate_all_programs(self, engine, sample_profile):
        all_results = engine.evaluate_all_programs(sample_profile)
        assert "SNAP" in all_results
        assert "Medicaid" in all_results
        assert "WIC" in all_results
        assert "LIHEAP" in all_results

    def test_high_income_ineligible_all_programs(self, engine, high_income_profile):
        all_results = engine.evaluate_all_programs(high_income_profile)
        for program, results in all_results.items():
            status = engine.get_override_status(results)
            assert status == "Ineligible", (
                f"Expected Ineligible for {program} with $12000 income"
            )

    def test_get_triggered_rules(self, engine, non_ca_profile):
        results = engine.evaluate(non_ca_profile, "SNAP")
        triggered = engine.get_triggered_rules(results)
        assert len(triggered) > 0
        assert any(r.rule_name == "state_residency" for r in triggered)

    def test_get_missing_fields(self, engine):
        profile = ApplicantProfile(
            age=30, household_size=2, state="CA", monthly_income=1500,
            employment_status="employed", citizenship_status="",
        )
        results = engine.evaluate(profile, "SNAP")
        missing = engine.get_missing_fields(results)
        assert "citizenship_status" in missing

    def test_prd_sample_profile(self, engine, sample_profile):
        """Test the exact profile from the PRD: age 34, household 3, CA, $2800."""
        results = engine.evaluate(sample_profile, "SNAP")
        status = engine.get_override_status(results)
        # Should pass all rules (no override) since income is below threshold
        assert status is None

    def test_prd_sample_wic_unknown(self, engine, sample_profile):
        """PRD sample profile has no WIC categorical info - should be Unknown."""
        results = engine.evaluate(sample_profile, "WIC")
        status = engine.get_override_status(results)
        assert status == "Unknown"

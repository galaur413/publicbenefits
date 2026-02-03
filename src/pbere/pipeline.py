"""End-to-end eligibility assessment pipeline.

Orchestrates: profile -> rules -> retrieve -> generate -> validate -> result
"""
from __future__ import annotations

import time
from typing import Optional

import structlog

from config.settings import Settings
from pbere.generation.client import ClaudeClient
from pbere.generation.generator import generate_recommendation
from pbere.models.applicant import ApplicantProfile
from pbere.models.recommendation import (
    AssessmentResult,
    EligibilityStatus,
    ProgramRecommendation,
)
from pbere.models.telemetry import InferenceTelemetry
from pbere.retrieval.retriever import retrieve_for_program
from pbere.retrieval.store import get_collection
from pbere.rules.engine import RuleEngine
from pbere.telemetry.logger import log_inference
from pbere.validation.validator import validate_recommendation

logger = structlog.get_logger()

PROGRAMS = ["SNAP", "Medicaid", "WIC", "LIHEAP"]


class EligibilityPipeline:
    """End-to-end eligibility assessment pipeline."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.collection = get_collection(
            settings.chromadb_path,
            settings.embedding_model,
        )
        self.claude = ClaudeClient(
            api_key=settings.anthropic_api_key,
            model=settings.claude_model,
        )
        self.rule_engine = RuleEngine()

    def assess(
        self,
        profile: ApplicantProfile,
        applicant_id: Optional[str] = None,
    ) -> AssessmentResult:
        """Run the full assessment pipeline for all programs.

        Returns an AssessmentResult with recommendations for each program
        and telemetry data.
        """
        total_start = time.time()
        recommendations = []
        all_chunk_ids = []
        total_input_tokens = 0
        total_output_tokens = 0
        retrieval_time_ms = 0.0
        generation_time_ms = 0.0
        any_override = False
        any_abstention = False
        abstention_reasons = []
        min_citation_coverage = 1.0

        for program in PROGRAMS:
            logger.info("assessing_program", program=program)

            # Step 1: Deterministic rules
            rule_results = self.rule_engine.evaluate(profile, program)
            override_status = self.rule_engine.get_override_status(rule_results)

            # Step 2: Retrieve relevant chunks
            ret_start = time.time()
            chunks = retrieve_for_program(
                self.collection,
                profile,
                program,
                top_k=self.settings.top_k,
                distance_threshold=self.settings.distance_threshold,
            )
            retrieval_time_ms += (time.time() - ret_start) * 1000

            chunk_ids = [c.chunk_id for c in chunks]
            all_chunk_ids.extend(chunk_ids)

            # Step 3: Generate with Claude (or skip if no API key)
            gen_start = time.time()
            if self.settings.anthropic_api_key and chunks:
                try:
                    recommendation, token_usage = generate_recommendation(
                        self.claude, profile, program, chunks, rule_results
                    )
                    total_input_tokens += token_usage["input_tokens"]
                    total_output_tokens += token_usage["output_tokens"]
                except Exception as e:
                    logger.error("generation_failed", program=program, error=str(e))
                    recommendation = _fallback_recommendation(
                        program, rule_results, override_status
                    )
            else:
                # No API key or no chunks - use deterministic-only assessment
                recommendation = _fallback_recommendation(
                    program, rule_results, override_status
                )
            generation_time_ms += (time.time() - gen_start) * 1000

            # Step 4: Validate
            validation = validate_recommendation(
                recommendation,
                rule_results,
                set(chunk_ids),
                self.settings.min_citation_coverage,
            )

            recommendation = validation.recommendation
            if validation.rule_override_applied:
                any_override = True
            if validation.citation_coverage < min_citation_coverage:
                min_citation_coverage = validation.citation_coverage

            # Track abstentions
            if recommendation.eligibility_status == EligibilityStatus.UNKNOWN:
                any_abstention = True
                if recommendation.missing_information:
                    abstention_reasons.extend(recommendation.missing_information)

            recommendations.append(recommendation)

        # Build telemetry
        total_time_ms = (time.time() - total_start) * 1000
        telemetry = InferenceTelemetry(
            retrieved_chunk_ids=all_chunk_ids,
            abstained=any_abstention,
            abstention_reason="; ".join(abstention_reasons) if abstention_reasons else None,
            citation_coverage=min_citation_coverage,
            rule_override_applied=any_override,
            llm_model=self.settings.claude_model,
            llm_input_tokens=total_input_tokens,
            llm_output_tokens=total_output_tokens,
            retrieval_time_ms=round(retrieval_time_ms, 1),
            generation_time_ms=round(generation_time_ms, 1),
            total_time_ms=round(total_time_ms, 1),
        )

        result = AssessmentResult(
            applicant_id=applicant_id,
            recommendations=recommendations,
            telemetry=telemetry,
        )

        log_inference(profile, result)
        return result


def _fallback_recommendation(
    program: str,
    rule_results: list,
    override_status: Optional[str],
) -> ProgramRecommendation:
    """Create a recommendation without LLM when generation is unavailable."""
    if override_status == "Ineligible":
        reasons = [
            r.reason for r in rule_results
            if r.triggered and r.override_status == "Ineligible"
        ]
        return ProgramRecommendation(
            program=program,
            eligibility_status=EligibilityStatus.INELIGIBLE,
            confidence=0.95,
            disqualifying_factors=reasons,
            notes="Assessment based on deterministic rules only (LLM unavailable).",
        )
    elif override_status == "Unknown":
        missing = RuleEngine.get_missing_fields(rule_results)
        return ProgramRecommendation(
            program=program,
            eligibility_status=EligibilityStatus.UNKNOWN,
            confidence=0.0,
            missing_information=missing,
            notes="Cannot assess - required information missing.",
        )
    else:
        return ProgramRecommendation(
            program=program,
            eligibility_status=EligibilityStatus.UNKNOWN,
            confidence=0.0,
            notes="Assessment unavailable (LLM not configured or no relevant documents found).",
        )

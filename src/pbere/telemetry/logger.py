"""Structured JSON logging for inference telemetry."""
from __future__ import annotations

import logging

import structlog

from pbere.models.applicant import ApplicantProfile
from pbere.models.recommendation import AssessmentResult
from pbere.models.telemetry import InferenceTelemetry

logger = structlog.get_logger()


def log_inference(
    profile: ApplicantProfile,
    result: AssessmentResult,
) -> None:
    """Log a complete inference event with structured data.

    No PII is logged - only demographic categories and system metrics.
    """
    telemetry = result.telemetry

    log_data = {
        "applicant_state": profile.state,
        "applicant_household_size": profile.household_size,
        "programs_assessed": len(result.recommendations),
    }

    if telemetry:
        log_data.update({
            "total_time_ms": telemetry.total_time_ms,
            "retrieval_time_ms": telemetry.retrieval_time_ms,
            "generation_time_ms": telemetry.generation_time_ms,
            "llm_input_tokens": telemetry.llm_input_tokens,
            "llm_output_tokens": telemetry.llm_output_tokens,
            "citation_coverage": telemetry.citation_coverage,
            "rule_override_applied": telemetry.rule_override_applied,
            "abstained": telemetry.abstained,
        })

    # Log per-program results
    for rec in result.recommendations:
        logger.info(
            "program_result",
            program=rec.program,
            status=rec.eligibility_status.value,
            confidence=rec.confidence,
            reasoning_count=len(rec.reasoning),
            missing_info_count=len(rec.missing_information),
        )

    logger.info("inference_complete", **log_data)


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog for JSON output."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer()
            if log_level == "DEBUG"
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level.upper(), logging.INFO)
        ),
    )

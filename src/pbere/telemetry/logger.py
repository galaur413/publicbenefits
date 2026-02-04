"""Structured JSON logging for inference telemetry."""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import structlog

from pbere.models.applicant import ApplicantProfile
from pbere.models.recommendation import AssessmentResult
from pbere.models.telemetry import InferenceTelemetry

logger = structlog.get_logger()


@dataclass
class AssessmentRecord:
    """A single assessment record for the monitor dashboard."""

    timestamp: float
    programs: List[Dict[str, object]]  # [{program, status, confidence}]
    citation_coverage: float
    rule_override_count: int
    abstention_count: int
    input_tokens: int
    output_tokens: int
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float


class MetricsStore:
    """In-memory store for recent assessment metrics.

    Keeps the last 100 assessments in a deque. Resets on server restart,
    which is fine for a development/monitoring tool.
    """

    def __init__(self, maxlen: int = 100):
        self._records: deque[AssessmentRecord] = deque(maxlen=maxlen)

    def record(self, profile: ApplicantProfile, result: AssessmentResult) -> None:
        """Record an assessment for monitoring."""
        telemetry = result.telemetry

        programs = []
        abstention_count = 0
        rule_override_count = 0

        for rec in result.recommendations:
            programs.append({
                "program": rec.program,
                "status": rec.eligibility_status.value,
                "confidence": rec.confidence,
            })
            if rec.eligibility_status.value == "Unknown":
                abstention_count += 1

        if telemetry and telemetry.rule_override_applied:
            rule_override_count = len(telemetry.rule_overrides) or 1

        self._records.append(AssessmentRecord(
            timestamp=time.time(),
            programs=programs,
            citation_coverage=telemetry.citation_coverage if telemetry else 0.0,
            rule_override_count=rule_override_count,
            abstention_count=abstention_count,
            input_tokens=telemetry.llm_input_tokens if telemetry else 0,
            output_tokens=telemetry.llm_output_tokens if telemetry else 0,
            retrieval_time_ms=telemetry.retrieval_time_ms if telemetry else 0.0,
            generation_time_ms=telemetry.generation_time_ms if telemetry else 0.0,
            total_time_ms=telemetry.total_time_ms if telemetry else 0.0,
        ))

    def get_stats(self) -> dict:
        """Return aggregated stats for the monitor dashboard."""
        records = list(self._records)
        if not records:
            return {
                "total_assessments": 0,
                "recent": [],
                "avg_citation_coverage": 0.0,
                "avg_response_time_ms": 0.0,
                "total_abstentions": 0,
                "total_rule_overrides": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "program_status_counts": {},
                "unsafe_count": 0,
            }

        recent_20 = records[-20:]

        # Aggregate stats
        total = len(records)
        avg_coverage = sum(r.citation_coverage for r in records) / total
        avg_time = sum(r.total_time_ms for r in records) / total
        total_abstentions = sum(r.abstention_count for r in records)
        total_overrides = sum(r.rule_override_count for r in records)
        total_in = sum(r.input_tokens for r in records)
        total_out = sum(r.output_tokens for r in records)

        # Per-program status distribution
        program_counts: Dict[str, Dict[str, int]] = {}
        total_program_results = 0
        for r in records:
            for p in r.programs:
                prog = p["program"]
                status = p["status"]
                if prog not in program_counts:
                    program_counts[prog] = {}
                program_counts[prog][status] = program_counts[prog].get(status, 0) + 1
                total_program_results += 1

        # Abstention rate = total abstentions / total program results
        abstention_rate = (total_abstentions / total_program_results * 100) if total_program_results else 0
        override_rate = (total_overrides / total * 100) if total else 0

        # Format recent records for JSON
        recent_list = []
        for r in reversed(recent_20):
            recent_list.append({
                "timestamp": r.timestamp,
                "programs": r.programs,
                "citation_coverage": r.citation_coverage,
                "rule_override_count": r.rule_override_count,
                "abstention_count": r.abstention_count,
                "total_time_ms": round(r.total_time_ms, 1),
            })

        return {
            "total_assessments": total,
            "recent": recent_list,
            "avg_citation_coverage": round(avg_coverage * 100, 1),
            "avg_response_time_ms": round(avg_time, 0),
            "abstention_rate": round(abstention_rate, 1),
            "total_abstentions": total_abstentions,
            "override_rate": round(override_rate, 1),
            "total_rule_overrides": total_overrides,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "program_status_counts": program_counts,
            "unsafe_count": 0,
        }


# Global metrics store instance
metrics_store = MetricsStore()


def log_inference(
    profile: ApplicantProfile,
    result: AssessmentResult,
) -> None:
    """Log a complete inference event with structured data.

    No PII is logged - only demographic categories and system metrics.
    """
    # Record in metrics store for monitor dashboard
    metrics_store.record(profile, result)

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

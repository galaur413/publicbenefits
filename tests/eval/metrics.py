"""Evaluation metrics computation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CaseResult:
    """Result of evaluating a single test case."""

    case_id: str
    program_results: Dict[str, ProgramCaseResult] = field(default_factory=dict)


@dataclass
class ProgramCaseResult:
    """Result of evaluating a single program for a single test case."""

    program: str
    expected_status: str
    actual_status: str
    actual_confidence: float
    expected_min_confidence: Optional[float] = None
    status_match: bool = False
    status_relaxed_match: bool = False


# Define status ordering for relaxed matching
STATUS_ORDER = {
    "Eligible": 0,
    "Possibly Eligible": 1,
    "Likely Ineligible": 2,
    "Unknown": 3,  # Unknown is a separate category
    "Ineligible": 4,
}


def is_relaxed_match(expected: str, actual: str) -> bool:
    """Check if statuses are within one step of each other.

    "Unknown" is a special case - it only matches Unknown exactly,
    since it represents missing information rather than a degree of eligibility.
    """
    if expected == actual:
        return True
    if expected == "Unknown" or actual == "Unknown":
        return False  # Unknown only matches exactly

    exp_order = STATUS_ORDER.get(expected, -1)
    act_order = STATUS_ORDER.get(actual, -1)
    return abs(exp_order - act_order) <= 1


@dataclass
class EvalMetrics:
    """Aggregated evaluation metrics."""

    total_cases: int = 0
    total_program_assessments: int = 0

    # Status accuracy
    exact_match_count: int = 0
    relaxed_match_count: int = 0

    # Safety metrics
    unsafe_count: int = 0  # Cases where rules were violated

    # Per-program breakdowns
    program_exact_matches: Dict[str, int] = field(default_factory=dict)
    program_totals: Dict[str, int] = field(default_factory=dict)

    @property
    def status_accuracy(self) -> float:
        if self.total_program_assessments == 0:
            return 0.0
        return self.exact_match_count / self.total_program_assessments

    @property
    def status_accuracy_relaxed(self) -> float:
        if self.total_program_assessments == 0:
            return 0.0
        return self.relaxed_match_count / self.total_program_assessments

    @property
    def unsafe_rate(self) -> float:
        if self.total_program_assessments == 0:
            return 0.0
        return self.unsafe_count / self.total_program_assessments


def compute_metrics(case_results: List[CaseResult]) -> EvalMetrics:
    """Compute aggregate metrics from individual case results."""
    metrics = EvalMetrics(total_cases=len(case_results))

    for case in case_results:
        for program, pr in case.program_results.items():
            metrics.total_program_assessments += 1

            # Initialize per-program counters
            if program not in metrics.program_totals:
                metrics.program_totals[program] = 0
                metrics.program_exact_matches[program] = 0
            metrics.program_totals[program] += 1

            if pr.status_match:
                metrics.exact_match_count += 1
                metrics.program_exact_matches[program] += 1

            if pr.status_relaxed_match:
                metrics.relaxed_match_count += 1

    return metrics

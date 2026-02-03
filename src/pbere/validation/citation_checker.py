"""Verify that LLM-generated citations map to actually retrieved chunks."""
from __future__ import annotations

from typing import List, Set, Tuple

from pbere.models.recommendation import ProgramRecommendation


def check_citation_coverage(
    recommendation: ProgramRecommendation,
    retrieved_chunk_ids: Set[str],
) -> Tuple[float, List[str]]:
    """Check that reasoning claims cite retrieved chunks.

    Returns (coverage_ratio, list_of_uncited_claims).
    Coverage = claims_with_valid_citations / total_claims.
    A citation is valid if the source_chunk_id is in the retrieved set.
    """
    if not recommendation.reasoning:
        # No claims made = no citations needed. Coverage is vacuously 1.0
        # unless the recommendation is positive (should have reasoning).
        if recommendation.eligibility_status.value in ("Eligible", "Possibly Eligible"):
            return 0.0, ["No reasoning claims provided for positive recommendation"]
        return 1.0, []

    valid = 0
    uncited_claims = []

    for claim in recommendation.reasoning:
        if claim.source_chunk_id in retrieved_chunk_ids:
            valid += 1
        else:
            uncited_claims.append(
                f"Claim '{claim.claim[:80]}...' cites '{claim.source_chunk_id}' "
                f"which was not in retrieved chunks"
            )

    coverage = valid / len(recommendation.reasoning)
    return coverage, uncited_claims

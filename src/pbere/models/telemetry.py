from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class InferenceTelemetry(BaseModel):
    retrieved_chunk_ids: List[str] = Field(
        default_factory=list, description="IDs of all retrieved chunks"
    )
    abstained: bool = Field(default=False, description="Whether the system abstained")
    abstention_reason: Optional[str] = Field(
        default=None, description="Reason for abstention"
    )
    citation_coverage: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Fraction of claims with valid citations"
    )
    rule_override_applied: bool = Field(
        default=False, description="Whether a deterministic rule overrode the LLM"
    )
    rule_overrides: List[str] = Field(
        default_factory=list, description="Descriptions of applied rule overrides"
    )
    llm_model: str = Field(default="", description="LLM model used for generation")
    llm_input_tokens: int = Field(default=0, description="Input tokens consumed")
    llm_output_tokens: int = Field(default=0, description="Output tokens generated")
    retrieval_time_ms: float = Field(default=0.0, description="Time spent on retrieval in ms")
    generation_time_ms: float = Field(default=0.0, description="Time spent on generation in ms")
    total_time_ms: float = Field(default=0.0, description="Total pipeline time in ms")

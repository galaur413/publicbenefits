"""Anthropic API client wrapper for structured output generation."""
from __future__ import annotations

import json
from typing import Any, Dict, Tuple

from anthropic import Anthropic

from pbere.models.recommendation import ProgramRecommendation


def _get_json_schema() -> Dict[str, Any]:
    """Get the JSON schema for ProgramRecommendation."""
    return ProgramRecommendation.model_json_schema()


class ClaudeClient:
    """Thin wrapper around the Anthropic API for eligibility assessments."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5-20250514"):
        self.client = Anthropic(api_key=api_key)
        self.model = model

    def generate_assessment(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[ProgramRecommendation, Dict[str, int]]:
        """Generate a program eligibility assessment.

        Returns (recommendation, token_usage) where token_usage has
        'input_tokens' and 'output_tokens'.
        """
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )

        # Extract the text content
        text = response.content[0].text

        # Parse JSON from the response
        recommendation = _parse_recommendation(text)

        token_usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }

        return recommendation, token_usage


def _parse_recommendation(text: str) -> ProgramRecommendation:
    """Parse a ProgramRecommendation from LLM text output.

    Handles both clean JSON and JSON embedded in markdown code blocks.
    """
    # Try to extract JSON from code blocks
    cleaned = text.strip()
    if "```json" in cleaned:
        start = cleaned.index("```json") + 7
        end = cleaned.index("```", start)
        cleaned = cleaned[start:end].strip()
    elif "```" in cleaned:
        start = cleaned.index("```") + 3
        end = cleaned.index("```", start)
        cleaned = cleaned[start:end].strip()

    data = json.loads(cleaned)
    return ProgramRecommendation.model_validate(data)

"""Normalize and clean raw document text."""
from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    """Clean and normalize markdown text while preserving structure.

    - Normalizes Unicode characters (curly quotes, em-dashes, etc.)
    - Collapses excessive blank lines
    - Strips trailing whitespace per line
    - Preserves markdown tables and headings
    """
    text = _normalize_unicode(text)
    text = _collapse_blank_lines(text)
    text = _strip_trailing_whitespace(text)
    return text.strip()


def _normalize_unicode(text: str) -> str:
    """Replace common Unicode characters with ASCII equivalents."""
    replacements = {
        "\u2018": "'",   # Left single quote
        "\u2019": "'",   # Right single quote
        "\u201c": '"',   # Left double quote
        "\u201d": '"',   # Right double quote
        "\u2013": "-",   # En dash
        "\u2014": "--",  # Em dash
        "\u2026": "...", # Ellipsis
        "\u00a0": " ",   # Non-breaking space
        "\u200b": "",    # Zero-width space
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _collapse_blank_lines(text: str) -> str:
    """Collapse 3+ consecutive blank lines to 2."""
    return re.sub(r"\n{3,}", "\n\n", text)


def _strip_trailing_whitespace(text: str) -> str:
    """Strip trailing whitespace from each line."""
    lines = text.split("\n")
    return "\n".join(line.rstrip() for line in lines)

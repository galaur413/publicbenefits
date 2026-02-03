"""Policy-aware document chunking.

Splits documents by markdown headings while keeping tables intact.
Each chunk inherits metadata from the parent document and gets a unique chunk_id.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

from pbere.ingestion.loader import RawDocument
from pbere.ingestion.normalizer import normalize_text


@dataclass
class DocumentChunk:
    """A chunk of a policy document ready for embedding."""

    chunk_id: str
    text: str
    metadata: Dict[str, str]


# Target chunk size in characters (roughly 400-800 tokens)
MAX_CHUNK_CHARS = 2000
MIN_CHUNK_CHARS = 200

# Regex to match markdown headings (## or ###)
HEADING_PATTERN = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)


def chunk_document(document: RawDocument) -> List[DocumentChunk]:
    """Split a document into policy-aware chunks.

    Strategy:
    1. Split on ## and ### headings as primary boundaries
    2. Keep tables intact (never split mid-table)
    3. Merge small sections with the next section
    4. Each chunk gets metadata from the parent document
    """
    text = normalize_text(document.content)
    sections = _split_by_headings(text)
    chunks = _merge_small_sections(sections)

    program = document.metadata.get("program", "unknown").lower()
    state = document.metadata.get("state", "unknown").lower()
    section_slug = _slugify(document.metadata.get("section_heading", "unknown"))

    result = []
    for i, (heading, body) in enumerate(chunks):
        chunk_text = f"{heading}\n\n{body}".strip() if heading else body.strip()
        if not chunk_text or len(chunk_text) < MIN_CHUNK_CHARS // 2:
            continue

        chunk_id = f"{program}_{state}_{section_slug}_{i}"

        metadata = dict(document.metadata)
        if heading:
            # Override section_heading with the chunk's actual heading
            clean_heading = heading.lstrip("#").strip()
            metadata["chunk_section"] = clean_heading

        metadata["chunk_id"] = chunk_id
        metadata["source_path"] = document.source_path

        result.append(DocumentChunk(
            chunk_id=chunk_id,
            text=chunk_text,
            metadata=metadata,
        ))

    return result


def _split_by_headings(text: str) -> List[tuple]:
    """Split text into (heading, body) tuples by ## and ### headings."""
    sections = []
    matches = list(HEADING_PATTERN.finditer(text))

    if not matches:
        return [("", text)]

    # Content before the first heading
    pre_heading = text[:matches[0].start()].strip()
    if pre_heading:
        sections.append(("", pre_heading))

    for i, match in enumerate(matches):
        heading = match.group(0)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((heading, body))

    return sections


def _merge_small_sections(
    sections: List[tuple],
) -> List[tuple]:
    """Merge sections that are too small with the following section.

    Also splits sections that are too large, respecting table boundaries.
    """
    if not sections:
        return []

    merged = []
    buffer_heading = ""
    buffer_body = ""

    for heading, body in sections:
        combined_text = f"{buffer_heading}\n\n{buffer_body}\n\n{heading}\n\n{body}".strip()

        if len(combined_text) > MAX_CHUNK_CHARS and buffer_body:
            # Flush the buffer first
            merged.append((buffer_heading, buffer_body))
            buffer_heading = heading
            buffer_body = body
        elif len(buffer_body) < MIN_CHUNK_CHARS:
            # Buffer is too small, accumulate
            if buffer_heading:
                buffer_body = f"{buffer_body}\n\n{heading}\n\n{body}".strip()
            else:
                buffer_heading = heading
                buffer_body = body
        else:
            # Buffer is good size, flush and start new
            if buffer_body:
                merged.append((buffer_heading, buffer_body))
            buffer_heading = heading
            buffer_body = body

    # Don't forget the last buffer
    if buffer_body:
        merged.append((buffer_heading, buffer_body))

    # Split any oversized chunks
    final = []
    for heading, body in merged:
        full_text = f"{heading}\n\n{body}".strip() if heading else body
        if len(full_text) > MAX_CHUNK_CHARS * 1.5:
            sub_chunks = _split_large_body(heading, body)
            final.extend(sub_chunks)
        else:
            final.append((heading, body))

    return final


def _split_large_body(heading: str, body: str) -> List[tuple]:
    """Split a large body into multiple chunks, respecting table boundaries."""
    paragraphs = _split_preserving_tables(body)
    chunks = []
    current_parts = []
    current_len = 0

    for para in paragraphs:
        para_len = len(para)
        if current_len + para_len > MAX_CHUNK_CHARS and current_parts:
            chunks.append((heading if not chunks else "", "\n\n".join(current_parts)))
            current_parts = []
            current_len = 0

        current_parts.append(para)
        current_len += para_len

    if current_parts:
        chunks.append((heading if not chunks else "", "\n\n".join(current_parts)))

    return chunks


def _split_preserving_tables(text: str) -> List[str]:
    """Split text into paragraphs, keeping markdown tables as single units."""
    lines = text.split("\n")
    paragraphs = []
    current = []
    in_table = False

    for line in lines:
        is_table_line = line.strip().startswith("|") or re.match(r"^\s*\|?[-:| ]+\|?\s*$", line)

        if is_table_line:
            if not in_table and current:
                # Flush non-table content before table
                content = "\n".join(current).strip()
                if content:
                    paragraphs.append(content)
                current = []
            in_table = True
            current.append(line)
        else:
            if in_table:
                # End of table
                content = "\n".join(current).strip()
                if content:
                    paragraphs.append(content)
                current = []
                in_table = False

            if line.strip() == "" and current:
                content = "\n".join(current).strip()
                if content:
                    paragraphs.append(content)
                current = []
            else:
                current.append(line)

    if current:
        content = "\n".join(current).strip()
        if content:
            paragraphs.append(content)

    return paragraphs


def _slugify(text: str) -> str:
    """Convert text to a URL-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text[:40]  # Limit length

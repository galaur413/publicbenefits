"""Load markdown policy documents with YAML frontmatter."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import frontmatter


REQUIRED_METADATA = ["program", "state", "effective_date", "section_heading", "source_url"]


@dataclass
class RawDocument:
    """A loaded policy document before chunking."""

    content: str  # Markdown body (no frontmatter)
    metadata: Dict[str, str]  # Parsed YAML frontmatter
    source_path: str  # File path for debugging


def load_documents(knowledge_base_path: str) -> List[RawDocument]:
    """Recursively load all .md files from the knowledge base directory.

    Each file must have YAML frontmatter with required metadata fields.
    """
    documents = []

    for root, _dirs, files in os.walk(knowledge_base_path):
        for filename in sorted(files):
            if not filename.endswith(".md"):
                continue

            filepath = os.path.join(root, filename)
            doc = _load_single_document(filepath)
            if doc is not None:
                documents.append(doc)

    return documents


def _load_single_document(filepath: str) -> RawDocument | None:
    """Load and validate a single markdown document."""
    with open(filepath, "r", encoding="utf-8") as f:
        post = frontmatter.load(f)

    metadata = dict(post.metadata)

    # Validate required fields
    missing = [field for field in REQUIRED_METADATA if field not in metadata]
    if missing:
        raise ValueError(
            f"Document {filepath} missing required metadata: {', '.join(missing)}"
        )

    content = post.content.strip()
    if not content:
        return None

    # Normalize tags to comma-separated string if it's a list
    if "tags" in metadata and isinstance(metadata["tags"], list):
        metadata["tags"] = ",".join(metadata["tags"])

    # Ensure source_name exists
    if "source_name" not in metadata:
        metadata["source_name"] = metadata["section_heading"]

    return RawDocument(
        content=content,
        metadata=metadata,
        source_path=filepath,
    )

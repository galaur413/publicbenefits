"""RAG retrieval layer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import chromadb

from pbere.models.applicant import ApplicantProfile
from pbere.retrieval.query_builder import build_single_query


@dataclass
class RetrievedChunk:
    """A chunk retrieved from the vector store."""

    chunk_id: str
    text: str
    metadata: Dict[str, str]
    distance: float  # Lower = more similar for cosine


def retrieve_for_program(
    collection: chromadb.Collection,
    profile: ApplicantProfile,
    program: str,
    top_k: int = 8,
    distance_threshold: Optional[float] = None,
) -> List[RetrievedChunk]:
    """Retrieve relevant policy chunks for a specific program.

    Filters by program and state (including Federal rules).
    Returns chunks sorted by relevance (lowest distance first).
    """
    query = build_single_query(profile, program)

    state_values = ["Federal"]
    if profile.state:
        state_values.append(profile.state)

    where_filter = {
        "$and": [
            {"program": program},
            {"state": {"$in": state_values}},
        ]
    }

    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        # If metadata filter returns no results, try without state filter
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"program": program},
            include=["documents", "metadatas", "distances"],
        )

    chunks = []
    if results and results["ids"] and results["ids"][0]:
        for i, chunk_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i] if results["distances"] else 0
            if distance_threshold and distance > distance_threshold:
                continue

            chunks.append(RetrievedChunk(
                chunk_id=chunk_id,
                text=results["documents"][0][i],
                metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                distance=distance,
            ))

    return chunks


def retrieve_for_all_programs(
    collection: chromadb.Collection,
    profile: ApplicantProfile,
    top_k: int = 8,
    distance_threshold: Optional[float] = None,
) -> Dict[str, List[RetrievedChunk]]:
    """Retrieve relevant chunks for all programs.

    Returns {program: [RetrievedChunk]}.
    """
    programs = ["SNAP", "Medicaid", "WIC", "LIHEAP"]
    return {
        program: retrieve_for_program(
            collection, profile, program, top_k, distance_threshold
        )
        for program in programs
    }

"""ChromaDB vector store wrapper."""
from __future__ import annotations

from typing import TYPE_CHECKING, List

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

if TYPE_CHECKING:
    from pbere.ingestion.chunker import DocumentChunk

DEFAULT_COLLECTION_NAME = "policy_documents"


def get_chroma_client(db_path: str) -> chromadb.ClientAPI:
    """Get a persistent ChromaDB client."""
    return chromadb.PersistentClient(path=db_path)


def get_collection(
    db_path: str,
    embedding_model: str = "all-mpnet-base-v2",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> chromadb.Collection:
    """Get or create a ChromaDB collection with the specified embedding function."""
    client = get_chroma_client(db_path)
    embedding_fn = SentenceTransformerEmbeddingFunction(
        model_name=embedding_model,
    )
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(
    collection: chromadb.Collection,
    chunks: List[DocumentChunk],
    batch_size: int = 100,
) -> int:
    """Upsert document chunks into ChromaDB.

    Uses upsert to be idempotent - running ingestion twice won't duplicate chunks.
    Returns the number of chunks upserted.
    """
    total = 0

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]

        ids = [c.chunk_id for c in batch]
        documents = [c.text for c in batch]
        metadatas = [_sanitize_metadata(c.metadata) for c in batch]

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        total += len(batch)

    return total


def _sanitize_metadata(metadata: dict) -> dict:
    """Ensure all metadata values are ChromaDB-compatible types.

    ChromaDB only supports str, int, float, and bool metadata values.
    """
    sanitized = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        elif isinstance(value, list):
            sanitized[key] = ",".join(str(v) for v in value)
        elif value is not None:
            sanitized[key] = str(value)
    return sanitized

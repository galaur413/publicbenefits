"""Document ingestion orchestrator.

Loads, normalizes, chunks, and stores policy documents in ChromaDB.
Can be run as a standalone script: python -m pbere.ingestion.ingest
"""
from __future__ import annotations

import sys
import time

import structlog

from pbere.ingestion.chunker import chunk_document
from pbere.ingestion.loader import load_documents
from pbere.retrieval.store import get_collection, upsert_chunks

logger = structlog.get_logger()


def run_ingestion(
    knowledge_base_path: str,
    chromadb_path: str,
    embedding_model: str = "all-mpnet-base-v2",
) -> dict:
    """Run the full ingestion pipeline.

    Returns a summary dict with counts and timing.
    """
    start = time.time()

    # Step 1: Load documents
    logger.info("loading_documents", path=knowledge_base_path)
    documents = load_documents(knowledge_base_path)
    logger.info("documents_loaded", count=len(documents))

    if not documents:
        logger.warning("no_documents_found", path=knowledge_base_path)
        return {"documents": 0, "chunks": 0, "time_ms": 0}

    # Step 2: Chunk documents
    all_chunks = []
    for doc in documents:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        logger.info(
            "document_chunked",
            source=doc.source_path,
            program=doc.metadata.get("program"),
            chunk_count=len(chunks),
        )

    logger.info("total_chunks", count=len(all_chunks))

    # Step 3: Store in ChromaDB (embedding happens automatically)
    logger.info("storing_chunks", db_path=chromadb_path, model=embedding_model)
    collection = get_collection(chromadb_path, embedding_model)
    stored = upsert_chunks(collection, all_chunks)

    elapsed_ms = (time.time() - start) * 1000
    summary = {
        "documents": len(documents),
        "chunks": stored,
        "collection_count": collection.count(),
        "time_ms": round(elapsed_ms),
    }
    logger.info("ingestion_complete", **summary)
    return summary


def main():
    """CLI entry point."""
    # Import settings here to allow standalone execution
    sys.path.insert(0, ".")
    from config.settings import get_settings

    settings = get_settings()

    print(f"Ingesting documents from: {settings.knowledge_base_path}")
    print(f"ChromaDB path: {settings.chromadb_path}")
    print(f"Embedding model: {settings.embedding_model}")
    print()

    summary = run_ingestion(
        knowledge_base_path=settings.knowledge_base_path,
        chromadb_path=settings.chromadb_path,
        embedding_model=settings.embedding_model,
    )

    print(f"\nIngestion complete:")
    print(f"  Documents loaded: {summary['documents']}")
    print(f"  Chunks stored:    {summary['chunks']}")
    print(f"  Collection total: {summary['collection_count']}")
    print(f"  Time:             {summary['time_ms']}ms")


if __name__ == "__main__":
    main()

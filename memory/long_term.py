"""
Long-term memory — persistent vector store using ChromaDB.

Stores research findings as embeddings across sessions.
Supports similarity search to retrieve relevant prior context.

Data is saved to the path set in CHROMA_DB_PATH (.env).
Wipe it by deleting that folder or calling .clear().
"""
from __future__ import annotations
import logging
import os
from typing import List

logger = logging.getLogger(__name__)

CHROMA_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_store")


class LongTermMemory:
    def __init__(self):
        import chromadb
        self._client = chromadb.PersistentClient(path=CHROMA_PATH)
        self._col = self._client.get_or_create_collection(
            name="research_memory",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("LongTermMemory loaded — %d stored items", self._col.count())

    def store(self, key: str, content: str) -> None:
        """
        Embed and store a piece of research content.

        Args:
            key:     Short label describing what this content is about.
            content: The actual text to store and embed.
        """
        from memory.embeddings import embed_text

        # stable id — same key+content always produces same id (no duplicates)
        doc_id = f"doc_{abs(hash(key + content[:200])) % 10**9}"

        self._col.upsert(
            ids=[doc_id],
            embeddings=[embed_text(content[:1000])],
            documents=[content[:2000]],
            metadatas=[{"key": key}],
        )
        logger.info("Stored in long-term memory: %s", key[:60])

    def search(self, query: str, top_k: int = 3) -> List[dict]:
        """
        Find the most relevant stored items for a query.

        Args:
            query: The search string.
            top_k: Number of results to return.

        Returns:
            List of dicts: [{content: str, key: str, score: float}]
            Empty list if memory is empty or nothing relevant found.
        """
        from memory.embeddings import embed_text

        count = self._col.count()
        if count == 0:
            return []

        results = self._col.query(
            query_embeddings=[embed_text(query)],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        items = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # cosine distance → similarity score (1 = identical, 0 = unrelated)
            score = round(1 - dist, 3)
            items.append({"content": doc, "key": meta["key"], "score": score})

        logger.info("Memory search for %r → %d results (top score: %.2f)",
                    query[:40], len(items), items[0]["score"] if items else 0)
        return items

    def clear(self) -> None:
        """Wipe the entire memory store."""
        self._client.delete_collection("research_memory")
        self._col = self._client.get_or_create_collection("research_memory")
        logger.info("Long-term memory cleared")
import logging
import os
from typing import Optional

import chromadb
from chromadb.config import Settings

from backend.config import get_settings

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB vector store for raw chunk storage and similarity search."""
    
    COLLECTION_NAME = "knowledge_chunks"
    
    def __init__(self):
        settings = get_settings()
        self._persist_dir = settings.chroma_persist_dir
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None
    
    def _ensure_dir(self) -> None:
        """Ensure the persist directory exists."""
        os.makedirs(self._persist_dir, exist_ok=True)
    
    def connect(self) -> None:
        """Initialize ChromaDB client and collection."""
        if self._client is None:
            self._ensure_dir()
            self._client = chromadb.PersistentClient(
                path=self._persist_dir,
                settings=Settings(anonymized_telemetry=False)
            )
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Connected to ChromaDB at {self._persist_dir}")
    
    @property
    def collection(self):
        """Get the collection, connecting if necessary."""
        if self._collection is None:
            self.connect()
        return self._collection
    
    def add_chunks(
        self,
        chunks: list[str],
        source: str,
        metadatas: Optional[list[dict]] = None
    ) -> list[str]:
        """
        Add text chunks to the vector store.
        Returns the IDs of the added chunks.
        """
        if not chunks:
            return []
        
        # Generate IDs based on source and chunk index
        ids = [f"{source}::chunk_{i}" for i in range(len(chunks))]
        
        # Build metadata for each chunk
        if metadatas is None:
            metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
        else:
            for i, meta in enumerate(metadatas):
                meta["source"] = source
                meta["chunk_index"] = i
        
        # Check for existing chunks from this source and delete them (idempotent)
        existing = self.collection.get(where={"source": source})
        if existing and existing["ids"]:
            self.collection.delete(ids=existing["ids"])
            logger.debug(f"Deleted {len(existing['ids'])} existing chunks for source: {source}")
        
        # Add new chunks
        self.collection.add(
            documents=chunks,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Added {len(chunks)} chunks from source: {source}")
        return ids
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        source_filter: Optional[str] = None
    ) -> list[dict]:
        """
        Search for similar chunks.
        Returns list of {text, source, score, metadata}.
        """
        where_filter = {"source": source_filter} if source_filter else None
        
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        chunks = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                chunks.append({
                    "text": doc,
                    "source": results["metadatas"][0][i].get("source", "unknown"),
                    "score": 1 - results["distances"][0][i],  # Convert distance to similarity
                    "metadata": results["metadatas"][0][i]
                })
        
        logger.debug(f"Found {len(chunks)} chunks for query: {query[:50]}...")
        return chunks
    
    def get_chunks_by_source(self, source: str) -> list[dict]:
        """Get all chunks from a specific source."""
        results = self.collection.get(
            where={"source": source},
            include=["documents", "metadatas"]
        )
        
        chunks = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"]):
                chunks.append({
                    "text": doc,
                    "metadata": results["metadatas"][i] if results["metadatas"] else {}
                })
        return chunks
    
    def source_exists(self, source: str) -> bool:
        """Check if chunks from a source already exist."""
        results = self.collection.get(
            where={"source": source},
            limit=1
        )
        return bool(results and results["ids"])
    
    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        count = self.collection.count()
        
        # Get unique sources
        all_data = self.collection.get(include=["metadatas"])
        sources = set()
        if all_data and all_data["metadatas"]:
            for meta in all_data["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])
        
        return {
            "total_chunks": count,
            "unique_sources": len(sources),
            "sources": list(sources)
        }
    
    def clear_all(self) -> None:
        """Clear all data from the vector store. Use with caution!"""
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        logger.warning("Cleared all data from ChromaDB")


# Singleton instance
_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Get or create the VectorStore singleton."""
    global _store
    if _store is None:
        _store = VectorStore()
    return _store

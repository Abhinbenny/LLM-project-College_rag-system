"""
Vector Database Manager.
Provides vector indexing, cosine similarity search, chunk retrieval,
collection statistics, and persistent disk storage.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

from core.document_loader import Document
from core.embeddings import BaseEmbeddingEngine, FastTFIDFEmbeddingEngine


class CollegeVectorStore:
    """
    Persistent Vector Store for College Documents.
    Maintains document chunks, vector embeddings, and exact citation metadata.
    """

    def __init__(self, storage_dir: Path, embedding_engine: Optional[BaseEmbeddingEngine] = None):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.storage_dir / "college_index.json"

        self.embedding_engine = embedding_engine or FastTFIDFEmbeddingEngine()
        self.chunks: List[Document] = []
        self.embeddings: Optional[np.ndarray] = None
        self._load_from_disk()

    def _load_from_disk(self):
        """Loads cached index and metadata from disk if available."""
        if not self.index_file.exists():
            return

        try:
            with open(self.index_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            raw_chunks = data.get("chunks", [])
            self.chunks = [
                Document(
                    page_content=item["text"],
                    metadata=item["metadata"]
                )
                for item in raw_chunks
            ]

            if self.chunks:
                texts = [c.page_content for c in self.chunks]
                raw_embeds = self.embedding_engine.embed_documents(texts)
                self.embeddings = np.array(raw_embeds, dtype=np.float32)
        except Exception as e:
            print(f"Notice: Could not load existing vector index from disk: {e}")
            self.chunks = []
            self.embeddings = None

    def _save_to_disk(self):
        """Saves current chunks and metadata to disk."""
        data = {
            "chunks": [
                {
                    "text": c.page_content,
                    "metadata": c.metadata
                }
                for c in self.chunks
            ]
        }
        with open(self.index_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def add_documents(self, new_chunks: List[Document]):
        """
        Adds newly chunked documents to the vector store,
        recomputes embeddings, and updates persistent storage.
        """
        if not new_chunks:
            return

        # Deduplicate based on chunk_id
        existing_ids = {c.metadata.get("chunk_id") for c in self.chunks}
        filtered_chunks = [c for c in new_chunks if c.metadata.get("chunk_id") not in existing_ids]

        if not filtered_chunks:
            return

        self.chunks.extend(filtered_chunks)
        # Re-compute embeddings for entire corpus
        texts = [c.page_content for c in self.chunks]
        raw_embeds = self.embedding_engine.embed_documents(texts)
        self.embeddings = np.array(raw_embeds, dtype=np.float32)
        self._save_to_disk()

    def similarity_search(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.05
    ) -> List[Tuple[Document, float]]:
        """
        Performs vector similarity search against the indexed college documents.
        Returns a list of (Document, similarity_score) sorted in descending order of relevance.
        """
        if not self.chunks or self.embeddings is None or len(self.embeddings) == 0:
            return []

        # Generate query embedding
        query_vec = np.array(self.embedding_engine.embed_query(query), dtype=np.float32)
        q_norm = np.linalg.norm(query_vec)
        if q_norm > 0:
            query_vec = query_vec / q_norm

        # Compute cosine similarity: dot product of normalized vectors
        scores = np.dot(self.embeddings, query_vec)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1]

        results: List[Tuple[Document, float]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= score_threshold and idx < len(self.chunks):
                results.append((self.chunks[idx], score))
            if len(results) >= top_k:
                break

        return results

    def get_collection_stats(self) -> Dict[str, Any]:
        """Returns statistics on currently indexed college documents."""
        if not self.chunks:
            return {
                "total_documents": 0,
                "total_chunks": 0,
                "documents": {}
            }

        doc_summary: Dict[str, Dict[str, Any]] = {}
        for c in self.chunks:
            src = c.metadata.get("source", "Unknown")
            page = c.metadata.get("page", 1)
            file_type = c.metadata.get("file_type", "Unknown")

            if src not in doc_summary:
                doc_summary[src] = {
                    "source": src,
                    "file_type": file_type,
                    "pages": set(),
                    "chunk_count": 0,
                    "total_chars": 0
                }
            doc_summary[src]["pages"].add(page)
            doc_summary[src]["chunk_count"] += 1
            doc_summary[src]["total_chars"] += len(c.page_content)

        formatted_docs = []
        for src, info in doc_summary.items():
            formatted_docs.append({
                "name": src,
                "file_type": info["file_type"],
                "total_pages": len(info["pages"]),
                "pages_list": sorted(list(info["pages"])),
                "chunks": info["chunk_count"],
                "total_chars": info["total_chars"]
            })

        return {
            "total_documents": len(formatted_docs),
            "total_chunks": len(self.chunks),
            "documents": formatted_docs
        }

    def get_chunks_for_doc(self, doc_name: str) -> List[Document]:
        """Returns all chunks belonging to a specific document."""
        return [c for c in self.chunks if c.metadata.get("source") == doc_name]

    def delete_document(self, doc_name: str) -> int:
        """
        Removes all chunks and vector embeddings of a specific document from the vector store.
        Returns the number of deleted chunks.
        """
        initial_count = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.metadata.get("source") != doc_name]
        deleted_count = initial_count - len(self.chunks)

        if self.chunks:
            texts = [c.page_content for c in self.chunks]
            raw_embeds = self.embedding_engine.embed_documents(texts)
            self.embeddings = np.array(raw_embeds, dtype=np.float32)
        else:
            self.embeddings = None

        self._save_to_disk()
        return deleted_count

    def clear_all(self):
        """Clears all indexed documents and wipes the store."""
        self.chunks = []
        self.embeddings = None
        if self.index_file.exists():
            try:
                os.remove(self.index_file)
            except OSError:
                pass

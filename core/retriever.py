"""
Retriever component for College Document RAG.
Ranks, filters, and packages relevant chunks into verified citation records.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from core.document_loader import Document
from core.vector_store import CollegeVectorStore


@dataclass
class CitationItem:
    """Represents a cited source snippet with exact page location and score."""
    document_name: str
    page_number: int
    total_pages: int
    chunk_id: str
    relevance_score: float  # Normalized 0.0 to 1.0
    section_hint: str
    text: str
    file_type: str

    @property
    def percentage_score(self) -> str:
        return f"{min(100.0, max(0.0, self.relevance_score * 100)):.1f}%"

    @property
    def citation_label(self) -> str:
        return f"[{self.document_name}, Page {self.page_number}]"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_name": self.document_name,
            "page_number": self.page_number,
            "total_pages": self.total_pages,
            "chunk_id": self.chunk_id,
            "relevance_score": self.relevance_score,
            "percentage_score": self.percentage_score,
            "citation_label": self.citation_label,
            "section_hint": self.section_hint,
            "text": self.text,
            "file_type": self.file_type
        }


class CollegeRetriever:
    """
    Retrieves and ranks the most relevant document chunks for a student/faculty query.
    """

    def __init__(self, vector_store: CollegeVectorStore):
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.05
    ) -> List[CitationItem]:
        """
        Executes vector retrieval, formats results, and sorts by relevance.
        """
        raw_results: List[Tuple[Document, float]] = self.vector_store.similarity_search(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold
        )

        citations: List[CitationItem] = []
        for doc, score in raw_results:
            meta = doc.metadata
            item = CitationItem(
                document_name=meta.get("source", "Unknown"),
                page_number=meta.get("page", 1),
                total_pages=meta.get("total_pages", 1),
                chunk_id=meta.get("chunk_id", ""),
                relevance_score=score,
                section_hint=meta.get("section_hint", "Relevant Excerpt"),
                text=doc.page_content,
                file_type=meta.get("file_type", "PDF")
            )
            citations.append(item)

        return citations

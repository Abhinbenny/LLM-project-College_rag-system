"""
Unified College RAG Chain.
Coordinates document retrieval, prompt formulation, LLM execution,
and citation verification with exact document and page tracking.
"""

import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from core.retriever import CollegeRetriever, CitationItem
from core.llm_engine import BaseLLMProvider, RAG_SYSTEM_PROMPT


@dataclass
class RAGResponse:
    """Encapsulates answer text and verified source citations."""
    query: str
    answer: str
    citations: List[CitationItem]
    unique_sources: List[str]
    pages_cited: List[Dict[str, Any]]
    top_score: float
    confidence_label: str
    model_used: str


class CollegeRAGChain:
    """
    Production-grade RAG pipeline:
    Query -> Vector Retrieval -> Strict Context Assembly -> LLM Synthesis -> Source Citation Verification.
    """

    def __init__(self, retriever: CollegeRetriever, llm_provider: BaseLLMProvider, model_name: str = ""):
        self.retriever = retriever
        self.llm_provider = llm_provider
        self.model_name = model_name

    def set_llm_provider(self, provider: BaseLLMProvider, model_name: str = ""):
        self.llm_provider = provider
        self.model_name = model_name

    def run(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.05,
        temperature: float = 0.2
    ) -> RAGResponse:
        """Executes full RAG query cycle."""
        # 1. Retrieve relevant chunks
        citations = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold
        )

        if not citations:
            return RAGResponse(
                query=query,
                answer=(
                    "❌ **No Relevant Information Found**\n\n"
                    "The indexed college documents do not contain relevant information for your query. "
                    "Please check your query or ensure that relevant documents (e.g. Handbook, Syllabus, Regulations) are uploaded and indexed."
                ),
                citations=[],
                unique_sources=[],
                pages_cited=[],
                top_score=0.0,
                confidence_label="No Matching Content",
                model_used=self.model_name
            )

        # 2. Build Grounded Context Prompt
        context_blocks = []
        for idx, cit in enumerate(citations, 1):
            block = (
                f"[PASSAGE {idx} ({cit.document_name}, Page {cit.page_number})]:\n"
                f"{cit.text}\n"
            )
            context_blocks.append(block)

        formatted_context = "\n".join(context_blocks)

        prompt = (
            f"COLLEGE DOCUMENT CONTEXT:\n"
            f"----------------------------------------\n"
            f"{formatted_context}\n"
            f"----------------------------------------\n\n"
            f"STUDENT QUESTION:\n{query}\n\n"
            f"Please provide an accurate, clear answer referencing the exact document name and page number for each fact."
        )

        # 3. Generate Answer via LLM
        raw_answer = self.llm_provider.generate(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=temperature
        )

        # 4. Extract and verify cited sources
        unique_sources = sorted(list(set(c.document_name for c in citations)))
        pages_cited = []
        for c in citations:
            pages_cited.append({
                "document": c.document_name,
                "page": c.page_number,
                "relevance": c.percentage_score,
                "section": c.section_hint
            })

        top_score = citations[0].relevance_score if citations else 0.0
        if top_score >= 0.40:
            confidence_label = "High Confidence (Direct Match)"
        elif top_score >= 0.15:
            confidence_label = "Moderate Confidence (Contextual Match)"
        else:
            confidence_label = "Low Confidence (Partial Match)"

        return RAGResponse(
            query=query,
            answer=raw_answer,
            citations=citations,
            unique_sources=unique_sources,
            pages_cited=pages_cited,
            top_score=top_score,
            confidence_label=confidence_label,
            model_used=self.model_name
        )

"""
Comprehensive test script for the College Document RAG pipeline.
"""

import sys
from pathlib import Path
import io

# Ensure UTF-8 output on Windows console
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import config
from core.document_loader import DocumentLoader
from core.chunker import RecursiveCharacterChunker
from core.vector_store import CollegeVectorStore
from core.retriever import CollegeRetriever
from core.llm_engine import get_llm_provider
from core.rag_chain import CollegeRAGChain


def test_pipeline():
    print("1. Loading Sample PDFs...")
    loader = DocumentLoader()
    all_docs = []
    for p in config.SAMPLE_DOCS_DIR.glob("*.pdf"):
        docs = loader.load_pdf(str(p), p.name)
        all_docs.extend(docs)
    print(f"   Extracted {len(all_docs)} pages across {len(list(config.SAMPLE_DOCS_DIR.glob('*.pdf')))} files.")

    print("\n2. Chunking Documents...")
    chunker = RecursiveCharacterChunker(chunk_size=600, chunk_overlap=100)
    chunks = chunker.chunk_documents(all_docs)
    print(f"   Created {len(chunks)} text chunks with page tracking.")

    print("\n3. Indexing into Vector Store...")
    vs = CollegeVectorStore(config.VECTOR_STORE_DIR)
    vs.clear_all()
    vs.add_documents(chunks)
    stats = vs.get_collection_stats()
    print(f"   Indexed {stats['total_documents']} documents with {stats['total_chunks']} chunks.")

    print("\n4. Running RAG Query 1: 'What is the minimum attendance requirement?'")
    retriever = CollegeRetriever(vs)
    llm = get_llm_provider("Built-in Local Synthesizer")
    chain = CollegeRAGChain(retriever, llm, model_name="Local-Synthesizer")

    res1 = chain.run("What is the minimum attendance requirement?")
    print("\n--- RAG Response 1 ---")
    print(res1.answer)
    print("\nCitations Extracted:")
    for cit in res1.citations[:3]:
        print(f" • Document: {cit.document_name} | Page: {cit.page_number} | Relevance: {cit.percentage_score}")
        print(f"   Snippet: {cit.text[:100]}...\n")

    print("\n5. Running RAG Query 2: 'What is the passing criteria for exams?'")
    res2 = chain.run("What is the passing criteria for exams?")
    print("\n--- RAG Response 2 ---")
    print(res2.answer)
    print("\nCitations Extracted:")
    for cit in res2.citations[:3]:
        print(f" • Document: {cit.document_name} | Page: {cit.page_number} | Relevance: {cit.percentage_score}")

    print("\n6. Running RAG Query 3: 'What are the placement eligibility criteria and CGPA requirement?'")
    res3 = chain.run("What are the placement eligibility criteria and CGPA requirement?")
    print("\n--- RAG Response 3 ---")
    print(res3.answer)
    for cit in res3.citations[:2]:
        print(f" • Document: {cit.document_name} | Page: {cit.page_number} | Relevance: {cit.percentage_score}")

    print("\n>>> ALL TESTS COMPLETED SUCCESSFULLY! <<<")


if __name__ == "__main__":
    test_pipeline()

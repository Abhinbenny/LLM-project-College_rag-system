"""
Verification script for DOCX uploading, retrieval, and document deletion.
"""

import sys
from pathlib import Path

# UTF-8 stdout
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import config
from core.document_loader import DocumentLoader
from core.chunker import RecursiveCharacterChunker
from core.vector_store import CollegeVectorStore
from core.retriever import CollegeRetriever
from core.llm_engine import get_llm_provider
from core.rag_chain import CollegeRAGChain


def test_docx_and_delete_flow():
    vs = CollegeVectorStore(config.VECTOR_STORE_DIR)
    initial_stats = vs.get_collection_stats()
    print(f"Initial State: {initial_stats['total_documents']} documents, {initial_stats['total_chunks']} chunks.")

    # 1. Load and Index sample DOCX
    docx_path = config.SAMPLE_DOCS_DIR / "Hostel and Mess Rules.docx"
    print(f"\n1. Indexing DOCX: {docx_path.name}...")
    loader = DocumentLoader()
    docs = loader.load_docx(str(docx_path), docx_path.name)
    chunker = RecursiveCharacterChunker(chunk_size=config.DEFAULT_CHUNK_SIZE, chunk_overlap=config.DEFAULT_CHUNK_OVERLAP)
    docx_chunks = chunker.chunk_documents(docs)
    vs.add_documents(docx_chunks)

    post_index_stats = vs.get_collection_stats()
    print(f"Post-Index State: {post_index_stats['total_documents']} documents, {post_index_stats['total_chunks']} chunks.")
    assert any(d["name"] == docx_path.name for d in post_index_stats["documents"]), "DOCX should be in vector store!"

    # 2. Query against DOCX
    retriever = CollegeRetriever(vs)
    llm = get_llm_provider("Built-in Local Synthesizer")
    chain = CollegeRAGChain(retriever, llm, model_name="Local-Synthesizer")

    print("\n2. Querying RAG: 'What are the mess timings and utensils penalty?'")
    rag_res = chain.run("What are the mess timings and utensils penalty?")
    print(rag_res.answer)
    print("\nCitations retrieved:")
    cited_docs = [c.document_name for c in rag_res.citations]
    for c in rag_res.citations:
        print(f" -> {c.document_name} (Page {c.page_number}, Score: {c.percentage_score})")
    assert docx_path.name in cited_docs, "Should cite the DOCX document!"

    # 3. Test Delete Document
    print(f"\n3. Deleting document: '{docx_path.name}'...")
    deleted_chunks = vs.delete_document(docx_path.name)
    print(f"Purged {deleted_chunks} chunks.")

    post_delete_stats = vs.get_collection_stats()
    print(f"Post-Delete State: {post_delete_stats['total_documents']} documents, {post_delete_stats['total_chunks']} chunks.")
    assert not any(d["name"] == docx_path.name for d in post_delete_stats["documents"]), "DOCX should NOT be in vector store after deletion!"

    # 4. Query again after deletion to confirm it is not retrieved
    print("\n4. Querying RAG again after deletion: 'What are the mess timings?'")
    rag_res_after = chain.run("What are the mess timings?")
    cited_docs_after = [c.document_name for c in rag_res_after.citations]
    print("Citations after deletion:", cited_docs_after)
    assert docx_path.name not in cited_docs_after, "Deleted DOCX must NOT appear in citations!"

    print("\n>>> ALL DOCX INDEXING & DELETION TESTS PASSED! <<<")


if __name__ == "__main__":
    test_docx_and_delete_flow()

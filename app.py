"""
College Document Q&A LLM — Production RAG System with Exact Document & Page Citations.
Built with Python, Streamlit, LangChain-compatible modular design, Chroma/VectorStore, and Multi-LLM support.
"""

import os
import sys
from pathlib import Path
import streamlit as st

# Setup Path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import config
from core.document_loader import DocumentLoader
from core.chunker import RecursiveCharacterChunker
from core.vector_store import CollegeVectorStore
from core.retriever import CollegeRetriever
from core.llm_engine import get_llm_provider, check_ollama_status
from core.rag_chain import CollegeRAGChain

# Page Configuration
st.set_page_config(
    page_title="College Document Q&A — RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
css_path = BASE_DIR / "static" / "styles.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Initialize Session State
if "vector_store" not in st.session_state:
    st.session_state.vector_store = CollegeVectorStore(config.VECTOR_STORE_DIR)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "auto_question" not in st.session_state:
    st.session_state.auto_question = ""


# Auto-index standard documents on first startup if vector store is empty
stats = st.session_state.vector_store.get_collection_stats()
if stats["total_documents"] == 0:
    loader = DocumentLoader()
    sample_files = list(config.SAMPLE_DOCS_DIR.glob("*.pdf"))
    if sample_files:
        docs = []
        for p in sample_files:
            docs.extend(loader.load_pdf(str(p), p.name))
        chunker = RecursiveCharacterChunker(
            chunk_size=config.DEFAULT_CHUNK_SIZE,
            chunk_overlap=config.DEFAULT_CHUNK_OVERLAP
        )
        chunks = chunker.chunk_documents(docs)
        st.session_state.vector_store.add_documents(chunks)
        stats = st.session_state.vector_store.get_collection_stats()


# ==========================================
# SIDEBAR CONFIGURATION
# ==========================================
with st.sidebar:
    st.markdown("### ⚙️ RAG Engine Settings")
    st.markdown("Configure inference providers, models, and retrieval thresholds.")

    # 1. LLM Provider Selector
    provider_names = list(config.LLM_PROVIDERS.keys())
    default_idx = 3 if "Built-in Local Synthesizer" in provider_names else 0
    if "llm_provider_choice" in st.session_state and st.session_state["llm_provider_choice"] in provider_names:
        default_idx = provider_names.index(st.session_state["llm_provider_choice"])

    selected_provider = st.selectbox(
        "🧠 LLM Provider",
        provider_names,
        index=default_idx,
        key="llm_provider_choice",
        help="Select which AI model handles grounded synthesis."
    )

    provider_info = config.LLM_PROVIDERS[selected_provider]
    selected_model = st.selectbox(
        "🤖 Model",
        provider_info["models"],
        index=0
    )
    st.caption(f"ℹ️ {provider_info['description']}")

    # API Key Input if required
    api_key = None
    ollama_url = "http://localhost:11434"

    if selected_provider == "Groq":
        env_groq = os.environ.get("GROQ_API_KEY", "")
        api_key = st.text_input(
            "🔑 Groq API Key",
            value=env_groq,
            type="password",
            placeholder="gsk_...",
            help="Free key available at https://console.groq.com/keys"
        )
        if not api_key:
            st.warning("⚠️ Enter Groq Key or switch to 'Built-in Local Synthesizer' for zero-key instant use.")
    elif selected_provider == "Google Gemini":
        env_gemini = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        api_key = st.text_input(
            "🔑 Gemini API Key",
            value=env_gemini,
            type="password",
            placeholder="AIza...",
            help="Free key available at https://aistudio.google.com/app/apikey"
        )
        if not api_key:
            st.warning("⚠️ Enter Gemini Key or switch to 'Built-in Local Synthesizer' for zero-key instant use.")
    elif selected_provider == "Ollama (Local)":
        ollama_url = st.text_input("🌐 Ollama Endpoint", value="http://localhost:11434")
        is_online, installed_models = check_ollama_status(ollama_url)
        if is_online:
            st.success("🟢 Ollama Daemon Connected!")
            if installed_models:
                st.caption(f"Installed models: {', '.join(installed_models)}")
        else:
            st.error("🔴 Ollama service is not reachable at http://localhost:11434")
            st.markdown(
                """
                > **Why is this?** Ollama runs as a local background daemon on your machine.
                > If you haven't started Ollama or installed it yet:
                """
            )
            if st.button("⚡ Switch to Built-in Synthesizer (Instant)", key="btn_quick_switch_builtin", use_container_width=True):
                st.session_state["llm_provider_choice"] = "Built-in Local Synthesizer"
                st.rerun()

    st.markdown("---")
    st.markdown("### 🎛️ Retrieval Hyperparameters")
    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=8, value=config.DEFAULT_TOP_K)
    score_threshold = st.slider("Similarity Threshold", min_value=0.0, max_value=0.4, value=0.04, step=0.02)
    temperature = st.slider("Synthesis Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)

    st.markdown("---")
    st.markdown("### 📊 Vector Store Overview")
    current_stats = st.session_state.vector_store.get_collection_stats()
    st.metric("Indexed Documents", f"{current_stats['total_documents']} files")
    st.metric("Total Text Chunks", f"{current_stats['total_chunks']} chunks")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔄 Reload Samples", use_container_width=True):
            loader = DocumentLoader()
            docs = []
            for p in config.SAMPLE_DOCS_DIR.glob("*.pdf"):
                docs.extend(loader.load_pdf(str(p), p.name))
            chunker = RecursiveCharacterChunker(chunk_size=config.DEFAULT_CHUNK_SIZE, chunk_overlap=config.DEFAULT_CHUNK_OVERLAP)
            chunks = chunker.chunk_documents(docs)
            st.session_state.vector_store.clear_all()
            st.session_state.vector_store.add_documents(chunks)
            st.success("Reloaded!")
            st.rerun()
    with col_btn2:
        if st.button("🗑️ Clear Index", use_container_width=True):
            st.session_state.vector_store.clear_all()
            st.warning("Cleared!")
            st.rerun()


# ==========================================
# MAIN HEADER
# ==========================================
st.markdown(
    f"""
    <div class="rag-header">
        <h1 class="rag-title">
            <span>📚</span> College Document Q&A LLM — RAG
        </h1>
        <div class="rag-subtitle">
            Enterprise Retrieval-Augmented Generation system. Answers questions strictly from verified college regulations,
            syllabi, and handbooks with <b>exact document and page citations</b>.
        </div>
        <div class="status-pill-container">
            <div class="status-pill">
                <span class="status-dot dot-green"></span>
                <span>Vector Database: <b>{current_stats['total_documents']} Documents ({current_stats['total_chunks']} Chunks)</b></span>
            </div>
            <div class="status-pill">
                <span class="status-dot dot-purple"></span>
                <span>Active Model: <b>{selected_provider} ({selected_model})</b></span>
            </div>
            <div class="status-pill">
                <span class="status-dot dot-blue"></span>
                <span>Citation Mode: <b>Strict Document & Page Grounding</b></span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# QUICK SAMPLE PROMPT CHIPS
# ==========================================
st.markdown('<div class="chip-label">⚡ Quick Sample Questions (Click to Ask Immediately):</div>', unsafe_allow_html=True)
chip_cols = st.columns(3)
with chip_cols[0]:
    if st.button("📌 Minimum Attendance Requirement?", key="chip1", use_container_width=True):
        st.session_state.auto_question = "What is the minimum attendance requirement?"
    if st.button("🏥 Medical Attendance Condonation & Fee?", key="chip2", use_container_width=True):
        st.session_state.auto_question = "Can attendance shortage be condoned on medical grounds and what is the fee?"
with chip_cols[1]:
    if st.button("📝 Exam Passing Criteria & SEE Marks?", key="chip3", use_container_width=True):
        st.session_state.auto_question = "What is the passing criteria for exams and how many marks are needed in SEE?"
    if st.button("💼 Minimum CGPA for Placements?", key="chip4", use_container_width=True):
        st.session_state.auto_question = "What is the minimum CGPA required to sit for campus placement drives?"
with chip_cols[2]:
    if st.button("💻 MSc Data Science Sem 1 Subjects?", key="chip5", use_container_width=True):
        st.session_state.auto_question = "What are the core subjects and laboratory courses in MSc Data Science Semester 1?"
    if st.button("📖 Central Library Hours & Book Limit?", key="chip6", use_container_width=True):
        st.session_state.auto_question = "What are the Central Library operating hours and book borrowing limits?"

st.write("")


# ==========================================
# TABS INTERFACE
# ==========================================
tab_chat, tab_docs, tab_retriever, tab_arch = st.tabs([
    "💬 AI Document Q&A",
    "📁 Document Hub & Uploader",
    "🔍 Vector Retrieval Playground",
    "🏛️ RAG Architecture & Specs"
])


# ------------------------------------------
# TAB 1: CHAT & EXACT CITATION EXPLORER
# ------------------------------------------
with tab_chat:
    st.markdown("### 💬 Ask Questions from College Documents")
    st.caption("The RAG system retrieves the most relevant clauses, synthesizes the answer, and cites the exact document & page.")

    # Display Chat History
    for chat_idx, chat in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.markdown(f"**{chat['question']}**")

        with st.chat_message("assistant"):
            st.markdown(chat["answer"])

            # Verified Citations Container
            if chat.get("citations"):
                st.markdown("#### 📚 Verified Document Sources & Exact Page Citations")
                cit_cols = st.columns(min(len(chat["citations"]), 3))
                for c_idx, cit in enumerate(chat["citations"]):
                    target_col = cit_cols[c_idx % len(cit_cols)]
                    with target_col:
                        st.markdown(
                            f"""
                            <div class="citation-card">
                                <div class="citation-header">
                                    <span class="citation-badge">📄 {cit['document_name']}</span>
                                    <span class="page-badge">Page {cit['page_number']} of {cit['total_pages']}</span>
                                </div>
                                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                                    <span style="font-size:11px; color:#94a3b8;"><b>Relevance Match:</b></span>
                                    <span class="score-badge">{cit['percentage_score']}</span>
                                </div>
                                <div class="citation-text">
                                    "{cit['text'][:220]}..."
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                with st.expander("🔎 View Full Retrieved Text Passages & Section Headers"):
                    for c_idx, cit in enumerate(chat["citations"], 1):
                        st.markdown(f"**Passage {c_idx} — {cit['document_name']} (Page {cit['page_number']})** — Score: `{cit['percentage_score']}`")
                        st.code(cit["text"], language="text")

    # Handle incoming query (from input or quick chips)
    query_input = st.chat_input("Ask any question regarding attendance, syllabus, exams, placements, or campus rules...")
    final_query = st.session_state.auto_question or query_input

    if final_query:
        # Reset auto_question
        st.session_state.auto_question = ""

        # Display user query
        with st.chat_message("user"):
            st.markdown(f"**{final_query}**")

        # Execute RAG Chain
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching vector database and synthesizing grounded answer..."):
                try:
                    # Initialize LLM Provider
                    llm = get_llm_provider(
                        provider_name=selected_provider,
                        model_name=selected_model,
                        api_key=api_key,
                        base_url=ollama_url if selected_provider == "Ollama (Local)" else None
                    )
                    retriever = CollegeRetriever(st.session_state.vector_store)
                    chain = CollegeRAGChain(retriever, llm, model_name=f"{selected_provider} ({selected_model})")

                    rag_res = chain.run(
                        query=final_query,
                        top_k=top_k,
                        score_threshold=score_threshold,
                        temperature=temperature
                    )

                    st.markdown(rag_res.answer)

                    # Display Citations
                    if rag_res.citations:
                        st.markdown("#### 📚 Verified Document Sources & Exact Page Citations")
                        cit_cols = st.columns(min(len(rag_res.citations), 3))
                        for c_idx, cit in enumerate(rag_res.citations):
                            target_col = cit_cols[c_idx % len(cit_cols)]
                            with target_col:
                                st.markdown(
                                    f"""
                                    <div class="citation-card">
                                        <div class="citation-header">
                                            <span class="citation-badge">📄 {cit.document_name}</span>
                                            <span class="page-badge">Page {cit.page_number} of {cit.total_pages}</span>
                                        </div>
                                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                                            <span style="font-size:11px; color:#94a3b8;"><b>Relevance Match:</b></span>
                                            <span class="score-badge">{cit.percentage_score}</span>
                                        </div>
                                        <div class="citation-text">
                                            "{cit.text[:220]}..."
                                        </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )

                        with st.expander("🔎 View Full Retrieved Text Passages & Section Headers"):
                            for c_idx, cit in enumerate(rag_res.citations, 1):
                                st.markdown(f"**Passage {c_idx} — {cit.document_name} (Page {cit.page_number})** — Score: `{cit.percentage_score}`")
                                st.code(cit.text, language="text")

                    # Save to chat history
                    st.session_state.chat_history.append({
                        "question": final_query,
                        "answer": rag_res.answer,
                        "citations": [c.to_dict() for c in rag_res.citations]
                    })

                except ConnectionError as ce:
                    st.error(f"❌ Connection Error: {str(ce)}")
                    st.markdown(
                        """
                        > **Why is this happening?**
                        > **Ollama (Local)** requires the Ollama desktop application or background daemon to be running on your machine at `http://localhost:11434`.
                        >
                        > **How to resolve:**
                        > 1. **Immediate Solution (0 setup):** Switch the **🧠 LLM Provider** dropdown in the sidebar to **'Built-in Local Synthesizer'**. It works 100% offline with zero external software and provides exact citations!
                        > 2. **Or start Ollama:** Install Ollama from [ollama.com](https://ollama.com) and run `ollama run llama3` in PowerShell/Terminal.
                        """
                    )
                    if st.button("⚡ Switch to Built-in Synthesizer & Retry Immediately", key="btn_switch_after_err", use_container_width=True):
                        st.session_state["llm_provider_choice"] = "Built-in Local Synthesizer"
                        st.session_state.auto_question = final_query
                        st.rerun()

                except Exception as e:
                    st.error(f"❌ Error during RAG execution: {str(e)}")
                    if "API Key" in str(e):
                        st.info("💡 You can select 'Built-in Local Synthesizer' from the sidebar to test without any API keys!")


def delete_document_from_system(doc_name: str, clean_chat_citations: bool = True) -> int:
    """
    Completely removes a document from the RAG system:
    1. Removes all chunks & vector embeddings from the vector store.
    2. Recomputes remaining embeddings and updates disk cache.
    3. Deletes any uploaded file copy in storage/uploads/.
    4. Purges citations of the deleted document from active session chat history.
    """
    # 1. Purge from Vector Store
    purged_chunks = st.session_state.vector_store.delete_document(doc_name)

    # 2. Delete physical file if saved in uploads
    upload_file = config.UPLOAD_DIR / doc_name
    if upload_file.exists():
        try:
            upload_file.unlink()
        except Exception:
            pass

    # 3. Clean citations from session chat history
    if clean_chat_citations and "chat_history" in st.session_state:
        for chat in st.session_state.chat_history:
            if "citations" in chat and chat["citations"]:
                chat["citations"] = [
                    c for c in chat["citations"]
                    if c.get("document_name") != doc_name
                ]

    return purged_chunks


# ------------------------------------------
# TAB 2: DOCUMENT HUB & UPLOADER
# ------------------------------------------
with tab_docs:
    st.markdown("### 📁 College Document Hub")
    st.markdown("Manage uploaded PDF/DOCX documents, inspect extracted text chunks, and delete documents with their vector embeddings.")

    doc_col1, doc_col2 = st.columns([1.5, 1])

    with doc_col1:
        st.markdown("#### 📤 Upload College Documents (PDF, DOCX, TXT)")
        uploaded_files = st.file_uploader(
            "Upload college documents",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            help="Upload college handbooks, syllabi, exam schedules, or DOCX circulars."
        )

        if uploaded_files:
            if st.button("📥 Index Uploaded Documents", use_container_width=True):
                loader = DocumentLoader()
                all_new_docs = []
                for uf in uploaded_files:
                    try:
                        file_bytes = uf.getvalue()
                        # Save copy to storage/uploads
                        dest_path = config.UPLOAD_DIR / uf.name
                        with open(dest_path, "wb") as f:
                            f.write(file_bytes)

                        docs = loader.load_document(file_bytes, uf.name)
                        all_new_docs.extend(docs)
                        st.toast(f"Parsed {uf.name} ({len(docs)} pages/sections)", icon="✅")
                    except Exception as err:
                        st.error(f"Failed to parse {uf.name}: {err}")

                if all_new_docs:
                    chunker = RecursiveCharacterChunker(
                        chunk_size=config.DEFAULT_CHUNK_SIZE,
                        chunk_overlap=config.DEFAULT_CHUNK_OVERLAP
                    )
                    new_chunks = chunker.chunk_documents(all_new_docs)
                    st.session_state.vector_store.add_documents(new_chunks)
                    st.success(f"🎉 Successfully indexed {len(new_chunks)} text chunks with page tracking!")
                    st.rerun()

    with doc_col2:
        st.markdown("#### ⚡ Preloaded Standard Documents")
        st.caption("Standard official college regulatory documents bundled with the system:")
        for doc_name in config.STANDARD_DOCS:
            st.markdown(f"- 📄 `{doc_name}`")

        # Quick action to test indexing DOCX
        sample_docx_path = config.SAMPLE_DOCS_DIR / "Hostel and Mess Rules.docx"
        if sample_docx_path.exists():
            st.markdown("---")
            if st.button("📄 + Index Sample 'Hostel and Mess Rules.docx'", use_container_width=True):
                loader = DocumentLoader()
                docs = loader.load_docx(str(sample_docx_path), "Hostel and Mess Rules.docx")
                chunker = RecursiveCharacterChunker(chunk_size=config.DEFAULT_CHUNK_SIZE, chunk_overlap=config.DEFAULT_CHUNK_OVERLAP)
                chunks = chunker.chunk_documents(docs)
                st.session_state.vector_store.add_documents(chunks)
                st.success("Indexed 'Hostel and Mess Rules.docx'!")
                st.rerun()

    st.markdown("---")
    st.markdown("#### 📑 Currently Indexed Documents in Vector Store")
    doc_stats = st.session_state.vector_store.get_collection_stats()

    if doc_stats["total_documents"] == 0:
        st.info("No documents are currently indexed in the vector store. Click 'Reload Samples' in the sidebar or upload files above.")
    else:
        # Table of documents
        table_rows = []
        for d in doc_stats["documents"]:
            table_rows.append({
                "Document Name": d["name"],
                "Format": d["file_type"],
                "Total Pages": d["total_pages"],
                "Chunks Extracted": d["chunks"],
                "Character Count": f"{d['total_chars']:,} chars"
            })
        st.dataframe(table_rows, use_container_width=True)

        st.markdown("---")
        # DEDICATED DELETE DOCUMENT SECTION
        st.markdown("#### 🗑️ Delete Document & Purge Vectors")
        st.caption(
            "Deleting a document removes all its text chunks, purges its vector embeddings from the vector database, "
            "deletes the uploaded file, and cleans up active citation references."
        )

        del_col1, del_col2 = st.columns([2, 1])
        doc_names = [d["name"] for d in doc_stats["documents"]]

        with del_col1:
            selected_to_delete = st.selectbox(
                "Select document to delete:",
                doc_names,
                key="select_doc_to_delete",
                help="Choose any uploaded DOCX, PDF, or TXT file to purge from the RAG vector store."
            )
            clean_citations_flag = st.checkbox(
                "Purge citations of this document from active chat history",
                value=True,
                help="Removes any citation cards referring to this document in the current session."
            )

        with del_col2:
            st.write("")
            st.write("")
            if st.button(f"🗑️ Delete '{selected_to_delete}'", type="primary", use_container_width=True):
                purged = delete_document_from_system(selected_to_delete, clean_chat_citations=clean_citations_flag)
                st.success(f"✅ Successfully deleted **{selected_to_delete}**! Purged **{purged} chunks** and updated vector database.")
                st.rerun()

        st.markdown("---")
        # Chunk Inspector
        st.markdown("#### 🔎 Interactive Document Chunk Browser")
        selected_doc = st.selectbox("Select document to inspect its chunks:", doc_names, key="chunk_inspect_select")

        if selected_doc:
            doc_chunks = st.session_state.vector_store.get_chunks_for_doc(selected_doc)
            st.caption(f"Showing all {len(doc_chunks)} chunks extracted from `{selected_doc}`:")

            for c in doc_chunks:
                with st.expander(f"📍 Chunk #{c.metadata.get('page_chunk_index', 1)} | Page {c.metadata.get('page', 1)} | ID: `{c.metadata.get('chunk_id')}`"):
                    st.markdown(f"**Heading Hint:** `{c.metadata.get('section_hint', 'N/A')}`")
                    st.code(c.page_content, language="text")


# ------------------------------------------
# TAB 3: VECTOR RETRIEVAL PLAYGROUND
# ------------------------------------------
with tab_retriever:
    st.markdown("### 🔍 Vector Retrieval Playground & Diagnostics")
    st.markdown(
        "Directly query the vector store to inspect raw cosine similarity scores, retrieved chunk ranks, "
        "and metadata **without invoking the LLM**. Ideal for analyzing retrieval precision and chunk relevance."
    )

    test_query = st.text_input(
        "Enter test query for vector similarity inspection:",
        value="minimum attendance required for exam"
    )

    col_ret1, col_ret2 = st.columns([1, 1])
    with col_ret1:
        test_top_k = st.slider("Diagnostic Top-K Chunks", min_value=1, max_value=10, value=5)
    with col_ret2:
        test_thresh = st.slider("Diagnostic Score Threshold", min_value=0.0, max_value=0.4, value=0.01, step=0.01)

    if st.button("🚀 Execute Vector Search", use_container_width=True):
        retriever = CollegeRetriever(st.session_state.vector_store)
        results = retriever.retrieve(query=test_query, top_k=test_top_k, score_threshold=test_thresh)

        if not results:
            st.warning("No chunks matched the query with the selected threshold.")
        else:
            st.success(f"Retrieved {len(results)} relevant chunks:")
            for rank, cit in enumerate(results, 1):
                st.markdown(
                    f"""
                    <div class="citation-card" style="margin-bottom:14px;">
                        <div class="citation-header">
                            <span class="citation-badge">Rank #{rank}: 📄 {cit.document_name}</span>
                            <span class="page-badge">Page {cit.page_number} of {cit.total_pages}</span>
                        </div>
                        <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                            <span style="font-size:12px; color:#cbd5e1;">Chunk ID: <code>{cit.chunk_id}</code></span>
                            <span class="score-badge">Cosine Similarity: {cit.percentage_score}</span>
                        </div>
                        <div class="citation-text">
                            {cit.text}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


# ------------------------------------------
# TAB 4: RAG ARCHITECTURE & SYSTEM SPECS
# ------------------------------------------
with tab_arch:
    st.markdown("### 🏛️ Production RAG System Architecture")
    st.markdown("How the College Document Q&A RAG application processes and attributes queries:")

    st.markdown(
        """
        <div class="arch-container">
            <div class="arch-step">
                <div class="arch-icon">📄</div>
                <div class="arch-info">
                    <h4>1. Document Ingestion (PDF / DOCX)</h4>
                    <p>pypdf & python-docx extract raw text page-by-page, strictly attaching original file names and 1-indexed page numbers to every text container.</p>
                </div>
            </div>
            <div class="arch-step">
                <div class="arch-icon">✂️</div>
                <div class="arch-info">
                    <h4>2. Recursive Semantic Chunking</h4>
                    <p>Splits long academic texts into 650-character chunks with 100-character overlap using hierarchy delimiters (<code>["\\n\\n", "\\n", ". ", " "]</code>). Metadata inherits exact document name, page number, and chunk ID.</p>
                </div>
            </div>
            <div class="arch-step">
                <div class="arch-icon">🧬</div>
                <div class="arch-info">
                    <h4>3. Vector Embeddings Generation</h4>
                    <p>Converts text chunks into dense mathematical vector representations. Supports sublinear N-gram TF-IDF (instant offline), Chroma ONNX MiniLM, Google text-embedding-004, or Ollama nomic-embed-text.</p>
                </div>
            </div>
            <div class="arch-step">
                <div class="arch-icon">🗄️</div>
                <div class="arch-info">
                    <h4>4. Vector Database & Storage Index</h4>
                    <p>Stores normalized vectors alongside full chunk content and citation metadata with persistent local disk storage (<code>storage/vector_store/</code>).</p>
                </div>
            </div>
            <div class="arch-step">
                <div class="arch-icon">🎯</div>
                <div class="arch-info">
                    <h4>5. Vector Similarity Retriever</h4>
                    <p>Computes cosine similarity between student query and all indexed chunks, ranking and filtering top-K passages with normalized relevance scores.</p>
                </div>
            </div>
            <div class="arch-step">
                <div class="arch-icon">🧠</div>
                <div class="arch-info">
                    <h4>6. Grounded LLM Synthesis & Verification</h4>
                    <p>Feeds retrieved passages into Llama-3.3-70B, Mixtral, Qwen 2.5, Gemini 1.5/2.0 Flash, or the Local Synthesizer under strict grounding instructions to cite exact document name and page number.</p>
                </div>
            </div>
            <div class="arch-step">
                <div class="arch-icon">🏷️</div>
                <div class="arch-info">
                    <h4>7. Citation Extraction & Verification UI</h4>
                    <p>UI parses citations, verifies that cited pages match retrieved passages, and presents interactive collapsible source inspection cards.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

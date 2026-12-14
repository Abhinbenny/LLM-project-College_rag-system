# 📚 College Document Q&A LLM — Enterprise RAG System

An advanced, production-grade **Retrieval-Augmented Generation (RAG)** application designed to answer student, faculty, and administrative queries from official college documents with **exact document name and page number citations**.

---

## 🏛️ System Architecture

```text
PDF / DOCX (Handbook, Syllabus, Regulations, Policies)
     ↓
Document Loader (pypdf & python-docx with page-tracking)
     ↓
Text Chunking (Recursive character splitter with overlap & metadata)
     ↓
Embeddings (Chroma ONNX / Google text-embedding-004 / Fast TF-IDF)
     ↓
Vector Database (Persistent Vector Store with cosine similarity)
     ↓
Retriever (Score thresholding, Top-K ranking, citation packaging)
     ↓
LLM (Groq Llama-3.3-70B / Gemini 1.5/2.0 Flash / Ollama / Local Extractive)
     ↓
Answer + Exact Document & Page Citation Cards
```

---

## 🌟 Key Technical Features

1. **Exact Document & Page Level Citations**:
   - Rather than acting as a generic conversational bot, every answer cites the exact document and page (e.g. `[Attendance Rules.pdf, Page 1]`).
   - Interactive citation cards display the document name, page number, relevance match score (%), and exact retrieved text excerpts.

2. **Pre-Bundled Standard College Documents**:
   The system comes pre-loaded with 5 authentic, multi-page regulatory documents:
   - `Attendance Rules.pdf`: 75% minimum mandatory attendance, 65%-74.9% condonation norms with ₹1,500 fee, Grade 'FA' detention.
   - `MSc Data Science Syllabus.pdf`: 88-credit curriculum, Semester 1 & 2 courses (MDS-101 to MDS-205, NLP & LLMs, Big Data, MLOps), 6-month industry internship.
   - `Exam Regulations.pdf`: CIE (40%) vs SEE (60%), 40% mandatory passing in SEE (24/60) & aggregate (40/100), 10-point letter grading scale.
   - `College Handbook.pdf`: Campus code of conduct, anti-ragging toll-free helpline (1800-180-5522), library hours (8:00 AM - 10:00 PM) and book loan limits.
   - `Placement Guidelines.pdf`: 7.00 CGPA cutoff, zero active backlogs, Tier 1/2/3 categorization, institutional "One-Offer" rule.

3. **Multi-Provider LLM Gateway**:
   - **Groq Cloud**: Ultra-low latency Llama-3.3-70B-Versatile, Mixtral-8x7B, and Qwen-2.5-32B.
   - **Google Gemini**: Gemini 1.5 Flash and Gemini 2.0 Flash.
   - **Ollama (Local)**: Llama 3, Mistral, Qwen 2.5, Phi-3 running locally.
   - **Built-in Local Synthesizer**: 100% offline, zero-API-key mode for immediate out-of-the-box evaluation.

4. **Multi-Format Document Ingestion**:
   - Drag-and-drop `.pdf`, `.docx`, and `.txt` files in the Document Hub.
   - Dynamic chunk inspector to browse extracted chunks and verify metadata.

5. **Diagnostic Vector Retrieval Playground**:
   - Test vector search directly to inspect raw cosine similarity scores, ranking, and chunk distance without querying the LLM.

---

## 🚀 Quickstart Guide

### 1. Launch the Application

```bash
cd college_rag_app
streamlit run app.py
```

The application will launch in your browser at `http://localhost:8501`.

### 2. Sample Questions to Try

- *"What is the minimum attendance requirement?"*
- *"Can attendance shortage be condoned on medical grounds and what is the fee?"*
- *"What is the passing criteria for exams and how many marks are needed in SEE?"*
- *"What are the core subjects and laboratory courses in MSc Data Science Semester 1?"*
- *"What is the minimum CGPA required to sit for campus placement drives?"*
- *"What are the Central Library operating hours and book borrowing limits?"*

---

## 🛠️ Technology Stack

- **Core**: Python 3.13
- **Web UI**: Streamlit with custom dark mode glassmorphism UI
- **Document Parsers**: PyPDF, Python-Docx, ReportLab
- **Vector Search**: NumPy, Scikit-learn, ChromaDB
- **LLM Integrations**: Groq API, Google Generative AI (`google-generativeai`), Ollama REST API

"""
Configuration settings for the College Document Q&A RAG System.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DOCS_DIR = DATA_DIR / "sample_documents"
STORAGE_DIR = BASE_DIR / "storage"
VECTOR_STORE_DIR = STORAGE_DIR / "vector_store"
UPLOAD_DIR = STORAGE_DIR / "uploads"

# Ensure directories exist
for d in [DATA_DIR, SAMPLE_DOCS_DIR, STORAGE_DIR, VECTOR_STORE_DIR, UPLOAD_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Default RAG Parameters
DEFAULT_CHUNK_SIZE = 650
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 4
DEFAULT_SCORE_THRESHOLD = 0.15

# Supported Models
LLM_PROVIDERS = {
    "Groq": {
        "models": ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "qwen-2.5-32b"],
        "default": "llama-3.3-70b-versatile",
        "env_var": "GROQ_API_KEY",
        "description": "Ultra-fast inference with Llama 3.3 70B & Mixtral (Free API at console.groq.com)"
    },
    "Google Gemini": {
        "models": ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        "default": "gemini-3.8-flash",
        "env_var": "GEMINI_API_KEY",
        "description": "Google's state-of-the-art multimodal Flash models (Free tier at aistudio.google.com)"
    },
    "Ollama (Local)": {
        "models": ["llama3", "mistral", "qwen2.5", "phi3"],
        "default": "llama3",
        "endpoint": "http://localhost:11434",
        "description": "100% Local privacy-first LLMs running via Ollama daemon"
    },
    "Built-in Local Synthesizer": {
        "models": ["Grounded-Extractive-Synthesizer"],
        "default": "Grounded-Extractive-Synthesizer",
        "description": "Offline heuristic extractive RAG synthesizer (Works immediately with 0 API keys!)"
    }
}

# Embedding Engines
EMBEDDING_ENGINES = [
    "Hybrid / TF-IDF Vectorizer (Fast & Offline)",
    "Chroma ONNX MiniLM-L6-v2 (Local Neural)",
    "Google Generative AI Embeddings (Cloud)",
    "Ollama Embeddings (Local)"
]

# Sample College Documents List
STANDARD_DOCS = [
    "Attendance Rules.pdf",
    "MSc Data Science Syllabus.pdf",
    "Exam Regulations.pdf",
    "College Handbook.pdf",
    "Placement Guidelines.pdf"
]

# Preset Quick-Prompt Questions
SAMPLE_QUESTIONS = [
    "What is the minimum attendance requirement?",
    "Can attendance shortage be condoned on medical grounds and what is the fee?",
    "What is the passing criteria for exams and how many marks are needed in SEE?",
    "What are the core subjects and laboratory courses in MSc Data Science Semester 1?",
    "What is the minimum CGPA required to sit for campus placement drives?",
    "What are the Central Library operating hours and book borrowing limits?"
]

"""
Embedding engines for vector representations.
Supports:
1. Fast Hybrid TF-IDF / Sublinear N-gram Vectorizer (100% Offline, Instant)
2. Google Generative AI Embeddings (Cloud, models/text-embedding-004)
3. Ollama Embeddings (Local, nomic-embed-text)
"""

import math
import re
from typing import List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class BaseEmbeddingEngine:
    """Base interface for embedding models."""
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError


class FastTFIDFEmbeddingEngine(BaseEmbeddingEngine):
    """
    Sublinear TF-IDF + Character & Word N-gram Embedder.
    - Zero network dependencies, works 100% offline instantly.
    - Excellent for exact term matches in policy documents (e.g. '75%', '₹1,500', 'MDS-203', '7.00 CGPA').
    """
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
            token_pattern=r'(?u)\b\w+\b|[₹%]',
            stop_words='english',
            max_features=4096
        )
        self.is_fitted = False
        self._corpus: List[str] = []

    def fit(self, texts: List[str]):
        if not texts:
            return
        self._corpus = texts
        self.vectorizer.fit(texts)
        self.is_fitted = True

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not self.is_fitted:
            self.fit(texts)
        matrix = self.vectorizer.transform(texts).toarray()
        # L2 normalize
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        norm_matrix = matrix / norms
        return norm_matrix.tolist()

    def embed_query(self, text: str) -> List[float]:
        if not self.is_fitted:
            # If query arrives before any docs fitted, return dummy vector
            return [0.0] * 128
        vec = self.vectorizer.transform([text]).toarray()[0]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()


class GoogleGeminiEmbeddingEngine(BaseEmbeddingEngine):
    """Embeddings via Google Generative AI (models/text-embedding-004)."""
    def __init__(self, api_key: str):
        self.api_key = api_key
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self._client = genai
        except Exception as e:
            self._client = None
            raise RuntimeError(f"Failed to initialize Google Generative AI: {e}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        for t in texts:
            res = self._client.embed_content(
                model="models/text-embedding-004",
                content=t,
                task_type="retrieval_document"
            )
            embeddings.append(res["embedding"])
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        res = self._client.embed_content(
            model="models/text-embedding-004",
            content=text,
            task_type="retrieval_query"
        )
        return res["embedding"]


class OllamaEmbeddingEngine(BaseEmbeddingEngine):
    """Embeddings via local Ollama instance (default: nomic-embed-text)."""
    def __init__(self, model_name: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        import requests
        embeddings = []
        for t in texts:
            resp = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model_name, "prompt": t},
                timeout=10
            )
            resp.raise_for_status()
            embeddings.append(resp.json().get("embedding", []))
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        import requests
        resp = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model_name, "prompt": text},
            timeout=10
        )
        resp.raise_for_status()
        return resp.json().get("embedding", [])


def get_embedding_engine(engine_name: str, api_key: Optional[str] = None, base_url: Optional[str] = None) -> BaseEmbeddingEngine:
    """Factory function for embedding engines."""
    if "Google" in engine_name and api_key:
        return GoogleGeminiEmbeddingEngine(api_key=api_key)
    elif "Ollama" in engine_name:
        return OllamaEmbeddingEngine(base_url=base_url or "http://localhost:11434")
    else:
        # Default high-performance instant offline engine
        return FastTFIDFEmbeddingEngine()

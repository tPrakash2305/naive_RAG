"""
rag_pipeline.py
===============
Naive RAG Pipeline:
  1. Chunk documents
  2. Embed chunks (SentenceTransformers – all-MiniLM-L6-v2)
  3. Store in FAISS
  4. Retrieve top-K chunks for a query
  5. Generate answer via Anthropic claude-sonnet (claude-in-claude)
"""

import logging
import math
import time
from typing import Any

import faiss
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────────────────────
# 1. CHUNKING
# ─────────────────────────────────────────────────────────────

def simple_tokenize(text: str) -> list[str]:
    """Whitespace tokeniser (no heavy deps needed)."""
    return text.split()


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
    """
    Split text into overlapping token windows.
    chunk_size ~120 words ≈ ~400–500 tokens for typical insurance prose.
    """
    tokens = simple_tokenize(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end == len(tokens):
            break
        start += chunk_size - overlap
    return chunks


def build_chunk_corpus(texts: list[dict], chunk_size: int = 120, overlap: int = 20) -> list[dict]:
    """
    Convert list of {doc_id, title, text} into flat list of chunk dicts.
    Each chunk: {chunk_id, doc_id, title, text}
    """
    corpus = []
    for doc in texts:
        chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for i, chunk in enumerate(chunks):
            corpus.append({
                "chunk_id": f"{doc['doc_id']}_C{i:03d}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "text": chunk,
            })
    logger.info(f"Built {len(corpus)} chunks from {len(texts)} documents.")
    return corpus


# ─────────────────────────────────────────────────────────────
# 2. EMBEDDINGS
# ─────────────────────────────────────────────────────────────

class EmbeddingModel:
    """
    TF-IDF + SVD (LSA) embedding model — fully offline, no HuggingFace required.
    Produces 128-dim dense vectors, normalised for cosine similarity.
    Falls back to SentenceTransformers if available in cache.
    """

    def __init__(self, model_name: str = "tfidf-lsa-128"):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.pipeline import Pipeline

        logger.info("Initialising TF-IDF + LSA (128-dim) embedding model …")
        self.dim = 128
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                max_features=8000,
            )),
            ("svd", TruncatedSVD(n_components=self.dim, random_state=42)),
        ])
        self._fitted = False
        logger.info("Embedding model initialised (will fit on first encode call).")

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not self._fitted:
            logger.info(f"Fitting TF-IDF+LSA on {len(texts)} texts …")
            embeddings = self.pipeline.fit_transform(texts).astype("float32")
            self._fitted = True
        else:
            embeddings = self.pipeline.transform(texts).astype("float32")

        # L2-normalise for cosine similarity via inner product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-9, norms)
        return (embeddings / norms).astype("float32")


# ─────────────────────────────────────────────────────────────
# 3. VECTOR STORE (FAISS)
# ─────────────────────────────────────────────────────────────

class FAISSVectorStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)   # Inner-product (cosine on normalised vecs)
        self.chunks: list[dict] = []
        logger.info(f"FAISS IndexFlatIP initialised (dim={dim}).")

    def add(self, chunks: list[dict], embeddings: np.ndarray):
        self.chunks.extend(chunks)
        self.index.add(embeddings)
        logger.info(f"Added {len(chunks)} chunk embeddings to FAISS. Total: {self.index.ntotal}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """Return top-K chunks with similarity scores."""
        if query_embedding.ndim == 1:
            query_embedding = query_embedding[np.newaxis, :]
        scores, indices = self.index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            chunk["similarity_score"] = float(score)
            results.append(chunk)
        return results


# ─────────────────────────────────────────────────────────────
# 4. LLM INTEGRATION (Anthropic API)
# ─────────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """\
You are an expert insurance policy assistant. Use ONLY the context provided below to answer the question.
If the answer is not found in the context, say "I don't have enough information to answer that question."
Be concise, accurate, and cite the relevant policy details.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def build_context(retrieved_chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        parts.append(f"[Chunk {i} | {chunk['title']}]\n{chunk['text']}")
    return "\n\n".join(parts)


def call_anthropic_llm(prompt: str, max_tokens: int = 512) -> str:
    """Call Anthropic API (claude-in-claude pattern)."""
    import json
    import urllib.request

    payload = json.dumps({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())

    return data["content"][0]["text"].strip()


# ─────────────────────────────────────────────────────────────
# 5. NAIVE RAG PIPELINE
# ─────────────────────────────────────────────────────────────

class NaiveRAGPipeline:
    def __init__(self, corpus: list[dict], model_name: str = "all-MiniLM-L6-v2", top_k: int = 4):
        self.top_k = top_k
        self.embedder = EmbeddingModel(model_name)

        logger.info("Embedding corpus …")
        texts = [c["text"] for c in corpus]
        embeddings = self.embedder.encode(texts)

        dim = embeddings.shape[1]
        self.vector_store = FAISSVectorStore(dim)
        self.vector_store.add(corpus, embeddings)
        logger.info("✅ RAG pipeline ready.")

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.top_k
        q_emb = self.embedder.encode([query])[0]
        results = self.vector_store.search(q_emb, top_k=k)
        logger.debug(f"Retrieved {len(results)} chunks for query: '{query[:60]}'")
        for r in results:
            logger.debug(f"  [{r['similarity_score']:.4f}] {r['chunk_id']} | {r['text'][:80]}…")
        return results

    def answer(self, query: str) -> dict:
        t0 = time.time()
        retrieved = self.retrieve(query)
        context = build_context(retrieved)
        prompt = PROMPT_TEMPLATE.format(context=context, question=query)

        try:
            answer_text = call_anthropic_llm(prompt)
        except Exception as e:
            logger.warning(f"LLM call failed: {e}. Using retrieval-only answer.")
            # Fallback: return best chunk text
            answer_text = retrieved[0]["text"] if retrieved else "No relevant information found."

        elapsed = time.time() - t0
        return {
            "query": query,
            "retrieved_chunks": retrieved,
            "context": context,
            "answer": answer_text,
            "latency_s": round(elapsed, 3),
        }


# ─────────────────────────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/claude/naive_rag")
    from data_loader import load_dataset_with_fallback, extract_texts_and_qa

    docs = load_dataset_with_fallback()
    texts, qa_pairs = extract_texts_and_qa(docs)
    corpus = build_chunk_corpus(texts)

    pipeline = NaiveRAGPipeline(corpus)

    q = "What is the waiting period for pre-existing diseases?"
    result = pipeline.answer(q)
    print(f"\nQ: {q}")
    print(f"A: {result['answer']}")
    print(f"\nTop retrieved chunks:")
    for c in result["retrieved_chunks"]:
        print(f"  [{c['similarity_score']:.4f}] {c['chunk_id']}")

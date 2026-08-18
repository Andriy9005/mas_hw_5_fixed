"""Hybrid FAISS + BM25 retrieval with RRF fusion and cross-encoder reranking."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
INDEX_DIR = Path(os.getenv("FAISS_INDEX_DIR", BASE_DIR / "faiss_index"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
SEMANTIC_K = int(os.getenv("SEMANTIC_K", "12"))
BM25_K = int(os.getenv("BM25_K", "12"))
RRF_K = int(os.getenv("RRF_K", "60"))


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


class HybridRetriever:
    def __init__(self) -> None:
        if not (INDEX_DIR / "index.faiss").exists() or not (INDEX_DIR / "index.pkl").exists():
            raise FileNotFoundError(
                f"FAISS index not found in {INDEX_DIR}. Put PDFs in data/ and run: python ingest.py"
            )
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.store = FAISS.load_local(
            str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
        )
        self.documents = list(self.store.docstore._dict.values())
        self.bm25 = BM25Okapi([_tokens(doc.page_content) for doc in self.documents])
        self.reranker = CrossEncoder(RERANKER_MODEL)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []
        top_k = max(1, min(int(top_k), 10))
        semantic_docs = self.store.similarity_search(query, k=min(SEMANTIC_K, len(self.documents)))
        bm25_scores = self.bm25.get_scores(_tokens(query))
        bm25_order = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:BM25_K]

        def key(doc: Any) -> str:
            return f"{doc.metadata.get('source','')}|{doc.metadata.get('page','')}|{doc.metadata.get('start_index','')}|{doc.page_content[:80]}"

        candidates: dict[str, Any] = {}
        rrf: dict[str, float] = {}
        for rank, doc in enumerate(semantic_docs, start=1):
            k = key(doc); candidates[k] = doc; rrf[k] = rrf.get(k, 0.0) + 1.0 / (RRF_K + rank)
        for rank, idx in enumerate(bm25_order, start=1):
            doc = self.documents[idx]; k = key(doc); candidates[k] = doc; rrf[k] = rrf.get(k, 0.0) + 1.0 / (RRF_K + rank)

        fused = sorted(candidates, key=lambda k: rrf[k], reverse=True)[: max(top_k * 3, 10)]
        pairs = [[query, candidates[k].page_content] for k in fused]
        rerank_scores = self.reranker.predict(pairs).tolist() if pairs else []
        ranked = sorted(zip(fused, rerank_scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {
                "text": candidates[k].page_content,
                "source": candidates[k].metadata.get("source") or candidates[k].metadata.get("filename"),
                "page": candidates[k].metadata.get("page"),
                "chunk": candidates[k].metadata.get("chunk"),
                "rrf_score": round(rrf[k], 6),
                "rerank_score": round(float(score), 6),
            }
            for k, score in ranked
        ]

_retriever: HybridRetriever | None = None

def search_knowledge(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever.search(query, top_k=top_k)

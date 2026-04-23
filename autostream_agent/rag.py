from __future__ import annotations

import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from .llm import build_embeddings


def load_kb_markdown(kb_path: Path) -> List[Document]:
    text = kb_path.read_text(encoding="utf-8")
    return [Document(page_content=text, metadata={"source": str(kb_path)})]


class KeywordOverlapRetriever(BaseRetriever):
    """Tiny local retriever (no extra deps) used as a fallback."""

    docs: List[Document]
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        q_tokens = {t for t in (query or "").lower().replace("/", " ").split() if len(t) > 2}
        if not q_tokens:
            return self.docs[: self.k]

        scored = []
        for d in self.docs:
            d_tokens = {t for t in d.page_content.lower().replace("/", " ").split() if len(t) > 2}
            score = len(q_tokens.intersection(d_tokens))
            scored.append((score, d))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = [d for score, d in scored if score > 0][: self.k]
        return top or self.docs[: self.k]


def build_retriever(kb_path: Path):
    docs = load_kb_markdown(kb_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    # Prefer embeddings-based retrieval; if the embedding API/model isn't available,
    # fall back to local keyword overlap (still "RAG", still local KB, no extra installs).
    try:
        embeddings = build_embeddings()
        vs = FAISS.from_documents(chunks, embeddings)
        return vs.as_retriever(search_kwargs={"k": 4})
    except Exception:
        return KeywordOverlapRetriever(docs=chunks, k=4)


from typing import List, Dict, Optional, Any
import os
import json
import logging

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, persist_path: Optional[str] = None):
        self.persist_path = persist_path
        self.docs: List[Dict[str, Any]] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None
        if persist_path and os.path.exists(persist_path):
            try:
                self.load(persist_path)
                logger.info(f"Loaded vectorstore from {persist_path}")
            except Exception as e:
                logger.error(f"Failed loading vectorstore: {e}")

    def add_document(
        self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None
    ):
        metadata = metadata or {}
        self.docs = [d for d in self.docs if d["id"] != doc_id]
        self.docs.append({"id": doc_id, "text": text, "meta": metadata})
        self._rebuild_index()

    def delete_document(self, doc_id: str) -> bool:
        before = len(self.docs)
        self.docs = [d for d in self.docs if d["id"] != doc_id]
        changed = len(self.docs) != before
        if changed:
            self._rebuild_index()
        return changed

    def list_documents(self) -> List[Dict[str, Any]]:
        return list(self.docs)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.docs:
            return []
        if self._vectorizer is None or self._matrix is None:
            self._rebuild_index()
        qv = self._vectorizer.transform([query])
        sims = cosine_similarity(qv, self._matrix)[0]
        idxs = sims.argsort()[::-1][:top_k]
        results = []
        for i in idxs:
            results.append(
                {
                    "id": self.docs[i]["id"],
                    "text": self.docs[i]["text"],
                    "meta": self.docs[i].get("meta", {}),
                    "score": float(sims[i]),
                }
            )
        return results

    def _rebuild_index(self):
        texts = [d["text"] for d in self.docs]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(texts) if texts else None

        if self.persist_path:
            try:
                self.save(self.persist_path)
            except Exception:
                logger.exception("Failed to persist vectorstore")

    def save(self, path: str):
        base = os.path.splitext(path)[0]
        docs_path = f"{base}.docs.json"
        vec_path = f"{base}.vec.joblib"
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(self.docs, f, ensure_ascii=False, indent=2)
        joblib.dump({"vectorizer": self._vectorizer, "matrix": self._matrix}, vec_path)

    def load(self, path: str):
        base = os.path.splitext(path)[0]
        docs_path = f"{base}.docs.json"
        vec_path = f"{base}.vec.joblib"
        with open(docs_path, "r", encoding="utf-8") as f:
            self.docs = json.load(f)
        data = joblib.load(vec_path)
        self._vectorizer = data.get("vectorizer")
        self._matrix = data.get("matrix")


_default_store: Optional[VectorStore] = None


def get_default_store(persist_path: Optional[str] = None) -> VectorStore:
    global _default_store
    if _default_store is None:
        _default_store = VectorStore(persist_path=persist_path)
    return _default_store

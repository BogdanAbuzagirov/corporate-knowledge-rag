import re
from rank_bm25 import BM25Okapi
from app.embeddings import Embedder
from app.vector_store import VectorStore

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

def reciprocal_rank_fusion(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    scores, docs = {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = doc.get("id") or (doc.get("metadata", {}).get("source"), doc.get("text"))
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            docs[key] = doc
    return [dict(docs[key], fusion_score=score) for key, score in
            sorted(scores.items(), key=lambda item: item[1], reverse=True)]

class HybridRetriever:
    def __init__(self):
        self.embedder = Embedder()
        self.store = None
        self.documents: list[dict] = []
        self.bm25 = None

    def initialize_store(self):
        sample = self.embedder.embed(["dimension probe"])[0]
        if self.store is None:
            self.store = VectorStore(len(sample))

    def add(self, texts: list[str], metadatas: list[dict]):
        vectors = self.embedder.embed(texts)
        self.initialize_store()
        self.store.upsert(texts, vectors, metadatas)
        for text, metadata in zip(texts, metadatas):
            self.documents.append({"text": text, "metadata": metadata})
        corpus = [tokenize(d["text"]) for d in self.documents]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        self.initialize_store()
        dense = self.store.search(self.embedder.embed([query])[0], limit=max(top_k * 3, 10))
        lexical = []
        if self.bm25 and self.documents:
            scores = self.bm25.get_scores(tokenize(query))
            order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            lexical = [self.documents[i] for i in order[:max(top_k * 3, 10)] if scores[i] > 0]
        return reciprocal_rank_fusion([lexical, dense])[:top_k]

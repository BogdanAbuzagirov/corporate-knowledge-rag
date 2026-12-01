from uuid import uuid4
from qdrant_client import QdrantClient, models
from app.config import settings

class VectorStore:
    def __init__(self, vector_size: int):
        self.client = QdrantClient(url=settings.qdrant_url)
        self.vector_size = vector_size
        self.ensure_collection()

    def ensure_collection(self):
        if not self.client.collection_exists(settings.collection):
            self.client.create_collection(
                collection_name=settings.collection,
                vectors_config=models.VectorParams(size=self.vector_size, distance=models.Distance.COSINE),
            )

    def upsert(self, texts: list[str], vectors: list[list[float]], metadatas: list[dict]):
        points = [
            models.PointStruct(id=str(uuid4()), vector=v, payload={"text": t, **m})
            for t, v, m in zip(texts, vectors, metadatas)
        ]
        if points:
            self.client.upsert(collection_name=settings.collection, points=points)

    def search(self, vector: list[float], limit: int = 5):
        result = self.client.query_points(
            collection_name=settings.collection, query=vector, limit=limit, with_payload=True
        )
        return [
            {"text": p.payload.get("text", ""), "metadata": p.payload, "score": float(p.score)}
            for p in result.points
        ]

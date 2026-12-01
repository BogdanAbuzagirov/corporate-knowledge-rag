import ollama
from app.config import settings

class Embedder:
    def __init__(self):
        self.client = ollama.Client(host=settings.ollama_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embed(model=settings.embedding_model, input=texts)
        return response["embeddings"]

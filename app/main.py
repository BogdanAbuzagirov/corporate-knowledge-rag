from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.retrieval import HybridRetriever
from app.generation import Generator
from app.ingest import ingest_path

app = FastAPI(title="Corporate Knowledge RAG", version="1.0.0")
retriever = HybridRetriever()
generator = Generator()

class IngestRequest(BaseModel):
    path: str = "data"

class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)

class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ingest")
def ingest(request: IngestRequest):
    path = Path(request.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Path not found")
    try:
        count = ingest_path(str(path), retriever)
        return {"indexed_chunks": count}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/search")
def search(request: SearchRequest):
    try:
        return {"results": retriever.search(request.query, request.top_k)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Search unavailable: {exc}")

@app.post("/ask")
def ask(request: AskRequest):
    try:
        docs = retriever.search(request.question, request.top_k)
        answer = generator.answer(request.question, docs)
        return {"answer": answer, "sources": [d.get("metadata", {}) for d in docs]}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG pipeline unavailable: {exc}")

from pathlib import Path
from app.readers import iter_documents
from app.chunking import split_text
from app.retrieval import HybridRetriever
from app.config import settings

def ingest_path(path: str, retriever: HybridRetriever) -> int:
    texts, metadata = [], []
    for file_path, content in iter_documents(path):
        for chunk in split_text(content, settings.chunk_size, settings.chunk_overlap):
            texts.append(chunk.text)
            metadata.append({"source": str(file_path), "chunk_index": chunk.index})
    if texts:
        retriever.add(texts, metadata)
    return len(texts)

from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    index: int

def split_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[Chunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start, idx = [], 0, 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Prefer a nearby word boundary without producing tiny chunks.
        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(piece, idx))
            idx += 1
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

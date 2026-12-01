from pathlib import Path
from pypdf import PdfReader
from docx import Document

SUPPORTED = {".txt", ".md", ".pdf", ".docx"}

def read_file(path: str | Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raise ValueError(f"Unsupported file type: {suffix}")

def iter_documents(path: str | Path):
    path = Path(path)
    candidates = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for item in candidates:
        if item.suffix.lower() in SUPPORTED:
            yield item, read_file(item)

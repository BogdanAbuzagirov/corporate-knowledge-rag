from app.chunking import split_text

def test_empty_text():
    assert split_text("   ") == []

def test_chunks_cover_text():
    text = "слово " * 400
    chunks = split_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(c.text for c in chunks)

def test_invalid_overlap():
    import pytest
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, overlap=10)

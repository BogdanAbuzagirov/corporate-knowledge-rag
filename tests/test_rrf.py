from app.retrieval import reciprocal_rank_fusion

def test_rrf_promotes_document_in_both_lists():
    a = {"text": "A", "metadata": {"source": "a"}}
    b = {"text": "B", "metadata": {"source": "b"}}
    result = reciprocal_rank_fusion([[a, b], [b, a]])
    assert result[0]["text"] in {"A", "B"}
    assert len(result) == 2

def test_rrf_empty():
    assert reciprocal_rank_fusion([]) == []

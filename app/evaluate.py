import argparse, json
from app.retrieval import HybridRetriever
from app.ingest import ingest_path

def evaluate(retriever, dataset, k=5):
    hits, reciprocal, total_relevant, retrieved_relevant = 0, 0.0, 0, 0
    for item in dataset:
        results = retriever.search(item["query"], k)
        expected = set(item["relevant_sources"])
        ranked_sources = [r.get("metadata", {}).get("source", "") for r in results]
        found = [i for i, source in enumerate(ranked_sources, 1) if any(e in source for e in expected)]
        hits += int(bool(found) and found[0] == 1)
        reciprocal += 1.0 / found[0] if found else 0.0
        total_relevant += len(expected)
        retrieved_relevant += len(set(s for s in ranked_sources if any(e in s for e in expected)))
    n = max(len(dataset), 1)
    return {"Hit@1": hits / n, "Recall@5": retrieved_relevant / max(total_relevant, 1), "MRR@5": reciprocal / n}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/evaluation_set.json")
    parser.add_argument("--documents", default="data")
    args = parser.parse_args()
    retriever = HybridRetriever()
    ingest_path(args.documents, retriever)
    data = json.loads(open(args.dataset, encoding="utf-8").read())
    print(json.dumps(evaluate(retriever, data), ensure_ascii=False, indent=2))

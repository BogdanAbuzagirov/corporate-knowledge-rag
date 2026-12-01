# Архитектура

```text
Пользователь
    |
    v
FastAPI (/ingest, /search, /ask)
    |
    +--> Document readers --> Chunking --> Ollama embeddings
    |                                      |
    |                                      v
    |                                    Qdrant
    |
    +--> BM25 (in-memory lexical index)
    |
    v
Reciprocal Rank Fusion (RRF)
    |
    v
Контекст + вопрос --> Ollama LLM --> Ответ и источники
```

При индексации документы извлекаются из файлов, очищаются, разбиваются на фрагменты,
векторизуются и сохраняются в Qdrant. Для поиска одновременно выполняется dense-поиск
по Qdrant и лексический поиск BM25. Результаты объединяются методом Reciprocal Rank
Fusion, после чего лучшие фрагменты передаются языковой модели.

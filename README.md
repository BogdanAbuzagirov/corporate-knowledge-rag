# Corporate Knowledge RAG

Учебный проект корпоративной базы знаний на основе RAG: FastAPI, Qdrant, Ollama,
гибридный поиск (BM25 + dense retrieval) и объединение результатов через RRF.

## Возможности
- загрузка TXT, Markdown, PDF и DOCX;
- разбиение документов на фрагменты с перекрытием;
- векторизация через Ollama (`nomic-embed-text`);
- хранение векторов в Qdrant;
- гибридный поиск: BM25 + dense retrieval + Reciprocal Rank Fusion;
- генерация ответа через Ollama (`llama3.2:1b`);
- API: `/health`, `/ingest`, `/search`, `/ask`;
- простая оценка retrieval: Hit@1, Recall@5, MRR@5.

## Быстрый запуск через Docker
Требуются Docker и Docker Compose.

```bash
cp .env.example .env
docker compose up --build
```

API будет доступно на http://localhost:8000, Swagger — http://localhost:8000/docs.
Qdrant: http://localhost:6333/dashboard.

Ollama запускается отдельно на хосте. Установите Ollama и скачайте модели:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:1b
```

Если приложение работает в Docker на Linux, `OLLAMA_BASE_URL` может потребовать
значение `http://host.docker.internal:11434`; в Docker Compose уже добавлен
`host-gateway` для Linux.

## Локальный запуск без Docker

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

В `.env` задайте адрес Qdrant и Ollama, доступные с вашей машины.

## Примеры запросов

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"path":"data"}'

curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"Как оформить компенсацию расходов?","top_k":5}'

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Как оформить компенсацию расходов?","top_k":5}'
```

## Оценка качества поиска

```bash
python -m app.evaluate --dataset data/evaluation_set.json
```

Скрипт выводит Hit@1, Recall@5 и MRR@5 по указанному набору запросов.
Это не заранее заданные результаты: метрики нужно получить фактическим запуском.

## Структура

```text
app/                 исходный код сервиса
data/                демонстрационные документы и набор оценки
tests/               модульные тесты
architecture/         описание архитектуры
report.md             шаблон отчёта
```

## Ограничения учебного прототипа
- BM25-индекс строится в памяти процесса и пересоздаётся при запуске.
- Векторная коллекция Qdrant является постоянным хранилищем dense-векторов.
- Для промышленного применения потребуются аутентификация, контроль доступа
  на уровне документов, журналирование, мониторинг и защита от prompt injection.
- Ответ модели следует проверять по возвращённым источникам.

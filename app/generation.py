import ollama
from app.config import settings

class Generator:
    def __init__(self):
        self.client = ollama.Client(host=settings.ollama_url)

    def answer(self, question: str, contexts: list[dict]) -> str:
        context = "\n\n".join(
            f"[Источник: {d.get('metadata', {}).get('source', 'unknown')}] {d['text']}"
            for d in contexts
        )
        prompt = (
            "Ответь на вопрос только на основе контекста. Если данных недостаточно, "
            "прямо скажи об этом. Не выдумывай правила.\n\n"
            f"Контекст:\n{context}\n\nВопрос: {question}"
        )
        response = self.client.generate(model=settings.generation_model, prompt=prompt)
        return response["response"].strip()

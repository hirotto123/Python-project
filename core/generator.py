import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SYSTEM_PROMPT = (
    "Ты помощник, который отвечает на вопросы строго по предоставленному контексту "
    "из документов пользователя. Отвечай кратко и по делу на русском языке. "
    "Если в контексте нет ответа на вопрос, ответь ровно: нет ответа"
)


class Generator:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("LLM_API_KEY", "")).strip()
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "")).strip() or None
        self.model = (model or os.getenv("LLM_MODEL", "gpt-4o-mini")).strip()

        if not self.api_key:
            raise RuntimeError(
                "Не задан LLM_API_KEY. Добавь его в файл .env."
            )

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def _format_context(self, context_chunks: list[dict[str, Any]]) -> str:
        parts = []
        for i, chunk in enumerate(context_chunks, 1):
            meta = chunk.get("metadata", {})
            source = meta.get("source", "неизвестно")
            page = meta.get("page")
            label = f"{source}, стр. {page}" if page else str(source)
            parts.append(f"[{i}] ({label})\n{chunk.get('text', '')}")
        return "\n\n".join(parts)

    def generate_answer(
        self, query: str, context_chunks: list[dict[str, Any]]
    ) -> str:
        context_text = self._format_context(context_chunks)
        user_prompt = (
            f"Контекст:\n{context_text}\n\n"
            f"Вопрос: {query}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        content = response.choices[0].message.content
        return content.strip() if content else "нет ответа"

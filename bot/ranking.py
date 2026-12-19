"""Персональная сортировка уже отфильтрованных фрагментов для Telegram."""

import logging
import re
from contextvars import ContextVar

from bot.config import FEEDBACK_PATH
from bot.feedback import fragment_id, ratings
from core.service import BrainService

_request = ContextVar("feedback_request", default=None)


def terms(text):
    # Не отбрасываем отрицания, числа и названия предметов.
    words = re.findall(r"\w+", text.casefold().replace("ё", "е"))
    return [w for w in words if w not in {"пожалуйста", "подскажи", "скажи"}]


def rerank(chunks, question, history):
    tokens = terms(question)
    if not tokens or not chunks:
        return chunks
    adjustments = {}
    exact = {}
    for row in reversed(history):
        ids = (
            row.get("fragment_ids") if row["rating"] == "up" else row.get("penalty_ids")
        )
        if not ids:
            continue
        previous = terms(row.get("question") or "")
        if tokens == previous:
            # Отказ для того же вопроса сильнее мягкой поправки для похожего.
            # Лайк списка не отменяет явный отказ от отдельного источника.
            if row["rating"] == "down" or len(row.get("sources") or ids) == 1:
                for key in ids:
                    exact.setdefault(key, row["rating"])
        else:
            # Для близких формулировок
            # требуем общие слова и неизменные числа и отрицания.
            if not set(tokens).intersection(previous):
                continue

            def guards(words):
                return [
                    w
                    for w in words
                    if w in {"не", "без", "кроме"} or any(c.isdigit() for c in w)
                ]

            if guards(tokens) != guards(previous):
                continue
            if (
                len(set(tokens) & set(previous)) / len(set(tokens) | set(previous))
                < 0.8
            ):
                continue
        for key in ids:
            # Последняя применимая оценка важнее старых, баллы не суммируются.
            adjustments.setdefault(key, -0.035 if row["rating"] == "up" else 0.035)
    if not adjustments:
        return chunks
    # Отбор до генерации: смена порядка сама по себе не убирает
    # отклонённую запись из ответа, перечисляющего все совпадения.
    return sorted(
        (c for c in chunks if exact.get(fragment_id(c)) != "down"),
        key=lambda c: c["distance"] + adjustments.get(fragment_id(c), 0),
    )


class FeedbackService(BrainService):
    def ask_question(self, question, user_id=None, top_k=5):
        token = _request.set((question, user_id))
        try:
            return super().ask_question(question, user_id, top_k)
        finally:
            _request.reset(token)

    def filter_relevant(self, chunks):
        accepted = super().filter_relevant(chunks)
        request = _request.get()
        if (
            not request
            or not request[1]
            or not self.vectorstore.is_cosine
            or not accepted
        ):
            return accepted
        try:
            question, uid = request
            return rerank(accepted, question, ratings(FEEDBACK_PATH, uid))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            logging.getLogger(__name__).exception(
                "Не удалось применить оценки, оставляю порядок поиска"
            )
            return accepted

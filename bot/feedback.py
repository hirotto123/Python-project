import json
import logging
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class AnswerCache:
    """Последние ответы бота в памяти: нужны кнопкам «Фрагменты» и 👍/👎.
    После перезапуска бота кэш пустеет, и старые кнопки сообщают об этом."""

    def __init__(self, max_items: int = 200) -> None:
        self.max_items = max_items
        self._items: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()

    def put(self, chat_id: int, message_id: int, entry: dict[str, Any]) -> None:
        self._items[(chat_id, message_id)] = entry
        self._items.move_to_end((chat_id, message_id))
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def get(self, chat_id: int, message_id: int) -> dict[str, Any] | None:
        return self._items.get((chat_id, message_id))


def save_feedback(path: Path, rating: str, user_id: str, entry: dict[str, Any]) -> bool:
    """Дописывает оценку в jsonl. Файл локальный: по нему удобно подбирать MAX_DISTANCE."""
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "user_id": user_id,
        "rating": rating,
        "question": entry.get("question"),
        "answer": entry.get("answer"),
        "best_distance": entry.get("best_distance"),
        "sources": entry.get("sources"),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True
    except (OSError, TypeError, ValueError):
        logger.exception("Не удалось записать оценку")
        return False

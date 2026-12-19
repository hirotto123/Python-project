import hashlib
import json
import logging
from collections import Counter, OrderedDict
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
        **{
            k: entry[k]
            for k in (
                "feedback_id",
                "reason",
                "correction",
                "fragment_ids",
                "penalty_ids",
            )
            if k in entry
        },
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


def fragment_id(chunk):
    """При замене текста документа оценка не переносится на новый текст."""
    meta = chunk["metadata"]
    identity = [meta.get(k) for k in ("source", "page", "file_hash")]
    return hashlib.sha256(json.dumps([*identity, chunk["text"]]).encode()).hexdigest()


def ratings(path, user_id):
    """Последняя запись для каждого ответа включает уточнения к оценке."""
    rows = {}
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for n, line in enumerate(stream):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or str(row.get("user_id")) != user_id:
                    continue
                if row.get("rating") in ("up", "down"):
                    rows[str(row.get("feedback_id") or f"legacy-{n}")] = row
    except FileNotFoundError:
        pass
    return list(rows.values())


def stats(path, user_id):
    rows = ratings(path, user_id)
    up = sum(r["rating"] == "up" for r in rows)
    reasons = Counter(r.get("reason") for r in rows)
    return (
        f"Твои оценки: {len(rows)}\n👍 {up} · 👎 {len(rows) - up}\n"
        f"Ошибочный источник: {reasons['source']}\n"
        f"Неверный ответ: {reasons['wrong']}\n"
        f"Неполный ответ: {reasons['partial']}\n"
        f"Прислано исправлений: {sum(bool(r.get('correction')) for r in rows)}"
    )

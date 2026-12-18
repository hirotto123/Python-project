import hashlib
from typing import Any

from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

BTN_ADD_TEXT = "➕ Добавить текст"
BTN_MY_FILES = "📚 Мои файлы"
BTN_DELETE = "🗑 Удалить файл"
BTN_HELP = "ℹ️ Помощь"
BTN_CANCEL = "❌ Отмена"


def doc_hash(source: str) -> str:
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


def display_name(source: str) -> str:
    if source == "user_input":
        return "Старые заметки"
    if source.startswith("photo_"):
        return "Фото (загружено ранее)"
    return source


def _short_label(text: str, max_len: int = 28) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def get_main_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text=BTN_ADD_TEXT), KeyboardButton(text=BTN_MY_FILES)],
            [KeyboardButton(text=BTN_DELETE), KeyboardButton(text=BTN_HELP)],
        ],
        resize_keyboard=True,
    )


def get_cancel_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=BTN_CANCEL)]],
        resize_keyboard=True,
    )


def get_documents_keyboard(documents: list[dict[str, Any]]) -> InlineKeyboardMarkup:
    rows = []
    for doc in documents:
        raw_name = doc["source"]
        label = f"🗑 {_short_label(display_name(raw_name))}"
        rows.append(
            [
                InlineKeyboardButton(
                    text=label, callback_data=f"del_ask:{doc_hash(raw_name)}"
                )
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def get_confirm_delete_keyboard(target_hash: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Да, удалить", callback_data=f"del_ok:{target_hash}"
                ),
                InlineKeyboardButton(text="Отмена", callback_data="del_cancel"),
            ]
        ]
    )

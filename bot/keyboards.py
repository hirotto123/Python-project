import hashlib
from typing import Any

from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

BTN_MY_FILES = "📚 Мои файлы"
BTN_ADD_NOTE = "➕ Заметка"
BTN_HELP = "ℹ️ Помощь"
BTN_CANCEL = "❌ Отмена"

# Кнопки прошлой версии: у пользователей они ещё висят на экране до следующего /start
LEGACY_BTN_ASK = "❓ Задать вопрос"
LEGACY_BTN_ADD = "➕ Добавить текст"
LEGACY_BTN_DELETE = "🗑 Удалить файл"

COLS_IN_DELETE_ROW = 4


def doc_hash(source: str) -> str:
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


def get_main_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text=BTN_MY_FILES), KeyboardButton(text=BTN_ADD_NOTE)],
            [KeyboardButton(text=BTN_HELP)],
        ],
        resize_keyboard=True,
        input_field_placeholder="Задай вопрос или отправь файл…",
    )


def get_cancel_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=BTN_CANCEL)]],
        resize_keyboard=True,
        input_field_placeholder="Текст заметки…",
    )


def get_files_keyboard(
    page_docs: list[dict[str, Any]], start_number: int, page: int, total_pages: int
) -> InlineKeyboardMarkup:
    """Кнопки 🗑 с номерами файлов (как в тексте списка) и навигация по страницам."""
    buttons = [
        InlineKeyboardButton(
            text=f"🗑 {start_number + i}",
            callback_data=f"del_ask:{doc_hash(doc['source'])}:{page}",
        )
        for i, doc in enumerate(page_docs)
    ]
    rows = [
        buttons[i : i + COLS_IN_DELETE_ROW]
        for i in range(0, len(buttons), COLS_IN_DELETE_ROW)
    ]
    if total_pages > 1:
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton(text="◀", callback_data=f"files:{page - 1}"))
        nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav.append(InlineKeyboardButton(text="▶", callback_data=f"files:{page + 1}"))
        rows.append(nav)
    return InlineKeyboardMarkup(inline_keyboard=rows)


def get_confirm_delete_keyboard(target_hash: str, page: int = 0) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Да, удалить", callback_data=f"del_ok:{target_hash}:{page}"
                ),
                InlineKeyboardButton(text="Отмена", callback_data=f"del_cancel:{page}"),
            ]
        ]
    )


def get_answer_keyboard(with_rating: bool = True) -> InlineKeyboardMarkup:
    row = [InlineKeyboardButton(text="🔎 Фрагменты", callback_data="frag")]
    if with_rating:
        row += [
            InlineKeyboardButton(text="👍", callback_data="fb:up"),
            InlineKeyboardButton(text="👎", callback_data="fb:down"),
        ]
    return InlineKeyboardMarkup(inline_keyboard=[row])


def feedback_options(sources):
    rows = [[InlineKeyboardButton(text="🔎 Фрагменты", callback_data="frag")]]
    for i, source in enumerate(sources):
        name = source["source"]
        page = source.get("page")
        label = f"{name[:35]} · стр. {page}" if page else name[:40]
        rows.append([InlineKeyboardButton(
            text=f"Не тот источник №{i+1} · {label}", callback_data=f"reason:source:{i}"
        )])
    for key, text in [("wrong", "Ответ неверный"), ("partial", "Ответ неполный"),
                      ("correct", "✍️ Предложить свой ответ"), ("skip", "Без уточнения")]:
        rows.append([InlineKeyboardButton(text=text, callback_data=f"reason:{key}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)

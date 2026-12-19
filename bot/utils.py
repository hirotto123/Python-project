import html
import logging
from datetime import datetime
from typing import Any

from aiogram.exceptions import TelegramAPIError
from aiogram.types import InlineKeyboardMarkup, Message

from core.service import display_source

logger = logging.getLogger(__name__)

# Лимит Telegram 4096; берём с запасом, потому что экранирование HTML удлиняет текст
SAFE_LIMIT = 3500
FILES_PER_PAGE = 8

TYPE_ICONS = {
    "pdf": "📕",
    "docx": "📘",
    "txt": "📄",
    "md": "📄",
    "jpg": "🖼",
    "jpeg": "🖼",
    "png": "🖼",
    "text": "📝",
}


def esc(text: Any) -> str:
    return html.escape(str(text), quote=False)


def plural(n: int, forms: tuple[str, str, str]) -> str:
    """plural(3, ('документ', 'документа', 'документов')) -> 'документа'"""
    n10, n100 = n % 10, n % 100
    if n10 == 1 and n100 != 11:
        return forms[0]
    if 2 <= n10 <= 4 and not 12 <= n100 <= 14:
        return forms[1]
    return forms[2]


def count_documents(n: int) -> str:
    return f"{n} {plural(n, ('документ', 'документа', 'документов'))}"


def split_message(text: str, limit: int = SAFE_LIMIT) -> list[str]:
    """Режет длинный текст по переводам строк и пробелам. Режь ДО экранирования HTML."""
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = remaining.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        parts.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        parts.append(remaining)
    return parts


def pack_blocks(blocks: list[str], limit: int = SAFE_LIMIT) -> list[str]:
    """Склеивает готовые блоки (уже в HTML) в сообщения, не разрывая блок посередине."""
    messages: list[str] = []
    current = ""
    for block in blocks:
        if current and len(current) + len(block) + 2 > limit:
            messages.append(current)
            current = block
        else:
            current = f"{current}\n\n{block}" if current else block
    if current:
        messages.append(current)
    return messages


def _fmt_date(added_at: str | None) -> str | None:
    if not added_at:
        return None
    try:
        return datetime.strptime(added_at, "%Y-%m-%dT%H:%M").strftime("%d.%m")
    except ValueError:
        return None


def paginate(documents: list[dict[str, Any]], page: int) -> tuple[list[dict[str, Any]], int, int]:
    """Возвращает (документы страницы, номер страницы с учётом границ, всего страниц)."""
    total_pages = max(1, -(-len(documents) // FILES_PER_PAGE))
    page = min(max(page, 0), total_pages - 1)
    start = page * FILES_PER_PAGE
    return documents[start : start + FILES_PER_PAGE], page, total_pages


def format_files_page(documents: list[dict[str, Any]], page: int) -> str:
    if not documents:
        return (
            "В твоей базе пока нет документов.\n"
            "Пришли файл или фото либо нажми «➕ Заметка»."
        )
    page_docs, page, total_pages = paginate(documents, page)
    start_number = page * FILES_PER_PAGE + 1
    header = f"📚 <b>В базе {count_documents(len(documents))}</b>"
    if total_pages > 1:
        header += f" (страница {page + 1} из {total_pages})"
    lines = [header, ""]
    for i, doc in enumerate(page_docs, start_number):
        icon = TYPE_ICONS.get(doc.get("type", ""), "📄")
        details = []
        if doc.get("pages"):
            details.append(f"{doc['pages']} стр.")
        date = _fmt_date(doc.get("added_at"))
        if date:
            details.append(date)
        suffix = f" · {' · '.join(details)}" if details else ""
        lines.append(f"{i}. {icon} {esc(display_source(doc['source']))}{suffix}")
    lines.append("\nНажми 🗑 с номером, чтобы удалить документ.")
    return "\n".join(lines)


def format_sources_html(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return ""
    lines = ["<b>Источники:</b>"]
    for s in sources:
        line = f"• {esc(display_source(s['source']))}"
        if s.get("page"):
            line += f", стр. {s['page']}"
        if s.get("ocr"):
            line += " (скан)"
        lines.append(line)
    return "\n".join(lines)


async def safe_edit(
    message: Message, text: str, reply_markup: InlineKeyboardMarkup | None = None
) -> bool:
    """Правка сообщения, которая не падает (для прогресса: «not modified», флуд-лимит и т.п.)."""
    try:
        await message.edit_text(text, reply_markup=reply_markup)
        return True
    except TelegramAPIError as e:
        logger.debug("edit_text не удался: %s", e)
        return False


async def edit_or_answer(
    message: Message, text: str, reply_markup: InlineKeyboardMarkup | None = None
) -> Message:
    """Пробует отредактировать сообщение, если не вышло, отправляет новое."""
    try:
        result = await message.edit_text(text, reply_markup=reply_markup)
        if isinstance(result, Message):
            return result
        return message
    except TelegramAPIError:
        return await message.answer(text, reply_markup=reply_markup)

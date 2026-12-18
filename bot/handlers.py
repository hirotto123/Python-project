import asyncio
import logging
from pathlib import Path
from typing import Any
import hashlib
import time


from aiogram import Bot, F, Router
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import CallbackQuery, Message

from bot.config import UPLOADS_DIR
from bot.keyboards import (
    BTN_ADD_TEXT,
    BTN_ASK,
    BTN_CANCEL,
    BTN_DELETE,
    BTN_HELP,
    BTN_MY_FILES,
    doc_hash,
    get_cancel_keyboard,
    get_confirm_delete_keyboard,
    get_documents_keyboard,
    get_main_keyboard,
)
from core.parsers import supported_extensions
from core.service import BrainService, format_sources

logger = logging.getLogger(__name__)

TELEGRAM_MESSAGE_LIMIT = 4096
MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

router = Router()


class BotStates(StatesGroup):
    waiting_for_note = State()
    waiting_for_question = State()


def _user_id_str(message: Message) -> str:
    return str(message.from_user.id) if message.from_user else "unknown"

def _make_note_source(text: str) -> str:
    clean = " ".join(text.split())
    preview = clean[:32] + ("…" if len(clean) > 32 else "")
    suffix = hashlib.sha1(f"{time.time_ns()}:{clean}".encode("utf-8")).hexdigest()[:4]
    return f"Заметка: {preview} [{suffix}]"



def _format_size_mb(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024):.1f} МБ"


def _split_message(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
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


async def _send_long_message(message: Message, text: str) -> None:
    for chunk in _split_message(text):
        await message.answer(chunk, reply_markup=get_main_keyboard())


def _format_documents_list(
    documents: list[dict[str, Any]], delete_mode: bool = False
) -> str:
    if not documents:
        return (
            "Удалять пока нечего: в твоей базе нет документов."
            if delete_mode
            else "В твоей базе пока нет документов."
        )
    header = (
        "Выбери документ, который хочешь удалить:"
        if delete_mode
        else f"Документов в базе: {len(documents)}"
    )
    lines = [header]
    for i, doc in enumerate(documents, 1):
        lines.append(f"{i}. {doc['source']} ({doc['chunks']} чанков)")
    if not delete_mode:
        lines.append("\nНажми на кнопку под сообщением, чтобы удалить файл:")
    return "\n".join(lines)


def _help_text() -> str:
    exts = ", ".join(sorted(supported_extensions()))
    return (
        "Привет! Я твой локальный «Второй мозг».\n\n"
        "Всё управление через кнопки внизу:\n"
        "• «❓ Задать вопрос» (или просто напиши сообщение): поищу ответ в твоих документах.\n"
        "• «➕ Добавить текст»: сохранить текстовую заметку.\n"
        "• «📚 Мои файлы»: посмотреть список загруженных файлов.\n"
        "• «🗑 Удалить файл»: выбрать и удалить документ кнопкой.\n"
        "• Отправить файл или фото прямо в чат: проиндексирую его (до 20 МБ, для сканов работает OCR).\n\n"
        f"Поддерживаемые форматы: {exts}"
    )


async def _answer_question(
    message: Message,
    bot: Bot,
    question: str,
    service: BrainService,
    model_lock: asyncio.Lock,
) -> None:
    user_id = _user_id_str(message)
    await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)

    async with model_lock:
        result = await asyncio.to_thread(service.ask_question, question, user_id)

    reply = result["answer"]
    sources_text = format_sources(result.get("sources", []))
    if sources_text:
        reply = f"{reply}\n\n{sources_text}"

    await _send_long_message(message, reply)


@router.message(Command("start", "help"))
@router.message(F.text == BTN_HELP)
async def cmd_start_help(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(_help_text(), reply_markup=get_main_keyboard())


@router.message(Command("cancel"))
@router.message(F.text == BTN_CANCEL)
async def cmd_cancel(message: Message, state: FSMContext) -> None:
    current = await state.get_state()
    await state.clear()
    if current:
        await message.answer("Действие отменено.", reply_markup=get_main_keyboard())
    else:
        await message.answer("Возвращаю главное меню.", reply_markup=get_main_keyboard())


@router.message(Command("list"))
@router.message(F.text == BTN_MY_FILES)
async def cmd_list(message: Message, state: FSMContext, service: BrainService) -> None:
    await state.clear()
    user_id = _user_id_str(message)
    documents = await asyncio.to_thread(service.list_documents, user_id)
    if not documents:
        await message.answer(
            _format_documents_list(documents, delete_mode=False),
            reply_markup=get_main_keyboard(),
        )
        return

    await message.answer(
        _format_documents_list(documents, delete_mode=False),
        reply_markup=get_documents_keyboard(documents),
    )


@router.message(F.text == BTN_DELETE)
async def btn_delete_menu(
    message: Message, state: FSMContext, service: BrainService
) -> None:
    await state.clear()
    user_id = _user_id_str(message)
    documents = await asyncio.to_thread(service.list_documents, user_id)
    if not documents:
        await message.answer(
            _format_documents_list(documents, delete_mode=True),
            reply_markup=get_main_keyboard(),
        )
        return

    await message.answer(
        _format_documents_list(documents, delete_mode=True),
        reply_markup=get_documents_keyboard(documents),
    )


@router.callback_query(F.data.startswith("del_ask:"))
async def cb_delete_ask(callback: CallbackQuery, service: BrainService) -> None:
    target_hash = callback.data.split(":", 1)[1]
    user_id = str(callback.from_user.id)
    documents = await asyncio.to_thread(service.list_documents, user_id)
    target = next((d for d in documents if doc_hash(d["source"]) == target_hash), None)

    if not target:
        await callback.answer("Документ уже удалён или не найден.", show_alert=True)
        if callback.message:
            markup = get_documents_keyboard(documents) if documents else None
            await callback.message.edit_text(
                _format_documents_list(documents), reply_markup=markup
            )
        return

    await callback.answer()
    if callback.message:
        await callback.message.edit_text(
            f"Точно удалить «{target['source']}» ({target['chunks']} чанков)?",
            reply_markup=get_confirm_delete_keyboard(target_hash),
        )


@router.callback_query(F.data.startswith("del_ok:"))
async def cb_delete_confirm(callback: CallbackQuery, service: BrainService) -> None:
    target_hash = callback.data.split(":", 1)[1]
    user_id = str(callback.from_user.id)
    documents = await asyncio.to_thread(service.list_documents, user_id)
    target = next((d for d in documents if doc_hash(d["source"]) == target_hash), None)

    if not target:
        await callback.answer("Документ уже не найден.", show_alert=True)
    else:
        await asyncio.to_thread(service.delete_document, target["source"], user_id)
        await callback.answer(f"Удалён «{target['source']}»")

    updated = await asyncio.to_thread(service.list_documents, user_id)
    if callback.message:
        markup = get_documents_keyboard(updated) if updated else None
        await callback.message.edit_text(
            _format_documents_list(updated), reply_markup=markup
        )


@router.callback_query(F.data == "del_cancel")
async def cb_delete_cancel(callback: CallbackQuery, service: BrainService) -> None:
    user_id = str(callback.from_user.id)
    documents = await asyncio.to_thread(service.list_documents, user_id)
    await callback.answer("Отменено")
    if callback.message:
        markup = get_documents_keyboard(documents) if documents else None
        await callback.message.edit_text(
            _format_documents_list(documents), reply_markup=markup
        )


@router.message(Command("delete"))
async def cmd_delete(
    message: Message,
    command: CommandObject,
    state: FSMContext,
    service: BrainService,
) -> None:
    await state.clear()
    user_id = _user_id_str(message)
    if not command.args or not command.args.strip():
        documents = await asyncio.to_thread(service.list_documents, user_id)
        markup = (
            get_documents_keyboard(documents) if documents else get_main_keyboard()
        )
        await message.answer(
            _format_documents_list(documents, delete_mode=True),
            reply_markup=markup,
        )
        return

    name = command.args.strip().strip('"')
    removed = await asyncio.to_thread(service.delete_document, name, user_id)
    if removed:
        await message.answer(
            f"Удалён «{name}» ({removed} чанков).",
            reply_markup=get_main_keyboard(),
        )
    else:
        await message.answer(
            f"Документ не найден: {name}.",
            reply_markup=get_main_keyboard(),
        )


@router.message(F.text == BTN_ADD_TEXT)
async def btn_add_text(message: Message, state: FSMContext) -> None:
    await state.set_state(BotStates.waiting_for_note)
    await message.answer(
        "Пришли текст заметки, и я сохраню его в базу.\n"
        "Для выхода нажми «❌ Отмена».",
        reply_markup=get_cancel_keyboard(),
    )


@router.message(F.text == BTN_ASK)
async def btn_ask_question(message: Message, state: FSMContext) -> None:
    await state.set_state(BotStates.waiting_for_question)
    await message.answer(
        "Напиши свой вопрос, и я поищу ответ в твоих документах.\n"
        "Для выхода нажми «❌ Отмена».",
        reply_markup=get_cancel_keyboard(),
    )

@router.message(BotStates.waiting_for_note, F.text & ~F.text.startswith("/"))
async def handle_note_input(
    message: Message,
    state: FSMContext,
    service: BrainService,
    model_lock: asyncio.Lock,
) -> None:
    text_to_add = (message.text or "").strip()
    if not text_to_add:
        await message.answer(
            "Пришли непустой текст или нажми «❌ Отмена».",
            reply_markup=get_cancel_keyboard(),
        )
        return

    user_id = _user_id_str(message)
    note_source = _make_note_source(text_to_add)
    async with model_lock:
        count = await asyncio.to_thread(
            service.index_text,
            text_to_add,
            note_source,
            user_id,
        )

    await state.clear()
    await message.answer(
        f"Заметка сохранена как «{note_source}» (чанков: {count}).",
        reply_markup=get_main_keyboard(),
    )


@router.message(BotStates.waiting_for_note)
async def handle_note_non_text(message: Message) -> None:
    await message.answer(
        "Сейчас я жду текст заметки.\n"
        "Пришли обычное текстовое сообщение или нажми «❌ Отмена», "
        "если хочешь отправить фото или файл.",
        reply_markup=get_cancel_keyboard(),
    )


@router.message(BotStates.waiting_for_question, F.text & ~F.text.startswith("/"))
async def handle_question_input(
    message: Message,
    bot: Bot,
    state: FSMContext,
    service: BrainService,
    model_lock: asyncio.Lock,
) -> None:
    question = (message.text or "").strip()
    if not question:
        await message.answer(
            "Напиши вопрос текстом или нажми «❌ Отмена».",
            reply_markup=get_cancel_keyboard(),
        )
        return

    await state.clear()
    await _answer_question(message, bot, question, service, model_lock)


@router.message(BotStates.waiting_for_question)
async def handle_question_non_text(message: Message) -> None:
    await message.answer(
        "Сейчас я жду вопрос текстом.\n"
        "Напиши сообщение или нажми «❌ Отмена», чтобы загрузить фото или файл.",
        reply_markup=get_cancel_keyboard(),
    )


@router.message(Command("add"))
async def cmd_add(
    message: Message,
    command: CommandObject,
    state: FSMContext,
    service: BrainService,
    model_lock: asyncio.Lock,
) -> None:
    if not command.args or not command.args.strip():
        await state.set_state(BotStates.waiting_for_note)
        await message.answer(
            "Пришли текст заметки, и я сохраню его в базу.\n"
            "Для выхода нажми «❌ Отмена».",
            reply_markup=get_cancel_keyboard(),
        )
        return

    await state.clear()
    text_to_add = command.args.strip()
    user_id = _user_id_str(message)
    note_source = _make_note_source(text_to_add)

    async with model_lock:
        count = await asyncio.to_thread(
            service.index_text,
            text_to_add,
            note_source,
            user_id,
        )

    await message.answer(
        f"Заметка сохранена как «{note_source}» (чанков: {count}).",
        reply_markup=get_main_keyboard(),
    )


@router.message(F.document)
async def handle_document(
    message: Message,
    bot: Bot,
    service: BrainService,
    model_lock: asyncio.Lock,
) -> None:
    document = message.document
    if document is None:
        return

    raw_name = document.file_name or f"document_{document.file_unique_id}"
    safe_name = Path(raw_name).name
    ext = Path(safe_name).suffix.lower()

    if ext not in supported_extensions():
        exts = ", ".join(sorted(supported_extensions()))
        await message.answer(
            f"Формат {ext or 'без расширения'} не поддерживается.\n"
            f"Поддерживаемые форматы: {exts}",
            reply_markup=get_main_keyboard(),
        )
        return

    if document.file_size == 0:
        await message.answer(
            f"Файл «{safe_name}» пустой, в нём нет данных.",
            reply_markup=get_main_keyboard(),
        )
        return

    if document.file_size and document.file_size > MAX_FILE_SIZE_BYTES:
        await message.answer(
            f"Файл «{safe_name}» слишком большой ({_format_size_mb(document.file_size)}).\n"
            f"Telegram позволяет ботам скачивать файлы до {MAX_FILE_SIZE_MB} МБ. "
            "Сожми файл или разбей его на части.",
            reply_markup=get_main_keyboard(),
        )
        return

    user_id = _user_id_str(message)
    user_dir = UPLOADS_DIR / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = user_dir / safe_name

    status_msg = await message.answer(f"Обрабатываю файл {safe_name}...")
    try:
        file_info = await bot.get_file(document.file_id)
        if not file_info.file_path:
            raise ValueError("Не удалось получить путь к файлу в Telegram.")
        await bot.download_file(file_info.file_path, destination=dest_path)

        async with model_lock:
            result = await asyncio.to_thread(service.index_file, dest_path, user_id)

        await status_msg.edit_text(result["message"])
    except TelegramBadRequest as e:
        if "file is too big" in str(e).lower():
            await status_msg.edit_text(
                f"Файл «{safe_name}» слишком большой. "
                f"Telegram ограничивает скачивание для ботов до {MAX_FILE_SIZE_MB} МБ."
            )
        else:
            logger.exception("TelegramBadRequest при скачивании %s", safe_name)
            await status_msg.edit_text(
                f"Не удалось скачать файл «{safe_name}» из Telegram."
            )
    except Exception:
        logger.exception("Ошибка при обработке файла %s", safe_name)
        await status_msg.edit_text(
            f"Не удалось обработать файл «{safe_name}». "
            "Проверь, что файл не повреждён, и попробуй ещё раз."
        )
    finally:
        if dest_path.exists():
            dest_path.unlink()


@router.message(F.photo)
async def handle_photo(
    message: Message,
    bot: Bot,
    service: BrainService,
    model_lock: asyncio.Lock,
) -> None:
    if not message.photo:
        return

    photo = message.photo[-1]
    safe_name = f"photo_{photo.file_unique_id}.jpg"
    user_id = _user_id_str(message)
    user_dir = UPLOADS_DIR / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = user_dir / safe_name

    status_msg = await message.answer("Распознаю текст на фото (OCR)...")
    try:
        file_info = await bot.get_file(photo.file_id)
        if not file_info.file_path:
            raise ValueError("Не удалось получить путь к фото в Telegram.")
        await bot.download_file(file_info.file_path, destination=dest_path)

        async with model_lock:
            result = await asyncio.to_thread(service.index_file, dest_path, user_id)

        await status_msg.edit_text(result["message"])
    except Exception:
        logger.exception("Ошибка при обработке фото %s", safe_name)
        await status_msg.edit_text(
            "Не удалось обработать фото. Попробуй отправить его ещё раз "
            "или в более высоком качестве."
        )
    finally:
        if dest_path.exists():
            dest_path.unlink()


@router.message(Command("ask"))
async def cmd_ask(
    message: Message,
    bot: Bot,
    command: CommandObject,
    state: FSMContext,
    service: BrainService,
    model_lock: asyncio.Lock,
) -> None:
    if not command.args or not command.args.strip():
        await state.set_state(BotStates.waiting_for_question)
        await message.answer(
            "Напиши свой вопрос, и я поищу ответ в твоих документах.\n"
            "Для выхода нажми «❌ Отмена».",
            reply_markup=get_cancel_keyboard(),
        )
        return

    await state.clear()
    await _answer_question(message, bot, command.args.strip(), service, model_lock)


@router.message(StateFilter(None), F.text & ~F.text.startswith("/"))
async def handle_text(
    message: Message,
    bot: Bot,
    service: BrainService,
    model_lock: asyncio.Lock,
) -> None:
    if not message.text:
        return
    await _answer_question(message, bot, message.text.strip(), service, model_lock)

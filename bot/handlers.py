import asyncio
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandObject, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import CallbackQuery, Message

from bot.config import FEEDBACK_PATH, UPLOADS_DIR
from bot.feedback import AnswerCache, fragment_id, save_feedback, stats
from bot.keyboards import (
    BTN_ADD_NOTE,
    BTN_CANCEL,
    BTN_HELP,
    BTN_MY_FILES,
    LEGACY_BTN_ADD,
    LEGACY_BTN_ASK,
    LEGACY_BTN_DELETE,
    doc_hash,
    feedback_options,
    get_answer_keyboard,
    get_cancel_keyboard,
    get_confirm_delete_keyboard,
    get_files_keyboard,
    get_main_keyboard,
)
from bot.middlewares import AlbumMiddleware
from bot.utils import (
    FILES_PER_PAGE,
    count_documents,
    display_source,
    edit_or_answer,
    esc,
    format_files_page,
    format_sources_html,
    pack_blocks,
    paginate,
    safe_edit,
    split_message,
)
from core.parsers import supported_extensions
from core.service import BrainService

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
PROGRESS_MIN_INTERVAL = 1.5  # сек между правками статуса при OCR
# «запомни: ...» или «заметка - ...» в обычном сообщении сохраняет заметку без лишних кнопок
QUICK_NOTE_RE = re.compile(r"^\s*(?:запомни|заметка)\s*[:\-–—]\s*(.+)$", re.IGNORECASE | re.DOTALL)

router = Router()
router.message.middleware(AlbumMiddleware())


class BotStates(StatesGroup):
    waiting_for_note = State()
    correction = State()


def _user_id(message: Message) -> str:
    return str(message.from_user.id) if message.from_user else "unknown"


def _formats_text() -> str:
    return ", ".join(sorted(e.lstrip(".").upper() for e in supported_extensions()))


def _welcome_text(doc_count: int) -> str:
    if doc_count:
        status = f"📚 В базе {count_documents(doc_count)}. Спрашивай или присылай новое."
    else:
        status = (
            "База пока пуста. Пришли первый файл или фото "
            f"({_formats_text()}, до {MAX_FILE_SIZE_MB} МБ) либо нажми «➕ Заметка»."
        )
    return (
        "🧠 <b>Второй мозг</b>\n"
        "Сохраняй файлы, фото и заметки, а потом задавай вопросы обычным сообщением. "
        "Я найду ответ в твоих документах и покажу источники, если модель их укажет.\n\n"
        f"{status}"
    )


def _help_text() -> str:
    return (
        "<b>Как пользоваться</b>\n"
        f"• <b>Файл или фото</b>: просто отправь в чат (до {MAX_FILE_SIZE_MB} МБ). "
        "Со сканов и фото текст распознаю сам, можно слать несколько штук сразу.\n"
        "• <b>Вопрос</b>: напиши обычным сообщением. Каждый вопрос я воспринимаю отдельно, "
        "поэтому формулируй его целиком.\n"
        "• <b>Заметка</b>: кнопка «➕ Заметка» или сообщение вида <code>запомни: текст</code>.\n"
        "• <b>Мои файлы</b>: список документов, там же можно удалить любой.\n\n"
        f"<b>Форматы:</b> {_formats_text()}\n\n"
        "<b>Под ответом:</b> «🔎 Фрагменты» покажет весь контекст поиска, "
        "👍 повышает приоритет процитированных фрагментов. После 👎 укажи ошибочный источник, чтобы понизить его приоритет.\n\n"
        "<b>Команды:</b> /list, /add, /cancel, /help, /id, /stats"
    )


def _stage_text(stage: str, current: int | None, total: int | None) -> str | None:
    if stage == "read":
        return "📖 Читаю файл…"
    if stage == "ocr":
        return f"🔍 Распознаю текст: стр. {current} из {total}"
    if stage == "embed":
        return f"🧠 Индексирую ({total} фрагм.)…"
    return None


# ───────────────────────── старт, справка, отмена ─────────────────────────


@router.message(Command("stats"))
async def cmd_stats(message: Message):
    try:
        text = await asyncio.to_thread(stats, FEEDBACK_PATH, _user_id(message))
    except OSError:
        text = "Не удалось прочитать оценки."
    await message.answer(text)


@router.message(Command("id"))
async def cmd_id(message: Message) -> None:
    await message.answer(f"Твой Telegram id: <code>{_user_id(message)}</code>")


@router.message(Command("start"))
async def cmd_start(message: Message, state: FSMContext, service: BrainService) -> None:
    await state.clear()
    documents = await asyncio.to_thread(service.list_documents, _user_id(message))
    await message.answer(_welcome_text(len(documents)), reply_markup=get_main_keyboard())


@router.message(Command("help"))
@router.message(F.text == BTN_HELP)
async def cmd_help(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(_help_text(), reply_markup=get_main_keyboard())


@router.message(Command("cancel"))
@router.message(F.text == BTN_CANCEL)
async def cmd_cancel(message: Message, state: FSMContext) -> None:
    current = await state.get_state()
    await state.clear()
    await message.answer(
        "Действие отменено." if current else "Главное меню.",
        reply_markup=get_main_keyboard(),
    )


@router.message(F.text == LEGACY_BTN_ASK)
async def legacy_ask(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(
        "Отдельная кнопка больше не нужна: просто напиши вопрос обычным сообщением 🙂",
        reply_markup=get_main_keyboard(),
    )


# ───────────────────────── список файлов и удаление ─────────────────────────


async def _render_files(
    service: BrainService, user_id: str, page: int
) -> tuple[str, Any]:
    documents = await asyncio.to_thread(service.list_documents, user_id)
    page_docs, page, total_pages = paginate(documents, page)
    text = format_files_page(documents, page)
    markup = None
    if documents:
        markup = get_files_keyboard(
            page_docs, page * FILES_PER_PAGE + 1, page, total_pages
        )
    return text, markup


@router.message(Command("list"))
@router.message(F.text.in_({BTN_MY_FILES, LEGACY_BTN_DELETE}))
async def cmd_list(message: Message, state: FSMContext, service: BrainService) -> None:
    await state.clear()
    text, markup = await _render_files(service, _user_id(message), 0)
    await message.answer(text, reply_markup=markup or get_main_keyboard())


@router.callback_query(F.data.startswith("files:"))
async def cb_files_page(callback: CallbackQuery, service: BrainService) -> None:
    _, page = _parse_callback(callback.data)
    text, markup = await _render_files(service, str(callback.from_user.id), page)
    await callback.answer()
    if isinstance(callback.message, Message):
        await safe_edit(callback.message, text, markup)


@router.callback_query(F.data == "noop")
async def cb_noop(callback: CallbackQuery) -> None:
    await callback.answer()


def _parse_callback(data: str) -> tuple[str, int]:
    """'del_ask:<hash>:<page>' -> (hash, page). Старые кнопки без страницы дают page=0."""
    parts = data.split(":")
    target = parts[1] if len(parts) > 1 else ""
    raw = target if parts[0] in {"files", "del_cancel"} else (parts[2] if len(parts) > 2 else "")
    page = int(raw) if raw.isdecimal() and len(raw) <= 10 else 0
    return target, page


@router.callback_query(F.data.startswith("del_ask:"))
async def cb_delete_ask(callback: CallbackQuery, service: BrainService) -> None:
    target_hash, page = _parse_callback(callback.data)
    user_id = str(callback.from_user.id)
    documents = await asyncio.to_thread(service.list_documents, user_id)
    target = next((d for d in documents if doc_hash(d["source"]) == target_hash), None)

    if not target:
        await callback.answer("Документ уже удалён или не найден.", show_alert=True)
        text, markup = await _render_files(service, user_id, page)
        if isinstance(callback.message, Message):
            await safe_edit(callback.message, text, markup)
        return

    await callback.answer()
    if isinstance(callback.message, Message):
        await safe_edit(
            callback.message,
            f"Удалить «{esc(display_source(target['source']))}»?",
            get_confirm_delete_keyboard(target_hash, page),
        )


@router.callback_query(F.data.startswith("del_ok:"))
async def cb_delete_confirm(callback: CallbackQuery, service: BrainService) -> None:
    target_hash, page = _parse_callback(callback.data)
    user_id = str(callback.from_user.id)
    documents = await asyncio.to_thread(service.list_documents, user_id)
    target = next((d for d in documents if doc_hash(d["source"]) == target_hash), None)

    if not target:
        await callback.answer("Документ уже не найден.", show_alert=True)
    else:
        await asyncio.to_thread(service.delete_document, target["source"], user_id)
        await callback.answer("Удалено")

    text, markup = await _render_files(service, user_id, page)
    if isinstance(callback.message, Message):
        await safe_edit(callback.message, text, markup)


@router.callback_query(F.data.startswith("del_cancel"))
async def cb_delete_cancel(callback: CallbackQuery, service: BrainService) -> None:
    _, page = _parse_callback(callback.data)
    text, markup = await _render_files(service, str(callback.from_user.id), page)
    await callback.answer("Отменено")
    if isinstance(callback.message, Message):
        await safe_edit(callback.message, text, markup)


@router.message(Command("delete"))
async def cmd_delete(
    message: Message, command: CommandObject, state: FSMContext, service: BrainService
) -> None:
    await state.clear()
    user_id = _user_id(message)
    if not command.args or not command.args.strip():
        text, markup = await _render_files(service, user_id, 0)
        await message.answer(text, reply_markup=markup or get_main_keyboard())
        return

    name = command.args.strip().strip('"')
    removed = await asyncio.to_thread(service.delete_document, name, user_id)
    if removed:
        await message.answer(f"Удалено: «{esc(name)}».", reply_markup=get_main_keyboard())
    else:
        await message.answer(
            f"Документ не найден: «{esc(name)}». Точные имена смотри в «{BTN_MY_FILES}».",
            reply_markup=get_main_keyboard(),
        )


# ───────────────────────── заметки ─────────────────────────


async def _save_note(
    message: Message, text: str, service: BrainService, model_lock: asyncio.Lock
) -> None:
    status = await message.answer("💾 Сохраняю заметку…", reply_markup=get_main_keyboard())
    try:
        async with model_lock:
            result = await asyncio.to_thread(
                service.index_text, text, None, _user_id(message)
            )
    except Exception:
        logger.exception("Не удалось сохранить заметку")
        await edit_or_answer(status, "❌ Не удалось сохранить заметку. Попробуй ещё раз.")
        return
    if result["status"] == "added":
        await edit_or_answer(status, f"✅ Заметка сохранена: <b>{esc(result['file'])}</b>")
    else:
        await edit_or_answer(status, "⚠️ Пустой текст, сохранять нечего.")


@router.message(Command("add"))
@router.message(F.text.in_({BTN_ADD_NOTE, LEGACY_BTN_ADD}))
async def cmd_add(
    message: Message,
    state: FSMContext,
    service: BrainService,
    model_lock: asyncio.Lock,
    command: CommandObject | None = None,
) -> None:
    if command and command.args and command.args.strip():
        await state.clear()
        await _save_note(message, command.args.strip(), service, model_lock)
        return
    await state.set_state(BotStates.waiting_for_note)
    await message.answer(
        "Пришли текст заметки, и я сохраню его в базу.",
        reply_markup=get_cancel_keyboard(),
    )


# ───────────────────────── файлы и фото ─────────────────────────
# Эти хендлеры стоят ВЫШЕ обработчиков состояний: файл должен приниматься
# в любой момент, а не упираться в «жду текст заметки».


def _collect_jobs(album: list[Message]) -> tuple[list[dict[str, Any]], list[str]]:
    jobs: list[dict[str, Any]] = []
    rejected: list[str] = []
    stamp = datetime.now().strftime("%d.%m %H:%M")
    for m in album:
        if m.document:
            doc = m.document
            name = Path(doc.file_name or f"document_{doc.file_unique_id}").name
            ext = Path(name).suffix.lower()
            if ext not in supported_extensions():
                rejected.append(
                    f"❌ <b>{esc(name)}</b>: формат {esc(ext or 'без расширения')} не поддерживается "
                    f"(можно: {_formats_text()})"
                )
            elif doc.file_size == 0:
                rejected.append(f"❌ <b>{esc(name)}</b>: файл пустой")
            elif doc.file_size and doc.file_size > MAX_FILE_SIZE_BYTES:
                rejected.append(
                    f"❌ <b>{esc(name)}</b>: {doc.file_size / 1048576:.1f} МБ, а Telegram даёт "
                    f"ботам скачивать файлы до {MAX_FILE_SIZE_MB} МБ. Сожми файл или раздели на части"
                )
            else:
                jobs.append({"file_id": doc.file_id, "display": name, "disk": name})
        elif m.photo:
            photo = m.photo[-1]
            jobs.append(
                {
                    "file_id": photo.file_id,
                    "display": f"Фото {stamp}",
                    "disk": f"photo_{photo.file_unique_id}.jpg",
                }
            )
    return jobs, rejected


@router.message(F.document | F.photo)
async def handle_files(
    message: Message,
    bot: Bot,
    state: FSMContext,
    service: BrainService,
    model_lock: asyncio.Lock,
    album: list[Message],
) -> None:
    await state.clear()
    jobs, rejected = _collect_jobs(album)
    if not jobs:
        for part in pack_blocks(rejected) or ["Нечего обрабатывать."]:
            await message.answer(part, reply_markup=get_main_keyboard())
        return

    user_id = _user_id(message)
    user_dir = UPLOADS_DIR / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()

    done_lines: list[str] = list(rejected)
    many = len(jobs) > 1

    def render(extra: str = "") -> str:
        return "\n".join(done_lines + ([extra] if extra else []))

    status = await message.answer("⬇️ Скачиваю…", reply_markup=get_main_keyboard())

    # Правки статуса идут и из основного потока, и из потока прогресса. Lock и флаги
    # не дают устаревшему тексту прогресса затереть итог: сеть не гарантирует порядок.
    edit_lock = asyncio.Lock()
    flags = {"job": 0, "closed": True}

    async def set_status(text: str, job: int | None = None) -> None:
        async with edit_lock:
            if job is not None and (flags["closed"] or flags["job"] != job):
                return
            await safe_edit(status, text)

    for idx, job in enumerate(jobs, 1):
        label = f"<b>{esc(job['display'])}</b>"
        if many:
            label = f"[{idx}/{len(jobs)}] {label}"
        dest = user_dir / f"{uuid4().hex}{Path(job['disk']).suffix.lower()}"
        flags.update(job=idx, closed=True)

        await set_status(render(f"{label}: ⬇️ скачиваю…"))
        try:
            file_info = await bot.get_file(job["file_id"])
            if not file_info.file_path:
                raise ValueError("Telegram не вернул путь к файлу")
            await bot.download_file(file_info.file_path, destination=dest)
        except TelegramBadRequest as e:
            if "file is too big" in str(e).lower():
                done_lines.append(
                    f"❌ {label}: Telegram не даёт боту скачать файл больше {MAX_FILE_SIZE_MB} МБ"
                )
            else:
                logger.exception("Не удалось скачать %s", job["display"])
                done_lines.append(f"❌ {label}: не удалось скачать из Telegram")
            dest.unlink(missing_ok=True)
            continue
        except Exception:
            logger.exception("Не удалось скачать %s", job["display"])
            done_lines.append(f"❌ {label}: не удалось скачать из Telegram")
            dest.unlink(missing_ok=True)
            continue

        last = {"text": None, "t": 0.0, "stage": None}

        def progress(
            stage: str, cur: int | None, total: int | None,
            _label=label, _idx=idx, _last=last,
        ) -> None:
            # вызывается из рабочего потока
            text = _stage_text(stage, cur, total)
            if text is None or text == _last["text"]:
                return
            now = time.monotonic()
            # смену стадии показываем сразу, частые обновления страниц OCR прореживаем
            if (
                stage == "ocr"
                and _last["stage"] == "ocr"
                and now - _last["t"] < PROGRESS_MIN_INTERVAL
            ):
                return
            _last["text"], _last["t"], _last["stage"] = text, now, stage
            asyncio.run_coroutine_threadsafe(
                set_status(render(f"{_label}: {text}"), job=_idx), loop
            )

        try:
            if model_lock.locked():
                await set_status(render(f"{label}: ⏳ в очереди, сейчас я занят другим запросом…"))
            async with model_lock:
                flags["closed"] = False
                result = await asyncio.to_thread(
                    service.index_file, dest, user_id, job["display"], progress
                )
        except Exception:
            logger.exception("Сбой индексации %s", job["display"])
            result = {"status": "error", "chunks": 0}
        finally:
            flags["closed"] = True
            dest.unlink(missing_ok=True)

        shown = f"<b>{esc(result.get('file') or job['display'])}</b>"
        if many:
            shown = f"[{idx}/{len(jobs)}] {shown}"
        if result["status"] == "added":
            done_lines.append(f"✅ {shown}: {result['chunks']} фрагм.")
        elif result["status"] == "duplicate":
            done_lines.append(f"↩️ {shown}: такой файл уже в базе")
        elif result["status"] == "empty":
            done_lines.append(f"⚠️ {shown}: не нашёл в файле текста")
        else:
            done_lines.append(
                f"❌ {shown}: не удалось прочитать файл. Проверь, что он не повреждён"
            )

    added = sum(1 for ln in done_lines if ln.startswith("✅"))
    footer = "\n\nТеперь можно задавать вопросы обычным сообщением." if added else ""
    async with edit_lock:
        await _deliver_answer(status, pack_blocks(done_lines + ([footer.strip()] if footer else [])), None)


# ───────────────────────── состояние «жду заметку» ─────────────────────────


@router.message(BotStates.waiting_for_note, F.text & ~F.text.startswith("/"))
async def handle_note_input(
    message: Message, state: FSMContext, service: BrainService, model_lock: asyncio.Lock
) -> None:
    text = (message.text or "").strip()
    if not text:
        await message.answer("Пришли непустой текст или нажми «❌ Отмена».",
                             reply_markup=get_cancel_keyboard())
        return
    await state.clear()
    await _save_note(message, text, service, model_lock)


@router.message(BotStates.waiting_for_note)
async def handle_note_other(message: Message) -> None:
    await message.answer(
        "Сейчас я жду текст заметки. Напиши её сообщением или нажми «❌ Отмена».",
        reply_markup=get_cancel_keyboard(),
    )


# ───────────────────────── вопросы ─────────────────────────


async def _deliver_answer(
    status: Message, text_parts: list[str], markup: Any
) -> Message:
    """Первая часть заменяет статус «Ищу…», остальные уходят новыми сообщениями.
    Кнопки получает последнее сообщение. Возвращает сообщение с кнопками."""
    last_index = len(text_parts) - 1
    target = await edit_or_answer(
        status, text_parts[0], markup if last_index == 0 else None
    )
    for i, part in enumerate(text_parts[1:], 1):
        target = await status.answer(part, reply_markup=markup if i == last_index else None)
    return target


def _parse_citations(answer: str, chunks: list) -> tuple[str, list]:
    """Qwen может оставить ссылки в конце текста или вынести на новую строку."""
    match = re.search(
        r"(?<!\S)источники\s*:\s*(?P<refs>\[\d{1,3}\](?:[\s,;]+\[\d{1,3}\])*)[.!]?\s*\Z",
        answer, re.IGNORECASE,
    )
    if not match:
        body, _, tail = answer.strip().rpartition("\n")
        if re.fullmatch(r"\s*источники\s*:\s*\d{1,3}(?:[ ,;]+\d{1,3})*\.?\s*", tail, re.IGNORECASE):
            refs = tail
        else:
            return answer, []
    else:
        body, refs = answer[:match.start()], match["refs"]
    ids = {int(n) for n in re.findall(r"\d+", refs)}
    return body.strip(), [c for i, c in enumerate(chunks, 1) if i in ids]


async def _answer_question(
    message: Message,
    bot: Bot,
    question: str,
    service: BrainService,
    model_lock: asyncio.Lock,
    answer_cache: AnswerCache,
) -> None:
    user_id = _user_id(message)
    queued = model_lock.locked()
    status = await message.answer(
        "⏳ Сейчас занят другим запросом, ты в очереди…" if queued else "🔍 Ищу в документах…"
    )
    try:
        await bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
    except TelegramAPIError:
        logger.debug("Не удалось показать индикатор набора")

    try:
        async with model_lock:
            if queued:
                await safe_edit(status, "🔍 Ищу в документах…")
            result = await asyncio.to_thread(service.ask_question, question, user_id)
    except Exception:
        logger.exception("Ошибка при поиске ответа")
        await edit_or_answer(status, "❌ Что-то пошло не так при поиске ответа. Попробуй ещё раз.")
        return

    answer = (result["answer"] or "").strip()
    answer, cited = _parse_citations(answer, result["chunks"])
    if not answer:
        answer = "Не получилось сформулировать ответ. Попробуй переформулировать вопрос."
    parts = [esc(p) for p in split_message(answer)]

    if not result["found"]:
        if not result["chunks"]:  # ничего релевантного: подсказываем, что делать
            parts[-1] += "\n\nПопробуй сформулировать иначе или добавь нужный документ."
        await _deliver_answer(status, parts, None)
        return

    cited_sources = service.collect_sources(cited)
    sources = format_sources_html(cited_sources) or "Модель не указала проверяемую ссылку на фрагмент."
    if sources:
        parts[-1:] = pack_blocks([parts[-1], *sources.splitlines()])
    sent = await _deliver_answer(status, parts, get_answer_keyboard())
    groups = [
        [fragment_id(c) for c in cited if c["metadata"].get("source") == source["source"]
         and (source["page"] is None or c["metadata"].get("page") == source["page"])]
        for source in cited_sources
    ]
    answer_cache.put(
        sent.chat.id,
        sent.message_id,
        {
            "feedback_id": uuid4().hex,
            "source_groups": groups,
            "fragment_ids": [key for group in groups for key in group],
            "user_id": user_id,
            "question": question,
            "answer": answer,
            "chunks": result["chunks"],
            "sources": cited_sources,
            "best_distance": result.get("best_distance"),
        },
    )


@router.callback_query(F.data == "frag")
async def cb_fragments(callback: CallbackQuery, answer_cache: AnswerCache) -> None:
    msg = callback.message
    entry = answer_cache.get(msg.chat.id, msg.message_id) if isinstance(msg, Message) else None
    if not entry or entry["user_id"] != str(callback.from_user.id):
        await callback.answer("Эти данные уже недоступны. Задай вопрос заново.", show_alert=True)
        return
    await callback.answer()
    blocks = ["<b>Фрагменты, переданные модели для поиска ответа:</b>"]
    for i, chunk in enumerate(entry["chunks"], 1):
        meta = chunk["metadata"]
        label = display_source(meta.get("source", "неизвестно"))
        if meta.get("type") == "pdf" and meta.get("page"):
            label += f", стр. {meta['page']}"
        blocks.append(f"<b>{i}. {esc(label)}</b>\n{esc(chunk['text'])}")
    for text in pack_blocks(blocks):
        await msg.answer(text)


@router.callback_query(F.data.in_({"fb:up", "fb:down"}))
async def cb_feedback(callback: CallbackQuery, answer_cache: AnswerCache) -> None:
    msg = callback.message
    entry = answer_cache.get(msg.chat.id, msg.message_id) if isinstance(msg, Message) else None
    if not entry or entry["user_id"] != str(callback.from_user.id):
        await callback.answer("Оценка недоступна. Задай вопрос заново.", show_alert=True)
        return
    if entry.get("rated"):
        await callback.answer("Оценка уже сохранена.")
        return
    rating = "up" if callback.data == "fb:up" else "down"
    if not save_feedback(FEEDBACK_PATH, rating, entry["user_id"], entry):
        await callback.answer("Не удалось сохранить оценку. Попробуй ещё раз.", show_alert=True)
        return
    entry["rated"] = rating
    if rating == "up":
        await callback.answer("Спасибо! Учту фрагменты в похожих вопросах."
                              if entry["fragment_ids"] else "Оценка сохранена. Источник не указан.")
        await _drop_rating_buttons(msg)
    else:
        await callback.answer("Оценка сохранена. Что было не так?")
        await msg.edit_reply_markup(reply_markup=feedback_options(entry["sources"]))


@router.callback_query(F.data.startswith("reason:"))
async def cb_reason(callback: CallbackQuery, answer_cache: AnswerCache, state: FSMContext):
    msg = callback.message
    entry = answer_cache.get(msg.chat.id, msg.message_id) if isinstance(msg, Message) else None
    if not entry or entry["user_id"] != str(callback.from_user.id) or entry.get("rated") != "down":
        await callback.answer("Уточнение недоступно.", show_alert=True)
        return
    if entry.get("reason"):
        await callback.answer("Причина уже указана.")
        return
    reason = callback.data.split(":", 1)[1]
    if reason == "correct":
        if msg.chat.type != "private":
            await callback.answer("Исправления доступны в личном чате.", show_alert=True)
            return
        await callback.answer()
        await state.set_state(BotStates.correction)
        await state.update_data(answer_id=msg.message_id)
        await msg.answer("Пришли правильный ответ текстом. Сохраню его локально для анализа. "
                         "Для отмены нажми /cancel.", reply_markup=get_cancel_keyboard())
        return
    update = {}
    if reason.startswith("source:"):
        options = {f"source:{i}": ids for i, ids in enumerate(entry["source_groups"])}
        if not options.get(reason):
            await callback.answer("Нет такого источника.")
            return
        update["penalty_ids"] = options[reason]
        reason = "source"
    elif reason not in ("wrong", "partial", "skip"):
        await callback.answer("Неизвестная причина.")
        return
    update["reason"] = reason
    if not save_feedback(FEEDBACK_PATH, "down", entry["user_id"], {**entry, **update}):
        await callback.answer("Не удалось сохранить причину.", show_alert=True)
        return
    entry.update(update)
    await callback.answer("Снижу приоритет этих фрагментов." if reason == "source" else "Спасибо!")
    await _drop_rating_buttons(msg)


@router.message(BotStates.correction, F.text & ~F.text.startswith("/"))
async def receive_correction(message: Message, state: FSMContext, answer_cache: AnswerCache, bot: Bot):
    data = await state.get_data()
    entry = answer_cache.get(message.chat.id, data.get("answer_id"))
    text = message.text.strip()
    if not entry or entry["user_id"] != _user_id(message) or entry.get("reason"):
        await state.clear()
        await message.answer("Этот ответ уже недоступен для исправления.", reply_markup=get_main_keyboard())
        return
    if not text:
        await message.answer("Введи текст или нажми /cancel.")
        return
    updated = dict(entry, reason="wrong", correction=text)
    if not save_feedback(FEEDBACK_PATH, "down", entry["user_id"], updated):
        await message.answer("Не удалось записать исправление. Повтори или нажми /cancel.")
        return
    entry.update(updated)
    await state.clear()
    await message.answer("Исправление сохранено для анализа.", reply_markup=get_main_keyboard())
    try:
        await bot.edit_message_reply_markup(chat_id=message.chat.id, message_id=data["answer_id"],
                                            reply_markup=get_answer_keyboard(with_rating=False))
    except TelegramAPIError:
        logger.debug("Не удалось обновить кнопки")


async def _drop_rating_buttons(msg: Message) -> None:
    try:
        await msg.edit_reply_markup(reply_markup=get_answer_keyboard(with_rating=False))
    except TelegramBadRequest:
        pass


@router.message(Command("ask"))
async def cmd_ask(
    message: Message,
    bot: Bot,
    command: CommandObject,
    state: FSMContext,
    service: BrainService,
    model_lock: asyncio.Lock,
    answer_cache: AnswerCache,
) -> None:
    await state.clear()
    if not command.args or not command.args.strip():
        await message.answer(
            "Просто напиши вопрос обычным сообщением, команда не нужна.",
            reply_markup=get_main_keyboard(),
        )
        return
    await _answer_question(message, bot, command.args.strip(), service, model_lock, answer_cache)


@router.message(StateFilter(None), F.text & ~F.text.startswith("/"))
async def handle_text(
    message: Message,
    bot: Bot,
    service: BrainService,
    model_lock: asyncio.Lock,
    answer_cache: AnswerCache,
) -> None:
    text = (message.text or "").strip()
    if not text:
        return
    quick = QUICK_NOTE_RE.match(text)
    if quick:
        await _save_note(message, quick.group(1).strip(), service, model_lock)
        return
    await _answer_question(message, bot, text, service, model_lock, answer_cache)


@router.message(F.text.startswith("/"))
async def handle_unknown_command(message: Message) -> None:
    await message.answer("Не знаю такой команды. Список: /help", reply_markup=get_main_keyboard())

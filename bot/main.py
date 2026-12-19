import asyncio
import logging
import os

import certifi
from aiogram import Bot, Dispatcher
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import BotCommand

from bot.config import ALLOWED_USERS, BOT_TOKEN, MAX_DISTANCE
from bot.feedback import AnswerCache
from bot.handlers import router
from bot.middlewares import AccessMiddleware
from bot.ranking import FeedbackService
from core.generator import Generator
from core.service import BrainService

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

logger = logging.getLogger(__name__)

COMMANDS = [
    BotCommand(command="start", description="О боте"),
    BotCommand(command="list", description="Мои файлы"),
    BotCommand(command="add", description="Сохранить заметку"),
    BotCommand(command="stats", description="Мои оценки"),
    BotCommand(command="help", description="Справка"),
    BotCommand(command="cancel", description="Отмена"),
]


def create_bot(token: str) -> Bot:
    """Бот с HTML-разметкой по умолчанию (подходит и для aiogram < 3.7)."""
    try:
        from aiogram.client.default import DefaultBotProperties

        return Bot(token=token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    except ImportError:
        return Bot(token=token, parse_mode=ParseMode.HTML)  # type: ignore[call-arg]


def create_dispatcher(
    service: BrainService, allowed_users: set[str] | None = None
) -> Dispatcher:
    dp = Dispatcher(storage=MemoryStorage())
    access = AccessMiddleware(ALLOWED_USERS if allowed_users is None else allowed_users)
    dp.message.outer_middleware(access)
    dp.callback_query.outer_middleware(access)
    dp["service"] = service
    dp["model_lock"] = asyncio.Lock()
    dp["answer_cache"] = AnswerCache()
    dp.include_router(router)
    return dp


class CitingGenerator(Generator):
    def generate_answer(self, query, context_chunks):
        # Добавляем инструкцию только после поиска, сохраняя исходный вектор вопроса.
        instruction = (
            "\nВ конце ответа на отдельной строке напиши ИСТОЧНИКИ: "
            "и номера только тех фрагментов, из которых взяты факты. "
            "Пример для второго фрагмента: ИСТОЧНИКИ: [2]. "
            "Если ответа нет, не добавляй эту строку."
        )
        return super().generate_answer(query + instruction, context_chunks)


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if not BOT_TOKEN:
        raise RuntimeError(
            "Не задан BOT_TOKEN. Создайте файл .env на основе .env.example и укажите токен бота."
        )
    if not ALLOWED_USERS:
        logger.warning(
            "ALLOWED_USERS не задан: ботом сможет пользоваться любой, кто его найдёт. "
            "Свой id покажет команда /id, затем добавь в .env: ALLOWED_USERS=<id>"
        )

    logger.info("Инициализация BrainService (модели и ChromaDB)...")
    generator = await asyncio.to_thread(CitingGenerator)
    service = FeedbackService(max_distance=MAX_DISTANCE, generator=generator)
    await asyncio.to_thread(service.initialize)
    logger.info("BrainService готов к работе!")

    bot = create_bot(BOT_TOKEN)
    await bot.set_my_commands(COMMANDS)
    dp = create_dispatcher(service)

    logger.info("Запуск polling...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())

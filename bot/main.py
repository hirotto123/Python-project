import asyncio
import logging
import os
import certifi

from aiogram import Bot, Dispatcher
from aiogram.fsm.storage.memory import MemoryStorage

from bot.config import BOT_TOKEN, MAX_DISTANCE
from bot.handlers import router
from core.service import BrainService

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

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

    logging.info("Инициализация BrainService (модели и ChromaDB)...")
    service = BrainService(max_distance=MAX_DISTANCE)
    await asyncio.to_thread(service.initialize)
    logging.info("BrainService готов к работе!")

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher(storage=MemoryStorage())
    dp["service"] = service
    dp["model_lock"] = asyncio.Lock()
    dp.include_router(router)

    logging.info("Запуск polling...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
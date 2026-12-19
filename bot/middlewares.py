import asyncio
import logging
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import CallbackQuery, Message, TelegramObject

logger = logging.getLogger(__name__)


class AlbumMiddleware(BaseMiddleware):
    """Собирает сообщения одного альбома и передаёт их хендлеру списком в data["album"].

    Для обычного сообщения album = [message]. Хендлер вызывается один раз на альбом.
    """

    def __init__(self, latency: float = 0.6) -> None:
        self.latency = latency
        self._albums: dict[tuple[int, int, str], list[Message]] = {}

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: dict[str, Any],
    ) -> Any:
        group_id = event.media_group_id
        if not group_id:
            data["album"] = [event]
            return await handler(event, data)

        group_id = (event.chat.id, event.from_user.id if event.from_user else 0, group_id)
        if group_id in self._albums:
            self._albums[group_id].append(event)
            return None  # остальные сообщения альбома обработает первое

        self._albums[group_id] = [event]
        try:
            await asyncio.sleep(self.latency)
        finally:
            messages = self._albums.pop(group_id)
        data["album"] = sorted(messages, key=lambda m: m.message_id)
        return await handler(event, data)


class AccessMiddleware(BaseMiddleware):
    """Пускает только пользователей из списка. Пустой список = доступ всем.
    Команда /id работает для всех, чтобы можно было узнать свой id."""

    def __init__(self, allowed: set[str]) -> None:
        self.allowed = allowed

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if not self.allowed:
            return await handler(event, data)

        user = getattr(event, "from_user", None)
        if user is not None and str(user.id) in self.allowed:
            return await handler(event, data)

        if isinstance(event, Message):
            first_word = (event.text or "").split(maxsplit=1)[:1]
            if first_word and first_word[0].split("@")[0] == "/id":
                return await handler(event, data)
            await event.answer("Этот бот приватный. Узнать свой id: /id")
        elif isinstance(event, CallbackQuery):
            await event.answer("Нет доступа", show_alert=True)
        logger.warning("Доступ запрещён: user_id=%s", getattr(user, "id", None))
        return None

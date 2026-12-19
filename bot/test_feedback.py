"""Запуск из корня проекта: python -m unittest bot.test_feedback"""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from aiogram.types import Message

from bot import handlers as h
from bot.feedback import AnswerCache, fragment_id, ratings, stats
from bot.ranking import FeedbackService, rerank


class FeedbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "feedback.jsonl"
        for name in ("bot.handlers.FEEDBACK_PATH", "bot.ranking.FEEDBACK_PATH"):
            override = patch(name, self.path)
            override.start()
            self.addCleanup(override.stop)
        self.cache = AnswerCache()
        self.msg = Mock(
            spec=Message,
            chat=Mock(id=42, type="private"),
            message_id=1,
            from_user=Mock(id=42),
            answer=AsyncMock(),
            edit_reply_markup=AsyncMock(),
        )
        self.cb = Mock(message=self.msg, from_user=Mock(id=42), answer=AsyncMock())
        self.question = "Когда экзамен по математике?"
        self.chunks = [
            {"text": name, "metadata": {"source": name}, "distance": d}
            for name, d in [("A", 0.10), ("B", 0.12), ("C", 0.27)]
        ]
        self.store = Mock(is_cosine=True)
        self.store.search.return_value = self.chunks
        self.generator = Mock()
        self.generator.generate_answer.return_value = "Ответ"
        self.service = FeedbackService(
            embedder=Mock(),
            vectorstore=self.store,
            generator=self.generator,
            max_distance=0.25,
        )
        self.state = AsyncMock()

    async def vote(self, rating, citation=1):
        quote = {1: "A", 2: "B"}.get(citation, "Ответ")
        self.generator.generate_answer.return_value = f"{quote} ИСТОЧНИКИ: [{citation}]"
        with patch.object(h, "_deliver_answer", new=AsyncMock(return_value=self.msg)):
            await h._answer_question(
                self.msg,
                AsyncMock(),
                self.question,
                self.service,
                asyncio.Lock(),
                self.cache,
            )
        self.cb.data = "fb:" + rating
        await h.cb_feedback(self.cb, self.cache)

    def order(self, user="42", question=None):
        self.service.ask_question(question or self.question, user)
        return "".join(
            c["text"] for c in self.generator.generate_answer.call_args.args[1]
        )

    async def reason(self, reason):
        self.cb.data = "reason:" + reason
        await h.cb_reason(self.cb, self.cache, self.state)

    async def test_fragments_separate_sources_from_search(self):
        await self.vote("up", 2)
        await h.cb_fragments(self.cb, self.cache)
        text = self.msg.answer.await_args.args[0]
        self.assertLess(text.index("1. B"), text.index("Другие результаты поиска"))
        self.assertLess(text.index("Другие результаты поиска"), text.index("2. A"))

    async def test_up(self):
        self.assertEqual(self.order(), "AB")
        await self.vote("up", 2)
        self.assertEqual(self.order(), "BA")
        self.assertEqual(self.order("43"), "AB")
        self.assertEqual(
            self.order(question="Подскажи, когда экзамен по математике!"), "BA"
        )
        self.assertEqual(self.order(question="Когда экзамен по физике?"), "AB")
        self.chunks[1]["text"] = "D"
        self.assertEqual(self.order(), "AD")

    async def test_source(self):
        await self.vote("down")
        self.assertEqual(self.order(), "AB")
        self.cb.from_user.id = 99
        await self.reason("source:0")
        self.assertEqual(self.order(), "AB")
        self.cb.from_user.id = 42
        await self.reason("source:0")
        await self.reason("source:0")
        self.assertEqual(self.order(), "B")
        self.assertEqual(len(ratings(self.path, "42")), 1)
        self.assertIn("Ошибочный источник: 1", stats(self.path, "42"))

    async def test_reject_second_note(self):
        self.question = "Когда поменять масло?"
        for chunk, km in zip(self.chunks, [75600, 75340]):
            chunk["metadata"]["type"] = "text"
            chunk["text"] = f"Поменять масло на {km} км"

        def ask(uid="42"):
            return self.service.ask_question(self.question, uid)

        await self.vote("down")
        self.assertEqual(len(ask()["sources"]), 2)
        await self.reason("source:1")
        result = ask()
        self.assertEqual(result["answer"], self.chunks[0]["text"])
        self.assertEqual(result["cited_chunks"], self.chunks[:1])
        self.assertEqual(len(ask("43")["sources"]), 2)
        self.store.search.return_value = self.chunks[1:2]
        self.assertFalse(ask()["found"])
        self.chunks[1]["text"] = "Поменять масло на 79000 км"
        self.assertIn("79000", ask()["answer"])

    def test_group_like_preserves_explicit_rejection(self):
        chunks = self.chunks[:2]
        ids = [fragment_id(c) for c in chunks]
        history = [
            {"question": self.question, "rating": "down", "penalty_ids": ids[1:]},
            {"question": self.question, "rating": "up", "fragment_ids": ids},
        ]
        self.assertEqual(rerank(chunks, self.question, history), chunks[:1])
        history.append({"question": self.question, "rating": "up", "fragment_ids": ids[1:]})
        self.assertIn(chunks[1], rerank(chunks, self.question, history))

    async def test_related_question_only_reranks(self):
        self.question = "Когда нужно менять масло в автомобиле?"
        await self.vote("down")
        await self.reason("source:0")
        self.assertEqual(self.order(question="Когда менять масло в автомобиле?"), "BA")
        self.assertEqual(self.order(question="Когда не нужно менять масло в автомобиле?"), "AB")

    async def test_no_citation(self):
        await self.vote("up", 99)
        self.assertEqual(self.order(), "AB")

    async def test_partial(self):
        await self.vote("down")
        await self.reason("partial")
        self.assertEqual(self.order(), "AB")
        self.assertIn("Неполный ответ: 1", stats(self.path, "42"))

    async def test_correction(self):
        await self.vote("down")
        await self.reason("correct")
        self.state.get_data.return_value = {"answer_id": 1}
        self.msg.text = "Во вторник"
        await h.receive_correction(self.msg, self.state, self.cache, AsyncMock())
        self.assertEqual(ratings(self.path, "42")[0]["correction"], self.msg.text)
        self.assertEqual(self.order(), "AB")

    async def test_old_log(self):
        self.path.write_text('{"user_id":"42","rating":"up"}\nbroken\n')
        self.assertEqual(self.order(), "AB")
        self.assertIn("👍 1", stats(self.path, "42"))

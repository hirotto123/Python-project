"""Проверки выбора источника до формирования ответа."""

import unittest
from unittest.mock import Mock

from core.service import BrainService


def page(text, number, name="plan.pdf", ocr=False):
    return {
        "text": text,
        "metadata": {"source": name, "page": number, "type": "pdf", "ocr": ocr},
        "distance": 0.14,
    }


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.store = Mock(is_cosine=True)
        self.generator = Mock()
        self.generator.generate_answer.return_value = "Нет ответа"
        self.embedder = Mock()
        self.embedder.embed_single.return_value = [1.0, 0.0]
        self.embedder.embed.side_effect = lambda lines: [[0.96, 0.28] for _ in lines]
        self.service = BrainService(
            embedder=self.embedder, vectorstore=self.store, generator=self.generator
        )

    def ask(self, question, *pages):
        self.store.search.return_value = list(pages)
        return self.service.ask_question(question, "42")

    def test_title_and_fact_on_different_pages(self):
        fact = page("Ответственный за\nтестирование — Мария Соколова.", 2)
        result = self.ask(
            "Кто отвечает за тестирование проекта «Маяк»?",
            page("Отчёт о проекте «Маяк»", 1),
            page(
                "Ответственный за тестирование проекта — Пётр Иванов.", 1, "other.pdf"
            ),
            fact,
        )
        self.assertEqual(result["cited_chunks"], [fact])
        self.assertEqual(
            result["sources"], [{"source": "plan.pdf", "page": 2, "ocr": False}]
        )
        self.assertIn("Мария Соколова", result["answer"])
        self.generator.generate_answer.assert_not_called()

    def test_different_document_cannot_supply_title(self):
        result = self.ask(
            "Кто директор магазина «Север»?",
            page("Магазин «Север»", 1),
            page("Директор магазина — Ирина Смирнова.", 2, "other.pdf"),
        )
        self.assertFalse(result["found"])
        self.assertEqual(result["sources"], [])

    def test_conflicting_pages_go_to_generator(self):
        result = self.ask(
            "Кто директор магазина?",
            page("Директор магазина — Анна Смирнова.", 1),
            page("Директор магазина — Олег Иванов.", 2),
        )
        self.generator.generate_answer.assert_called_once()
        self.assertEqual(result["sources"], [])

    def test_ocr_preserves_original(self):
        scan = page("Срок аренды составляет 1l месяцев.", 3, ocr=True)
        result = self.ask("Какой срок аренды?", scan)
        self.assertIn("11 месяцев", result["answer"])
        self.assertIn("1l месяцев", result["cited_chunks"][0]["text"])
        self.assertTrue(result["sources"][0]["ocr"])

    def test_low_relevance(self):
        self.embedder.embed.side_effect = lambda lines: [[0.0, 1.0] for _ in lines]
        result = self.ask(
            "Кто директор магазина?", page("Директор магазина — А. Иванов.", 1)
        )
        self.generator.generate_answer.assert_called_once()
        self.assertEqual(result["sources"], [])

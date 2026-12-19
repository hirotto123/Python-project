import unittest
from unittest.mock import Mock

from core.service import BrainService


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"text": f"Экзамен по {subject} состоится {day} мая.", "distance": 0.1,
             "metadata": {"source": "plan.pdf", "page": page, "type": "pdf"}}
            for subject, day, page in [("математике", 12, 4), ("физике", 18, 7)]
        ]
        self.service = BrainService(embedder=Mock(), vectorstore=Mock(), generator=Mock())
        self.service.vectorstore.search.return_value = self.chunks

    def ask(self, answer, subject="физике"):
        self.service.generator.generate_answer.return_value = answer
        return self.service.ask_question(f"Когда экзамен по {subject}?")

    def test_wrong_number(self):
        result = self.ask("18 мая.\n**Источники:** [1]")
        self.assertEqual(result["answer"], self.chunks[1]["text"])
        self.assertEqual(result["cited_chunks"], self.chunks[1:])
        self.assertEqual(result["sources"], [{"source": "plan.pdf", "page": 7, "ocr": False}])

    def test_wrong_subject_or_invented_date(self):
        for answer in ["12 мая.", "8 мая.", "30 мая. ИСТОЧНИКИ: [1]", self.chunks[0]["text"]]:
            self.assertEqual(self.ask(answer)["sources"], [])

    def test_ambiguous(self):
        self.chunks[0]["text"] = self.chunks[1]["text"]
        self.assertEqual(self.ask("18 мая.")["sources"], [])
        self.assertEqual(self.ask(self.chunks[1]["text"])["sources"], [])

    def test_multiple(self):
        answer = "\n".join(c["text"] for c in reversed(self.chunks))
        result = self.ask(answer, "математике и физике")
        self.assertEqual([s["page"] for s in result["sources"]], [7, 4])
        self.assertEqual(self.ask(answer + "\nНачало в полдень.")["sources"], [])

    def test_pdf_line_break(self):
        self.chunks[0]["text"] = "Команда проекта. Руководитель проекта —\nИван Петров."
        self.service.generator.generate_answer.return_value = "Руководитель проекта — Иван Петров."
        result = self.service.ask_question("Кто руководитель проекта?")
        self.assertEqual([s["page"] for s in result["sources"]], [4])

    def test_no_answer(self):
        result = self.ask("В предоставленных документах нет ответа на этот вопрос.")
        self.assertFalse(result["found"])
        self.assertEqual(result["sources"], [])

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
        # Эти тесты проверяют резервный путь с ответами генератора.
        self.service.embedder.embed.return_value = []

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


class NoteTests(unittest.TestCase):
    def setUp(self):
        self.note = "поменять масло, когда на одометре будет 78500 км"
        self.chunks = [
            {"text": text, "metadata": {"source": name, "type": "text"}}
            for name, text in [
                ("Шины", "проверить давление в шинах на 78500 км"),
                ("Масло", self.note),
                ("Фильтр", "поменять фильтр на 80000 км"),
            ]
        ]

    def resolve(self, answer, question="На каком пробеге нужно заменить масло?"):
        from core.citations import resolve_quotes
        return resolve_quotes(answer, self.chunks, question)

    def test_reworded(self):
        for answer in ["На 78500 км нужно заменить масло.", "При пробеге 78 500 км."]:
            self.assertEqual(self.resolve(answer), (self.note, [self.chunks[1]]))

    def test_short_answer(self):
        self.assertEqual(self.resolve("78 500 км", "Когда замена масла?"),
                         (self.note, [self.chunks[1]]))

    def test_wrong_measurement(self):
        for answer in ["Заменить масло на 80000 км.", "Заменить масло на 78500 м.",
                       "Не менять масло на 78500 км.", "На 78500 км или 80000 км."]:
            self.assertEqual(self.resolve(answer)[1], [])

    def test_ambiguous_measurement(self):
        self.chunks.append({"text": "заменить масло на 78500 км",
                            "metadata": {"source": "Вторая машина", "type": "text"}})
        self.assertEqual(self.resolve("На 78500 км нужно заменить масло.")[1], [])

    def test_missing_unit(self):
        note = "заменить масло когда на одометре будет 75340"
        chunk = {"text": note, "metadata": {"source": "ТО", "type": "text"}}
        self.chunks.append(chunk)
        for answer in ["На 75340 км нужно заменить масло.", "75 340"]:
            self.assertEqual(self.resolve(answer), (note, [chunk]))
        self.assertFalse(self.resolve("Заменить масло на 75340 м.")[1])

    def test_direct_note_sources(self):
        note = "заменить масло когда на одометре будет 75340"
        new = {"text": note, "metadata": {"source": "ТО", "type": "text"}, "distance": .1}
        store = Mock(is_cosine=True)
        service = BrainService(embedder=Mock(), vectorstore=store, generator=Mock())
        store.search.return_value = [new, dict(self.chunks[2], distance=.15)]
        result = service.ask_question("Когда менять масло?")
        self.assertEqual(result["answer"], note)
        self.assertEqual(result["sources"], [dict(source="ТО", page=None, ocr=False)])
        store.search.return_value.append(dict(self.chunks[1], distance=.2))
        result = service.ask_question("На каком пробеге заменить масло?")
        self.assertEqual([s["source"] for s in result["sources"]], ["ТО", "Масло"])
        self.assertIn(self.note, result["answer"])
        self.assertIn(note, result["answer"])
        service.generator.generate_answer.assert_not_called()

import unittest
from unittest.mock import Mock

from core.service import BrainService


class PeopleTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(source="photo.jpg", file_hash="abc", user_id="42",
                         page=1, type="jpg", ocr=True)
        self.names = ["Иванова Анна Петровна", "Смирнов Павел Олегович"]
        overlap = self.names[0] + "; Смирнов"
        self.first = {
            "text": "Не прошли Студенческую оценку преподавания следующие студенты: " + overlap,
            "metadata": self.meta, "distance": 0.15,
        }
        self.second = {"text": overlap + " Павел Олегович:\nСпасибо!", "metadata": self.meta}
        self.store = Mock(is_cosine=True)
        self.store.search.return_value = [self.first]
        self.store.page_chunks.return_value = [self.second, self.first]
        self.generator = Mock()
        self.generator.generate_answer.return_value = "Нет ответа"
        self.service = BrainService(embedder=Mock(), vectorstore=self.store, generator=self.generator)
        # Эти тесты проверяют резервный путь с ответами генератора.
        self.service.embedder.embed.return_value = []

    def test_split_list(self):
        question = "напиши всех кто не прошел стунестуденческую оценку преподавателя"
        result = self.service.ask_question(question, "42")
        self.assertEqual(result["answer"].splitlines(), self.names)
        self.assertEqual(result["cited_chunks"], [self.first, self.second])
        self.assertEqual(result["sources"], [dict(source="photo.jpg", page=None, ocr=True)])
        self.store.page_chunks.assert_called_once_with(self.meta, "42")
        self.generator.generate_answer.assert_not_called()

    def test_sop_query(self):
        for question in ("кто не прошел соп", "Кто не прошёл СОП?", "Кто не прошли Соп?"):
            with self.subTest(question=question):
                result = self.service.ask_question(question, "42")
                self.assertEqual(result["answer"].splitlines(), self.names)
                self.assertEqual(result["sources"], [dict(source="photo.jpg", page=None, ocr=True)])
                query = self.service.embedder.embed_single.call_args.args[0]
                self.assertIn("студенческую оценку преподавания", query)
        self.generator.generate_answer.assert_not_called()

    def test_sop_in_document(self):
        self.first["text"] = self.first["text"].replace("Студенческую оценку преподавания", "СОП")
        result = self.service.ask_question("кто не прошел соп", "42")
        self.assertEqual(result["cited_chunks"], [self.first, self.second])

    def test_sop_preserves_constraints(self):
        for question in ("Кто прошёл СОП?", "Кто не прошёл СОП по физике?"):
            self.assertFalse(self.service.ask_question(question, "42")["found"])
        question = "Кто написал сопроводительное письмо?"
        self.service.ask_question(question, "42")
        self.service.embedder.embed_single.assert_called_with(question)

    def test_pdf_list_with_line_break(self):
        self.meta.update(type="pdf", source="list.pdf", page=2, ocr=False)
        self.first["text"] = self.first["text"].replace(" оценку", "\nоценку")
        result = self.service.ask_question("Кто не прошёл оценку преподавания?", "42")
        self.assertEqual(result["answer"].splitlines(), self.names)
        self.assertEqual(result["sources"], [dict(source="list.pdf", page=2, ocr=False)])

    def test_different_question(self):
        for question in ("Кто прошёл оценку преподавания?", "Кто не прошёл аттестацию?"):
            self.assertFalse(self.service.ask_question(question, "42")["found"])

    def test_ambiguous_continuation(self):
        other = self.second["text"].replace("Павел", "Антон")
        self.store.page_chunks.return_value.append(dict(self.second, text=other))
        result = self.service.ask_question("Кто не прошёл оценку преподавания?", "42")
        self.assertEqual(result["sources"], [])

"""Извлечение явных списков ФИО из распознанных объявлений."""

import re

_WORD = r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?"
_NAME = rf"{_WORD} +{_WORD} +{_WORD}"
_LIST = re.compile(
    rf"(?P<header>[^.!?\n:]{{5,400}}):\s*"
    rf"(?P<names>{_NAME}(?:(?:\s*[,;]\s*| +и +|\n+){_NAME})*)"
    rf"[.:!]?(?=\s*(?:\n|$))"
)


def asks_for_people(question):
    return re.search(r"\b(?:кто|кого|фио|фамилии|всех)\b", question, re.I)


_SOP = re.compile(r"\bсоп\b", re.I)
_ASSESSMENT = "студенческую оценку преподавания"


def expand_people_query(question: str) -> str:
    """Уточняем значение СОП только в вопросах о прохождении оценки."""
    if asks_for_people(question) and re.search(r"\bпрош(?:[её]л|ла|ли)\b", question, re.I):
        return _SOP.sub(_ASSESSMENT, question)
    return question


def _matches(question, header):
    def tokens(text):
        return re.findall(r"\w+", text.casefold().replace("ё", "е"))

    query, words = tokens(question), tokens(_SOP.sub(_ASSESSMENT, header))
    if ("не" in query) != ("не" in words):
        return False
    if {"прошел", "прошли", "прошла"} & set(query):
        if not {"прошел", "прошли", "прошла"} & set(words):
            return False
    ignore = {"напиши", "перечисли", "покажи", "всех", "кого", "фамилии",
              "список", "пожалуйста", "скажи", "которые", "прошел", "прошли", "прошла"}
    topics = [w for w in query if len(w) >= 4 and w not in ignore]
    # Сравниваем начала слов с разными окончаниями и допускаем лишнее
    # начало длинного слова, только если остальные слова тоже совпали.
    return bool(topics) and all(
        any(w.startswith(t[:5]) or (len(w) >= 8 and t.endswith(w)) for w in words)
        for t in topics
    ) and all(t in words for t in query if any(c.isdigit() for c in t))


def extract_people(question, chunks, continuations):
    matches = {}
    pages = {}
    for chunk in chunks:
        meta = chunk["metadata"]
        if not (meta.get("ocr") or meta.get("type") == "pdf"):
            continue
        if not (meta.get("file_hash") and meta.get("source")):
            continue
        text = chunk["text"]
        if ":" not in text or not _matches(question, text.rsplit(":", 1)[0]):
            continue
        # Старые записи не содержат номера фрагмента. Продолжение определяем
        # только по уникальному перекрытию текста на той же странице.
        parts = [chunk]
        key = (meta["file_hash"], meta["source"], meta.get("page"))
        if key not in pages:
            pages[key] = continuations(meta)
        for _ in range(3):
            options = {}
            for other in pages[key]:
                tail = other["text"]
                if tail in text:
                    continue
                for n in range(min(50, len(text), len(tail)), 15, -1):
                    if text.endswith(tail[:n]):
                        options[tail[n:]] = other
                        break
            if len(options) != 1:
                break
            extra, other = options.popitem()
            text += extra
            parts.append(other)
            if "\n" in extra:
                break
        if meta.get("type") == "pdf":
            # Сохраняем позиции символов для привязки цитаты к фрагментам.
            text = re.sub(r"(?<=\w)\n(?=[а-яё])", " ", text)
        for match in _LIST.finditer(text):
            if not _matches(question, match["header"]):
                continue
            if match.end() == len(text) and not text.endswith((".", "!", ":")):
                continue
            names = re.findall(_NAME, match["names"])
            key = (meta["source"], meta.get("page"), tuple(names))
            cited = parts if match.end() > len(chunk["text"]) else [chunk]
            matches[key] = ("\n".join(names), cited)
    if len(matches) == 1:
        return next(iter(matches.values()))
    return None

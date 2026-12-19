"""Привязка ответа к тексту документов без доверия к номерам от модели."""

import re

_FOOTER = re.compile(
    r"(?<!\S)\**источники?\**\s*:\**\s*\[?\d+\]?(?:[\s,;]+\[?\d+\]?)*[.!]?\s*\Z",
    re.IGNORECASE,
)


def _units(text: str) -> list[str]:
    return [
        " ".join(part.split())
        for part in re.split(r"\n+|(?<=[.!?])\s+", text)
        if part.strip()
    ]


def _note_measurement(text: str):
    """Единственное число и необязательная единица измерения. Пробелы в тысячах необязательны."""
    text = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", text.casefold())
    if len(re.findall(r"\d+", text)) != 1:
        return None
    match = re.search(
        r"(?<![\w+-])(\d+)(?:\s*(км|м|см|мм|л|мл|кг|г|руб|₽))?(?!\w)", text
    )
    return match.groups() if match else None


def _note_topics(text: str):
    words = re.findall(r"[а-яёa-z]+", text.casefold())
    ignore = {
        "когда",
        "каком",
        "какой",
        "сколько",
        "нужно",
        "надо",
        "будет",
        "пробеге",
        "пробег",
        "одометре",
        "менять",
        "поменять",
        "заменить",
        "замена",
        "замены",
        "через",
        "напомни",
        "пожалуйста",
    }
    return {w[:4] for w in words if len(w) >= 4 and w not in ignore}


_REPLACE = re.compile(r"\b(?:поменять|менять|заменить|замен[ауы])\b", re.IGNORECASE)


def direct_notes(question: str, chunks: list[dict]):
    """Возвращаем короткие записи целиком, сохраняя связь с источниками."""
    if not re.search(
        r"\b(?:когда|пробег\w*|одометр\w*|сколько)\b", question, re.IGNORECASE
    ):
        return None
    if re.search(r"\bне\b|\d", question, re.IGNORECASE):
        return None
    topics = _note_topics(question)
    if not topics or (len(topics) < 2 and not _REPLACE.search(question)):
        return None
    cited = []
    for chunk in chunks:
        meta = chunk["metadata"]
        text = chunk["text"].strip()
        if meta.get("type") != "text" or not meta.get("source"):
            continue
        if len(_units(text)) != 1 or not _note_measurement(text):
            continue
        if not topics <= _note_topics(text) or re.search(
            r"\bне\b", text, re.IGNORECASE
        ):
            continue
        if _REPLACE.search(question) and not _REPLACE.search(text):
            continue
        if re.search(
            r"\b(?:пробег|одометр)", question, re.IGNORECASE
        ) and not re.search(r"\b(?:пробег|одометр)|\d\s*км\b", text, re.IGNORECASE):
            continue
        cited.append(chunk)
    if not cited:
        return None
    if len(cited) == 1:
        return cited[0]["text"], cited
    lines = [f"• {chunk['text']}" for chunk in cited]
    return "Нашлось несколько подходящих записей.\n" + "\n".join(lines), cited


def _measurement_note(body, question, candidates, ambiguous):
    value = _note_measurement(body)
    if not value or len(_units(body)) != 1:
        return None
    topics = _note_topics(question)
    if not topics:
        return None
    required = topics | _note_topics(body)
    needs_replace = _REPLACE.search(question + " " + body)
    matches = []
    for unit, chunk in candidates.items():
        if chunk["metadata"].get("type") != "text":
            continue
        recorded = _note_measurement(unit)
        if (
            not recorded
            or recorded[0] != value[0]
            or not required <= _note_topics(unit)
        ):
            continue
        if (
            value[1]
            and recorded[1] != value[1]
            and not (
                recorded[1] is None
                and value[1] == "км"
                and re.search(r"\b(?:одометр|пробег)", unit, re.IGNORECASE)
            )
        ):
            continue
        if unit in ambiguous:
            return None
        if needs_replace and not _REPLACE.search(unit):
            continue
        if any(re.search(r"\bне\b", s, re.IGNORECASE) for s in (unit, body, question)):
            continue
        matches.append((unit, [chunk]))
    return matches[0] if len(matches) == 1 else None


def document_units(chunk):
    text = chunk["text"]
    if chunk["metadata"].get("ocr"):
        # Латинская l вместо единицы внутри срока. Исходный OCR остаётся
        # доступен в «Фрагментах» без изменения хранилища.
        text = re.sub(r"(?<=\d)[lI](?=\s+(?:месяц|дн|час|недел))", "1", text)
    if chunk["metadata"].get("type") == "pdf":
        # Перенос строки в PDF часто означает только границу печатной строки.
        # Сохраняем абзацы, заголовки и границы пунктов списка.
        text = re.sub(
            r"(?<=[—–,]) *\n *(?=\w)|(?<=[а-яёa-z0-9]) *\n *(?=[а-яёa-z])",
            " ",
            text,
        )
    return _units(text)


def resolve_quotes(
    answer: str, chunks: list[dict], question: str
) -> tuple[str, list[dict]]:
    """Требуем совпадения всех цитат. Подстрока может потерять отрицание."""
    body = _FOOTER.sub("", answer).strip()
    candidates = {}
    ambiguous = set()
    for chunk in chunks:
        if not chunk["metadata"].get("source"):
            continue
        for unit in document_units(chunk):
            previous = candidates.setdefault(unit, chunk)
            if any(
                previous["metadata"].get(k) != chunk["metadata"].get(k)
                for k in ("source", "page")
            ):
                ambiguous.add(unit)

    def terms(text):
        return set(re.findall(r"\w+", text.casefold()))

    words = {w for w in terms(question) if len(w) >= 4}
    words -= {"когда", "какой", "какая", "какие", "сколько", "какое", "чему"}
    available = words.intersection(terms(" ".join(candidates)))

    # При пересказе показываем саму заметку, а не сгенерированный текст.
    if body not in candidates:
        note = _measurement_note(body, question, candidates, ambiguous)
        if note:
            return note

    # Короткий ответ раскрываем до исходного предложения вместе с контекстом.
    phrase = " ".join(body.split()).rstrip(".")
    if body not in candidates and phrase and len(_units(body)) == 1:
        pattern = re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE)
        matches = [unit for unit in candidates if pattern.search(unit)]
        if (
            len(matches) == 1
            and matches[0] not in ambiguous
            and available
            and available <= terms(matches[0])
        ):
            return matches[0], [candidates[matches[0]]]

    cited = []
    for line in body.splitlines():
        line = line.strip().removeprefix("- ").removeprefix("> ").strip()
        if not line:
            continue
        if line.startswith("«") and line.endswith("»"):
            line = line[1:-1]
        for unit in _units(line):
            chunk = candidates.get(unit)
            if chunk is None or unit in ambiguous:
                return body, []
            if chunk not in cited:
                cited.append(chunk)
    if not available <= terms(body):
        return body, []
    return body, cited

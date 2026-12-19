"""Выбор цитаты вместе с исходным фрагментом до генерации ответа."""

import re
from dataclasses import dataclass

from core.citations import document_units

_STOP = {
    "кто",
    "где",
    "когда",
    "сколько",
    "какой",
    "какая",
    "какое",
    "какие",
    "каком",
    "какую",
    "каких",
    "который",
    "которой",
    "чего",
    "чему",
    "как",
    "чем",
    "стоит",
    "нужно",
    "надо",
    "напиши",
    "скажи",
    "покажи",
    "назови",
    "пожалуйста",
}
_QUOTED = re.compile(r'«([^»]+)»|"([^"]+)"')
# Расстояние между вопросом и предложением для нормализованных векторов E5.
MAX_SENTENCE_DISTANCE = 0.21
MIN_MARGIN = 0.012


def _terms(text):
    words = re.findall(r"\w+", text.lower().replace("ё", "е"))
    return [
        w if any(c.isdigit() for c in w) else w[:4]
        for w in words
        if w not in _STOP and (len(w) >= 3 or w.isdigit())
    ]


@dataclass(frozen=True)
class Evidence:
    quote: str
    chunk: dict
    rank: int


def select_evidence(question, chunks, query_vector, embedder):
    """Для простого фактического вопроса выбираем одну исходную строку.

    Название в кавычках проверяем по документу, остальные условия по
    фрагменту. Если вопрос составной или выбор неясен, оставляем его модели.
    """
    if not re.search(r"\b(?:кто|где|когда|сколько|как\w*)\b", question, re.IGNORECASE):
        return None
    if re.search(r"\b(?:и|или|не|все|всех|сравни|почему)\b", question, re.IGNORECASE):
        return None
    titles = [a or b for a, b in _QUOTED.findall(question)]
    terms = _terms(_QUOTED.sub(" ", question))
    if not terms:
        return None
    scope = {}
    for chunk in chunks:
        name = chunk["metadata"].get("source")
        scope.setdefault(name, []).append(chunk["text"].casefold())

    candidates = []
    seen = set()
    for rank, chunk in enumerate(chunks):
        meta = chunk["metadata"]
        name = meta.get("source")
        if not name or any(
            not any(t.casefold() in text for text in scope[name]) for t in titles
        ):
            continue
        context = set(_terms(chunk["text"]))
        # Уточнение перед названием («проекта …») может находиться на
        # титульной странице. Не переносим остальные условия между страницами.
        for title in titles:
            for text in scope[name]:
                prefix, found, _ = text.partition(title.casefold())
                if found:
                    context.update(_terms(prefix)[-1:])
        if not set(terms) <= context:
            continue
        for line in document_units(chunk):
            words = set(_terms(line))
            # У заголовка обычно нет собственного значения или сказуемого.
            if not words.difference(terms) or len(line.split()) < 3:
                continue
            if not re.search(r"[.!?]$|[\d:|—]", line) and len(line.split()) < 5:
                continue
            if terms[0] not in words or not all(
                t in words for t in terms if t.isdigit()
            ):
                continue
            key = (name, meta.get("page"), line)
            if key not in seen:
                candidates.append(Evidence(line, chunk, rank))
                seen.add(key)
    if not candidates:
        return None

    vectors = embedder.embed([c.quote for c in candidates])
    scores = []
    for item, vector in zip(candidates, vectors):
        distance = 1 - sum(x * y for x, y in zip(query_vector, vector))
        words = set(_terms(item.quote))
        # Первое содержательное слово обычно обозначает запрошенную роль
        # или величину. Ранг фрагмента уже учитывает оценки пользователя.
        score = distance + 0.008 * item.rank
        score -= 0.012 * len(set(terms) & words)
        scores.append((score, distance, item))
    scores.sort(key=lambda row: row[0])
    if not scores:
        return None
    score, distance, best = scores[0]
    if distance > MAX_SENTENCE_DISTANCE:
        return None
    if len(scores) > 1 and scores[1][0] - score < MIN_MARGIN:
        return None
    if any(other.quote == best.quote for _, _, other in scores[1:]):
        return None
    return best

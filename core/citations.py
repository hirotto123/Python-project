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


def resolve_quotes(answer: str, chunks: list[dict], question: str) -> tuple[str, list[dict]]:
    """Требуем совпадения всех цитат. Подстрока может потерять отрицание."""
    body = _FOOTER.sub("", answer).strip()
    candidates = {}
    ambiguous = set()
    for chunk in chunks:
        if not chunk["metadata"].get("source"):
            continue
        text = chunk["text"]
        if chunk["metadata"].get("type") == "pdf":
            # Перенос строки в PDF часто означает только границу печатной строки.
            # Сохраняем абзацы, заголовки и границы пунктов списка.
            text = re.sub(
                r"(?<=[—–,]) *\n *(?=\w)|(?<=[а-яёa-z0-9]) *\n *(?=[а-яёa-z])",
                " ", text,
            )
        for unit in _units(text):
            previous = candidates.setdefault(unit, chunk)
            if any(previous["metadata"].get(k) != chunk["metadata"].get(k)
                   for k in ("source", "page")):
                ambiguous.add(unit)

    def terms(text):
        return set(re.findall(r"\w+", text.casefold()))

    words = {w for w in terms(question) if len(w) >= 4}
    words -= {"когда", "какой", "какая", "какие", "сколько", "какое", "чему"}
    available = words.intersection(terms(" ".join(candidates)))

    # Короткий ответ раскрываем до исходного предложения вместе с контекстом.
    phrase = " ".join(body.split()).rstrip(".")
    if body not in candidates and phrase and len(_units(body)) == 1:
        pattern = re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.I)
        matches = [unit for unit in candidates if pattern.search(unit)]
        if len(matches) == 1 and matches[0] not in ambiguous:
            if available and available <= terms(matches[0]):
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

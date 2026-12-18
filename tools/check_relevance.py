"""Подбор порога релевантности на своих документах.

Запуск из корня проекта (генератор Qwen не грузится, только эмбеддер и база):

    python -m tools.check_relevance --good "вопрос по документам" ... --bad "вопрос не по теме" ...

--good: вопросы, ответ на которые ЕСТЬ в твоих файлах.
--bad:  вопросы, ответа на которые в файлах НЕТ (погода, рецепты и т.п.).
Скрипт покажет расстояние до лучшего чанка для каждого вопроса и предложит порог
между двумя группами. Без аргументов запускается интерактивный режим.
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from core.embedder import Embedder  # noqa: E402
from core.service import DEFAULT_MAX_DISTANCE, DEFAULT_CHROMA_DIR  # noqa: E402
from core.vectorstore import VectorStore  # noqa: E402


def best_distance(store, embedder, question, user_id, top_k, verbose):
    results = store.search(
        embedder.embed_single(question), top_k=top_k, user_id=user_id
    )
    if verbose:
        print(f"\n? {question}")
        for r in results:
            meta = r["metadata"]
            snippet = r["text"][:70].replace("\n", " ")
            print(f"   {r['distance']:.3f}  {meta.get('source')}: {snippet!r}")
    return results[0]["distance"] if results else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--good", nargs="*", default=[], help="вопросы, ответ на которые есть в файлах")
    parser.add_argument("--bad", nargs="*", default=[], help="вопросы не по теме")
    parser.add_argument("--user-id", default=None, help="id пользователя Telegram (по умолчанию: вся база)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--path", default=str(DEFAULT_CHROMA_DIR))
    args = parser.parse_args()

    store = VectorStore(persist_directory=args.path)
    if not store.is_cosine:
        sys.exit("Коллекция не в cosine. Сначала: python -m tools.migrate_to_cosine")
    if store.count() == 0:
        sys.exit("База пуста: сначала загрузи файлы.")
    embedder = Embedder()

    if not args.good and not args.bad:
        print(f"Интерактивный режим (текущий порог {DEFAULT_MAX_DISTANCE}). Пустая строка = выход.")
        while True:
            q = input("\nВопрос: ").strip()
            if not q:
                return
            best_distance(store, embedder, q, args.user_id, args.top_k, verbose=True)

    good = [best_distance(store, embedder, q, args.user_id, args.top_k, True) for q in args.good]
    bad = [best_distance(store, embedder, q, args.user_id, args.top_k, True) for q in args.bad]
    good = [d for d in good if d is not None]
    bad = [d for d in bad if d is not None]

    print("\n=== Итог (расстояние до лучшего чанка) ===")
    if good:
        print(f"Вопросы по теме:    от {min(good):.3f} до {max(good):.3f}")
    if bad:
        print(f"Вопросы не по теме: от {min(bad):.3f} до {max(bad):.3f}")
    if good and bad:
        if max(good) < min(bad):
            print(f"\nГруппы разделяются. Рекомендуемый порог: MAX_DISTANCE={(max(good) + min(bad)) / 2:.2f}")
        else:
            print(
                f"\nГруппы пересекаются (худший «по теме» {max(good):.3f} >= лучший «не по теме» {min(bad):.3f}). "
                f"Выбери порог чуть выше {max(good):.2f}, если хуже терпеть пропуски, чем лишние ответы, "
                f"или ниже {min(bad):.2f}, если наоборот. Добавь больше примеров."
            )
    print("\nЗадать порог: переменная MAX_DISTANCE в .env")


if __name__ == "__main__":
    main()

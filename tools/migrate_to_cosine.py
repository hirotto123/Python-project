"""Перенос существующей базы на косинусную метрику без повторной загрузки файлов.

Метрику уже созданной коллекции Chroma изменить нельзя, но векторы хранятся в
самой базе, так что пересчитывать эмбеддинги не нужно: данные копируются в новую
коллекцию с метрикой cosine.

ВАЖНО: останови бота перед запуском.

    python -m tools.migrate_to_cosine

Перед миграцией папка базы копируется в chroma_db_backup_<время>. Старая коллекция
удаляется только после того, как новая создана и число записей сошлось.
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import chromadb

sys.path.append(str(Path(__file__).resolve().parent.parent))

from core.service import DEFAULT_CHROMA_DIR  # noqa: E402
from core.vectorstore import DISTANCE_SPACE  # noqa: E402

BATCH = 500


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--path", default=str(DEFAULT_CHROMA_DIR))
    parser.add_argument("--collection", default="my_brain")
    args = parser.parse_args()

    db_path = Path(args.path)
    if not db_path.exists():
        sys.exit(f"Папка базы не найдена: {db_path}")

    client = chromadb.PersistentClient(path=str(db_path))
    try:
        old = client.get_collection(args.collection)
    except Exception:
        sys.exit(f"Коллекция {args.collection!r} не найдена: мигрировать нечего.")

    if (old.metadata or {}).get("hnsw:space") == DISTANCE_SPACE:
        print("Коллекция уже в cosine, ничего делать не нужно.")
        return

    total = old.count()
    backup = db_path.with_name(f"{db_path.name}_backup_{datetime.now():%Y%m%d_%H%M%S}")
    shutil.copytree(db_path, backup)
    print(f"Резервная копия: {backup}")

    tmp_name = f"{args.collection}__cosine_tmp"
    try:
        client.delete_collection(tmp_name)  # остаток от прерванного запуска
    except Exception:
        pass
    new = client.create_collection(tmp_name, metadata={"hnsw:space": DISTANCE_SPACE})

    copied = 0
    while copied < total:
        batch = old.get(
            limit=BATCH, offset=copied, include=["documents", "embeddings", "metadatas"]
        )
        if not batch["ids"]:
            break
        new.add(
            ids=batch["ids"],
            documents=batch["documents"],
            embeddings=[list(map(float, e)) for e in batch["embeddings"]],
            metadatas=batch["metadatas"],
        )
        copied += len(batch["ids"])
        print(f"  скопировано {copied}/{total}")

    if new.count() != total:
        client.delete_collection(tmp_name)
        sys.exit(f"Число записей не сошлось ({new.count()} из {total}). Старая база не тронута.")

    client.delete_collection(args.collection)
    new.modify(name=args.collection)
    final = client.get_collection(args.collection)
    print(f"Готово: {final.count()} записей, метрика {final.metadata.get('hnsw:space')}.")
    print("Можно запускать бота. Если что-то пошло не так, верни папку из резервной копии.")


if __name__ == "__main__":
    main()

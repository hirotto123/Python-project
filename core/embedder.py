from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        print(f"Загрузка модели {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Модель загружена!")

    def embed(
        self, texts: list[str], is_query: bool = False, batch_size: int = 32
    ) -> list[list[float]]:
        if not texts:
            return []
        prefix = "query: " if is_query else "passage: "
        texts = [prefix + t for t in texts]
        embeddings = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True
        )
        return embeddings.tolist()

    def embed_single(self, text: str, is_query: bool = True) -> list[float]:
        return self.embed([text], is_query=is_query)[0]


if __name__ == "__main__":
    embedder = Embedder()

    texts = [
        "Машина едет по дороге",
        "Автомобиль движется по трассе",
        "Яблоко красное и сладкое",
    ]

    embeddings = embedder.embed(texts)

    print(f"Количество векторов: {len(embeddings)}")
    print(f"Длина первого вектора: {len(embeddings[0])}")
    print(f"Первые 5 чисел: {embeddings[0][:5]}")

    single = embedder.embed_single("Тест")
    print(f"Длина одиночного вектора: {len(single)}")

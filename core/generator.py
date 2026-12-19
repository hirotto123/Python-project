from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Generator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        print(f"Загрузка модели {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto"
        )
        print("Модель загружена!")

    def _format_context(self, chunks: list[dict[str, Any]]) -> str:
        context = ""
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("metadata", {}).get("source", "неизвестно")
            context += f"[{i}] Источник: {source}\n{chunk['text']}\n\n"
        return context

    def generate_answer(self, query: str, context_chunks: list[dict[str, Any]]) -> str:
        context = self._format_context(context_chunks)

        system_prompt = """Найди ответ на вопрос в документах. Скопируй дословно только те полные предложения или строки, которые отвечают на вопрос. Каждую цитату пиши с новой строки. Не добавляй пояснений, номеров и названий источников. Если ответа нет, напиши только «В предоставленных документах нет ответа на этот вопрос»."""

        user_prompt = f"""Контекст:
{context}

Вопрос: {query}

Ответ:"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs, max_new_tokens=512, do_sample=False
        )

        generated_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[
            0
        ]
        return response

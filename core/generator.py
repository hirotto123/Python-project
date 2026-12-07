from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Any
import torch

class Generator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        print(f"Загрузка модели {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        print("Модель загружена!")
    
    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        context = ""
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get('metadata', {}).get('source', 'неизвестно')
            context += f"[{i}] Источник: {source}\n{chunk['text']}\n\n"
        return context
    
    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        context = self._format_context(context_chunks)
        
        system_prompt = """Ты ассистент, который отвечает на вопросы ТОЛЬКО на основе предоставленного контекста.
Правила:
1. Используй только информацию из контекста.
2. Если ответа нет в контексте, скажи "В предоставленных документах нет ответа на этот вопрос".
3. Не придумывай информацию.
4. Отвечай на русском языке.
5. Будь краток и конкретен."""
        
        user_prompt = f"""Контекст:
{context}

Вопрос: {query}

Ответ:"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=512,
            temperature=0.2,
            do_sample=True
        )
        
        generated_ids = [
            output_ids[len(input_ids):] 
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response


if __name__ == "__main__":
    generator = Generator()
    
    query = "Что такое Python?"
    context_chunks = [
        {"text": "Python - это высокоуровневый язык программирования", "metadata": {"source": "test.txt"}},
        {"text": "Python создан Гвидо ван Россумом в 1991 году", "metadata": {"source": "test.txt"}}
    ]
    
    answer = generator.generate_answer(query, context_chunks)
    print(f"\nВопрос: {query}")
    print(f"Ответ: {answer}")
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import torch

def load_llama(model_name: str, device='cpu'):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, device_map="auto")
    return tokenizer, model

def generate_answer(tokenizer, model, question: str, context_chunks: list[str], max_new_tokens: int = 128):
    # Combine context chunks into a prompt
    context = "\n\n".join(context_chunks)
    prompt = f"You are a helpful assistant. Use the following context to answer the question. If the answer is not contained, reply that you don’t know.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    generation_config = GenerationConfig(max_new_tokens=max_new_tokens, temperature=0.0, top_p=0.9)
    outputs = model.generate(**inputs, generation_config=generation_config)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

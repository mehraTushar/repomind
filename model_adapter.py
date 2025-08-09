# model_adapter.py

from langchain_community.llms import Ollama

def call_model_ollama(prompt: str, model: str = "llama3.2", temperature: float = 0.1, max_tokens: int = 512) -> str:
    llm = Ollama(
        model=model,
        temperature=temperature,
    )

    return llm.invoke(prompt)

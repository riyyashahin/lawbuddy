import os
from langchain_ollama import ChatOllama

def get_llm():
    model = os.getenv(
        "OLLAMA_MODEL",
        "llama3.2:3b",
    )

    base_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    )

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
    )
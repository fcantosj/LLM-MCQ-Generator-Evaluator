import os
import logging
from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)


def get_llm(temperature: float = 0.7) -> ChatOllama:
    """Instantiate and return an Ollama-backed LLM from environment variables."""
    model_name = os.getenv("LLAMA_MODEL_NAME", "llama3.1:8b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    logger.info("LLM provider initialised: model=%s", model_name)
    return ChatOllama(model=model_name, base_url=base_url, temperature=temperature)

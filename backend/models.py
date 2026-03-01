from langchain_openai import ChatOpenAI
from backend.config import get_settings


def get_llm(model: str = "gpt-4o-mini", temperature: float = 0.0) -> ChatOpenAI:
    """Factory function to create LLM client."""
    settings = get_settings()
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=settings.openai_api_key,
    )


def get_extraction_llm() -> ChatOpenAI:
    """LLM configured for structured extraction tasks."""
    return get_llm(model="gpt-4o-mini", temperature=0.0)


def get_synthesis_llm() -> ChatOpenAI:
    """LLM configured for synthesis and generation tasks."""
    return get_llm(model="gpt-4o-mini", temperature=0.3)

from app.services.llm.gemini_service import GeminiService


def get_llm_service() -> GeminiService:
    """Return the configured LLM service."""

    return GeminiService()

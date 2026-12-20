
from google import genai
from google.genai import errors

from app.core.config import settings


class GeminiService:
    """Handles communication with the Gemini API."""

    def __init__(self):
        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.model = settings.GEMINI_MODEL
        self.client = genai.Client(
            api_key=settings.GEMINI_API_KEY
        )

    async def generate_text(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        try:
            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
            )

            if not response.text:
                raise RuntimeError("Gemini returned an empty response.")

            return response.text

        except errors.APIError as exc:
            if exc.code == 503:
                raise RuntimeError(
                    "Gemini is temporarily overloaded. "
                    "Please try again shortly."
                ) from exc

            if exc.code == 429:
                raise RuntimeError(
                    "Gemini API rate limit reached. "
                    "Please try again later."
                ) from exc

            raise RuntimeError(
                f"Gemini API request failed (HTTP {exc.code})."
            ) from exc

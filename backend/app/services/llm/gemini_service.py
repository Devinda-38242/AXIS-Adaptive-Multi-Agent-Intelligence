import asyncio
import random

from google import genai
from google.genai import errors
from google.genai import types
from pydantic import BaseModel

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

        max_attempts = 3

        for attempt in range(max_attempts):
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )

                if not response.text:
                    raise RuntimeError(
                        "Gemini returned an empty response."
                    )

                return response.text

            except errors.APIError as exc:
                if exc.code == 503 and attempt < max_attempts - 1:
                    delay = (2 ** attempt) + random.uniform(0, 0.5)
                    await asyncio.sleep(delay)
                    continue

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

        raise RuntimeError(
            "Gemini request failed after multiple attempts."
        )

    async def generate_structured_json(
        self,
        prompt: str,
        response_schema: type[BaseModel],
        model: str | None = None,
    ) -> str:
        """Request schema-constrained JSON output from Gemini."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        target_model = model.strip() if model and model.strip() else self.model
        max_attempts = 3

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.1,
        )

        for attempt in range(max_attempts):
            try:
                response = await self.client.aio.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=config,
                )

                if not response.text:
                    raise RuntimeError(
                        "Gemini returned an empty structured response."
                    )

                return response.text

            except errors.APIError as exc:
                if exc.code == 503 and attempt < max_attempts - 1:
                    delay = (2 ** attempt) + random.uniform(0, 0.5)
                    await asyncio.sleep(delay)
                    continue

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

        raise RuntimeError(
            "Gemini structured request failed after multiple attempts."
        )

    async def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Generate Gemini embeddings for document or query text."""

        if not texts:
            raise ValueError("Embedding input cannot be empty.")

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Embedding text cannot be empty.")

        allowed_task_types = {
            "RETRIEVAL_DOCUMENT",
            "RETRIEVAL_QUERY",
        }

        if task_type not in allowed_task_types:
            raise ValueError("Invalid embedding task type.")

        try:
            response = await self.client.aio.models.embed_content(
                model=settings.GEMINI_EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=settings.GEMINI_EMBEDDING_DIMENSIONS,
                ),
            )

            embeddings = response.embeddings if response else None

            if not embeddings:
                raise RuntimeError("Gemini returned no embeddings.")

            if len(embeddings) != len(texts):
                raise RuntimeError(
                    "Gemini returned an unexpected number of embeddings."
                )

            vectors = []

            for embedding in embeddings:
                values = embedding.values if embedding else None

                if not values:
                    raise RuntimeError(
                        "Gemini returned an invalid embedding."
                    )

                vectors.append([float(value) for value in values])

            return vectors

        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Gemini embedding generation failed: {exc}"
            ) from exc
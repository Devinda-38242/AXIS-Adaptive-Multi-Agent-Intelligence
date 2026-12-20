
import asyncio

from app.services.llm import get_llm_service


async def main():
    gemini = get_llm_service()

    print("Testing AXIS Gemini connection...")

    response = await gemini.generate_text(
        "Reply with exactly: AXIS Gemini connection successful!"
    )

    print("\nGemini response:")
    print(response)


if __name__ == "__main__":
    asyncio.run(main())

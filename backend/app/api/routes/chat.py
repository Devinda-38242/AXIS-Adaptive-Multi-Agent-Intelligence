
from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.llm import get_llm_service
from app.core.config import settings


router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat_with_axis(request: ChatRequest):
    """
    Receive a user message and generate a response using Gemini.
    """

    try:
        llm = get_llm_service()

        response = await llm.generate_text(request.message)

        return ChatResponse(
            response=response,
            model=settings.GEMINI_MODEL,
            status="success",
        )

    except ValueError:
        raise HTTPException(
            status_code=500,
            detail="AI service configuration is incomplete.",
        )

    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="AI service is temporarily unavailable. Please try again.",
        )

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import User
from app.db.session import get_db
from app.schemas.auth import (
    CsrfTokenResponse,
    LoginRequest,
    RegisterRequest,
    UserResponse,
)
from app.security.auth import (
    CSRF_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    authenticate_user,
    create_csrf_token,
    create_session,
    get_current_user,
    register_user,
    require_csrf,
    revoke_session,
)

router = APIRouter()


def _set_session_cookie(response: Response, raw_token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=settings.AUTH_SESSION_TTL_HOURS * 60 * 60,
        httponly=True,
        secure=settings.AUTH_COOKIE_SECURE,
        samesite="lax",
        path="/",
    )


def _set_csrf_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=token,
        max_age=settings.AUTH_SESSION_TTL_HOURS * 60 * 60,
        httponly=False,
        secure=settings.AUTH_COOKIE_SECURE,
        samesite="lax",
        path="/",
    )


def _public_user(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        created_at=user.created_at,
    )


@router.get("/csrf", response_model=CsrfTokenResponse)
async def get_csrf_token(response: Response) -> CsrfTokenResponse:
    token = create_csrf_token()
    _set_csrf_cookie(response, token)
    response.headers["Cache-Control"] = "no-store"
    return CsrfTokenResponse(csrf_token=token)


@router.post("/register", response_model=UserResponse, status_code=201, dependencies=[Depends(require_csrf)])
def register(
    payload: RegisterRequest,
    response: Response,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
) -> UserResponse:
    try:
        user, raw_token, _expires_at = register_user(
            db,
            email=payload.email,
            full_name=payload.full_name,
            password=payload.password,
        )
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail="Unable to create an account with these details.",
        ) from exc
    _set_session_cookie(response, raw_token)
    response.headers["Cache-Control"] = "no-store"
    return _public_user(user)


@router.post("/login", response_model=UserResponse, dependencies=[Depends(require_csrf)])
def login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
) -> UserResponse:
    user = authenticate_user(db, email=payload.email, password=payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    raw_token, _expires_at = create_session(db, user)
    _set_session_cookie(response, raw_token)
    response.headers["Cache-Control"] = "no-store"
    return _public_user(user)


@router.get("/me", response_model=UserResponse)
async def current_user(
    response: Response,
    user: User = Depends(get_current_user),  # noqa: B008 - FastAPI dependency injection.
) -> UserResponse:
    response.headers["Cache-Control"] = "no-store"
    return _public_user(user)


@router.post("/logout", status_code=204, dependencies=[Depends(require_csrf)])
async def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),  # noqa: B008 - FastAPI dependency injection.
) -> Response:
    revoke_session(db, request.cookies.get(SESSION_COOKIE_NAME))
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        secure=settings.AUTH_COOKIE_SECURE,
        httponly=True,
        samesite="lax",
    )
    response.headers["Cache-Control"] = "no-store"
    response.status_code = 204
    return response

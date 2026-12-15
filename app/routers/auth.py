from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.deps import get_current_user, get_db, get_rag, get_tokens
from app.models import User
from app.rag.pipeline import RagService
from app.schemas import RegisterRequest, TokenOut, UserOut
from app.security import TokenService, hash_password, verify_password_or_dummy

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    if not request.app.state.settings.allow_registration:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Registration is disabled")
    email = body.email.lower()
    user = User(email=email, password_hash=hash_password(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    db.refresh(user)
    return user


@router.post("/login", response_model=TokenOut)
def login(
    request: Request,
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
    tokens: TokenService = Depends(get_tokens),
):
    email = form.username.lower().strip()
    limiter = request.app.state.login_limiter
    key = f"{request.client.host if request.client else 'unknown'}|{email}"
    if limiter.is_blocked(key):
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "Too many failed attempts. Try again later."
        )
    user = db.scalar(select(User).where(func.lower(User.email) == email))
    if not verify_password_or_dummy(form.password, user.password_hash if user else None):
        limiter.record_failure(key)
        # Same message whether the email exists or not (no account enumeration).
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    limiter.reset(key)
    token, expires = tokens.create(user.id)
    return TokenOut(access_token=token, expires_in=expires)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_account(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    rag: RagService = Depends(get_rag),
):
    """Delete the account, every document, every vector and all chat history."""
    rag.delete_user(db, user)

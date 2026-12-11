from __future__ import annotations

from collections.abc import Iterator

from fastapi import Depends, Header, HTTPException
from sqlalchemy.orm import Session

from backend.app.db import SessionLocal, User
from backend.app.security import read_token


def db() -> Iterator[Session]:
    with SessionLocal() as s:
        yield s


def current_user(authorization: str = Header(default=""), s: Session = Depends(db)) -> User:
    tok = read_token(authorization.removeprefix("Bearer ").strip())
    user = s.get(User, tok["uid"]) if tok else None
    if user is None:
        raise HTTPException(401, "Sign in again: your session is missing or has expired.")
    return user


def customer(user: User = Depends(current_user)) -> User:
    if user.role != "customer":
        raise HTTPException(403, "This page is for customers.")
    return user


def staff(user: User = Depends(current_user)) -> User:
    if user.role not in ("agent", "supervisor"):
        raise HTTPException(403, "This page is for support staff.")
    return user


def tutor(user: User = Depends(current_user)) -> User:
    if user.role not in ("tutor", "supervisor"):
        raise HTTPException(403, "Coaching is for tutor and supervisor accounts.")
    return user


def supervisor(user: User = Depends(current_user)) -> User:
    if user.role != "supervisor":
        raise HTTPException(403, "Only supervisors can do this.")
    return user

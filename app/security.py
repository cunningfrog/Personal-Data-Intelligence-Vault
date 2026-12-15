"""Password hashing, JWT access tokens, encryption at rest and a small login rate limiter."""

from __future__ import annotations

import base64
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

JWT_ALGORITHM = "HS256"


# ---------------------------------------------------------------- passwords
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except ValueError:
        return False


# A real hash used to equalise timing when the email does not exist.
_DUMMY_HASH = hash_password("timing-equaliser-password")


def verify_password_or_dummy(password: str, password_hash: str | None) -> bool:
    if password_hash is None:
        verify_password(password, _DUMMY_HASH)
        return False
    return verify_password(password, password_hash)


# ---------------------------------------------------------------- keys
def _derive(secret: str, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(
        secret.encode("utf-8")
    )


class TokenService:
    def __init__(self, secret_key: str, expire_minutes: int):
        self._key = _derive(secret_key, b"pdiv-jwt-signing")
        self._expire = timedelta(minutes=expire_minutes)

    def create(self, user_id: uuid.UUID) -> tuple[str, int]:
        now = datetime.now(timezone.utc)
        payload = {"sub": str(user_id), "iat": now, "exp": now + self._expire, "type": "access"}
        return jwt.encode(payload, self._key, algorithm=JWT_ALGORITHM), int(
            self._expire.total_seconds()
        )

    def decode(self, token: str) -> uuid.UUID | None:
        try:
            payload = jwt.decode(
                token, self._key, algorithms=[JWT_ALGORITHM], options={"require": ["exp", "sub"]}
            )
            if payload.get("type") != "access":
                return None
            return uuid.UUID(payload["sub"])
        except (jwt.PyJWTError, ValueError, KeyError):
            return None


class Cipher:
    """Fernet (AES-128-CBC + HMAC-SHA256) encryption for document text and chat history."""

    def __init__(self, secret_key: str, encryption_key: str | None = None):
        key = (
            encryption_key.encode("ascii")
            if encryption_key
            else base64.urlsafe_b64encode(_derive(secret_key, b"pdiv-data-encryption"))
        )
        self._fernet = Fernet(key)

    def encrypt(self, text: str) -> bytes:
        return self._fernet.encrypt(text.encode("utf-8"))

    def decrypt(self, blob: bytes) -> str:
        try:
            return self._fernet.decrypt(bytes(blob)).decode("utf-8")
        except InvalidToken as exc:  # wrong key or tampered data
            raise ValueError("Could not decrypt stored data (wrong ENCRYPTION_KEY?)") from exc


# ---------------------------------------------------------------- rate limiting
class LoginRateLimiter:
    """In-memory sliding window of failed logins per key. Fine for one instance;
    swap for Redis when running several replicas."""

    def __init__(self, max_failures: int, window_seconds: int):
        self.max_failures = max_failures
        self.window = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._events[key]
        while q and now - q[0] > self.window:
            q.popleft()
        return q

    def is_blocked(self, key: str) -> bool:
        with self._lock:
            return len(self._prune(key, time.monotonic())) >= self.max_failures

    def record_failure(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            self._prune(key, now).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)

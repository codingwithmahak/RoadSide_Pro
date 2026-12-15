"""Clerk JWT verification, user lookup, and auth helpers for FastAPI."""

from __future__ import annotations

import base64
import os
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

import jwt
import requests
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Request, status
from jwt import PyJWKClient

from backend.logger import get_logger

ROOT_DIR = Path(__file__).resolve().parent.parent
logger = get_logger("roadside_pro.auth")

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)


def check_rate_limit(key: str, max_requests: int = 12, window_seconds: int = 60) -> bool:
    """Thread-safe sliding-window rate limiter. Returns True if allowed, False if throttled."""
    now = time.monotonic()
    cutoff = now - window_seconds
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= max_requests:
            return False
        bucket.append(now)
        return True


def _load_env() -> None:
    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _get_secret_or_env(key: str) -> str:
    _load_env()
    val = os.environ.get(key, "").strip()
    if not val:
        try:
            import streamlit as st
            if key in st.secrets:
                val = str(st.secrets[key]).strip()
        except Exception:
            pass
    return val


def get_clerk_publishable_key() -> str:
    val = (
        _get_secret_or_env("CLERK_PUBLISHABLE_KEY")
        or _get_secret_or_env("NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY")
    )
    if "replace_with" in val:
        return ""
    return val


def get_clerk_secret_key() -> str:
    val = _get_secret_or_env("CLERK_SECRET_KEY")
    if "replace_with" in val:
        return ""
    return val


def is_clerk_configured() -> bool:
    pk = get_clerk_publishable_key()
    sk = get_clerk_secret_key()
    return pk.startswith("pk_") and sk.startswith("sk_")


def derive_frontend_api(publishable_key: str) -> str:
    """Decode Clerk frontend API host from a pk_test_... / pk_live_... key."""
    if not publishable_key or "_" not in publishable_key:
        return ""
    parts = publishable_key.split("_", 2)
    if len(parts) < 3:
        return ""
    encoded = parts[2]
    # Add base64 padding if needed
    padded = encoded + "=" * (-len(encoded) % 4)
    try:
        decoded = base64.b64decode(padded).decode("utf-8").rstrip("$").strip()
        return decoded
    except Exception:
        return ""


@lru_cache(maxsize=4)
def _get_jwk_client(jwks_url: str) -> PyJWKClient:
    return PyJWKClient(jwks_url, cache_keys=True)


def verify_clerk_token(token: str) -> Dict[str, Any]:
    """Cryptographically verify a Clerk session JWT using Clerk's JWKS endpoint."""
    pk = get_clerk_publishable_key()
    frontend_api = os.environ.get("CLERK_FRONTEND_API", "").strip() or derive_frontend_api(pk)
    if not frontend_api:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Clerk frontend API could not be derived from CLERK_PUBLISHABLE_KEY.",
        )

    jwks_url = f"https://{frontend_api}/.well-known/jwks.json"
    try:
        jwk_client = _get_jwk_client(jwks_url)
        signing_key = jwk_client.get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            leeway=30,
            options={"verify_aud": False},
        )
        return payload
    except jwt.ExpiredSignatureError as exc:
        logger.warning("Expired Clerk session token presented")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please sign in again.",
        ) from exc
    except Exception as exc:
        logger.warning("Clerk token verification failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
        ) from exc


def fetch_clerk_user_profile(user_id: str) -> Dict[str, Any]:
    """Fetch user display name, email, and avatar from Clerk Backend API."""
    sk = get_clerk_secret_key()
    if not sk or not user_id:
        return {"id": user_id, "email": "", "name": "Authenticated User", "image_url": ""}
    try:
        resp = requests.get(
            f"https://api.clerk.com/v1/users/{user_id}",
            headers={"Authorization": f"Bearer {sk}"},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            emails = data.get("email_addresses") or []
            primary_id = data.get("primary_email_address_id")
            email = ""
            for e in emails:
                if e.get("id") == primary_id:
                    email = e.get("email_address", "")
                    break
            if not email and emails:
                email = emails[0].get("email_address", "")
            first = data.get("first_name") or ""
            last = data.get("last_name") or ""
            full_name = f"{first} {last}".strip() or data.get("username") or email or "Authenticated User"
            return {
                "id": user_id,
                "email": email,
                "name": full_name,
                "image_url": data.get("image_url", ""),
            }
    except Exception:
        pass
    return {"id": user_id, "email": "", "name": "Authenticated User", "image_url": ""}


def _mint_clerk_session_token(user_id: str, sk: str) -> Tuple[bool, str, Optional[str]]:
    headers = {"Authorization": f"Bearer {sk}", "Content-Type": "application/json"}
    s_resp = requests.post(
        "https://api.clerk.com/v1/sessions",
        headers=headers,
        json={"user_id": user_id},
        timeout=8,
    )
    if s_resp.status_code not in (200, 201):
        return False, "Could not create Clerk session.", None
    session_id = s_resp.json().get("id")
    t_resp = requests.post(
        f"https://api.clerk.com/v1/sessions/{session_id}/tokens",
        headers=headers,
        json={},
        timeout=8,
    )
    if t_resp.status_code not in (200, 201):
        return False, "Could not mint Clerk session token.", None
    token = t_resp.json().get("jwt")
    if not token:
        return False, "Clerk returned an empty session token.", None
    return True, "ok", token


def clerk_sign_in_with_password(email: str, password: str) -> Tuple[bool, str, Optional[str]]:
    """Verify email + password via Clerk Backend API and mint a real Clerk RS256 session JWT."""
    sk = get_clerk_secret_key()
    if not sk:
        return False, "CLERK_SECRET_KEY is not configured.", None
    headers = {"Authorization": f"Bearer {sk}", "Content-Type": "application/json"}
    u_resp = requests.get(
        "https://api.clerk.com/v1/users",
        headers=headers,
        params={"email_address": email.strip().lower()},
        timeout=8,
    )
    if u_resp.status_code != 200 or not u_resp.json():
        return False, "No account found for that email address. Use Create account to register.", None

    user = u_resp.json()[0]
    user_id = user["id"]
    if not user.get("password_enabled", False):
        return False, "This account was created without a password. Please create a new account or set a password in Clerk.", None

    v_resp = requests.post(
        f"https://api.clerk.com/v1/users/{user_id}/verify_password",
        headers=headers,
        json={"password": password},
        timeout=8,
    )
    if v_resp.status_code != 200 or not v_resp.json().get("verified"):
        return False, "Incorrect password. Please try again.", None

    return _mint_clerk_session_token(user_id, sk)


def clerk_sign_up_user(full_name: str, email: str, password: str) -> Tuple[bool, str, Optional[str]]:
    """Create a Clerk user via Backend API and mint a real Clerk RS256 session JWT."""
    sk = get_clerk_secret_key()
    if not sk:
        return False, "CLERK_SECRET_KEY is not configured.", None
    headers = {"Authorization": f"Bearer {sk}", "Content-Type": "application/json"}
    parts = full_name.strip().split(" ", 1)
    first_name = parts[0] if parts and parts[0] else "User"
    last_name = parts[1] if len(parts) > 1 else ""

    payload: Dict[str, Any] = {
        "email_address": [email.strip().lower()],
        "password": password,
        "first_name": first_name,
    }
    if last_name:
        payload["last_name"] = last_name

    c_resp = requests.post(
        "https://api.clerk.com/v1/users",
        headers=headers,
        json=payload,
        timeout=8,
    )
    if c_resp.status_code not in (200, 201):
        try:
            errs = c_resp.json().get("errors") or []
            msg = errs[0].get("long_message") or errs[0].get("message") or "Registration failed."
        except Exception:
            msg = "Registration failed. Check email and password (min 8 characters)."
        return False, msg, None

    user_id = c_resp.json()["id"]
    return _mint_clerk_session_token(user_id, sk)


def get_optional_or_required_user(request: Request) -> Optional[Dict[str, Any]]:
    """Enforce Clerk Bearer JWT when Clerk keys are configured; allow open access when unconfigured."""
    if not is_clerk_configured():
        return {"sub": "guest", "auth_mode": "unconfigured"}

    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token. Sign in with Clerk first.",
        )
    token = auth_header.split(" ", 1)[1].strip()
    return verify_clerk_token(token)


RequireAuth = Depends(get_optional_or_required_user)

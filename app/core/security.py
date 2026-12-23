"""API-key authentication dependency for MemCloud."""

from __future__ import annotations

import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException, status

from app.core.config import settings


def _get_expected_api_key() -> Optional[str]:
    """Resolve the active API key dynamically so env overrides take effect immediately."""
    if "MEMCLOUD_API_KEY" in os.environ:
        raw = os.environ.get("MEMCLOUD_API_KEY")
    else:
        raw = settings.api_key
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def require_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce API-key auth when MEMCLOUD_API_KEY is configured and non-empty.

    Accepts either ``X-API-Key: <key>`` or ``Authorization: Bearer <key>``.
    When no API key is configured, requests are allowed (local dev/test mode).
    """
    expected = _get_expected_api_key()
    if expected is None:
        return

    provided: Optional[str] = None
    if x_api_key is not None:
        provided = x_api_key.strip()
    elif authorization is not None:
        auth = authorization.strip()
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
        else:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid authorization scheme; expected Bearer token or X-API-Key",
            )

    if provided is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key; supply X-API-Key or Authorization: Bearer <key>",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )

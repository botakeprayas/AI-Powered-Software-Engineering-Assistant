"""API-key check and the allowed-folders rule."""

from __future__ import annotations

import hmac
from collections.abc import Iterable
from pathlib import Path

from fastapi import Header, Request

from api.errors import BadRequest, Forbidden, Unauthorized


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    """Dependency for protected routes. No key configured means open (local use)."""
    key = request.app.state.api.settings.api_key
    if not key:
        return
    supplied = (x_api_key or "").encode("utf-8")
    if not supplied or not hmac.compare_digest(supplied, key.encode("utf-8")):
        raise Unauthorized("A valid API key is required (header X-API-Key).")


def resolve_inside(raw: str, roots: Iterable[Path]) -> Path:
    """Resolve a client-supplied path and refuse anything outside the allowed folders.
    Symlinks and '..' are resolved first, and the check compares whole path parts,
    so '/data-evil' is not inside '/data'."""
    if "\x00" in raw:
        raise BadRequest("The path contains an invalid character.", code="invalid_path")
    try:
        resolved = Path(raw).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise BadRequest("The path could not be resolved.", code="invalid_path") from exc
    allowed = [Path(root).resolve() for root in roots]
    for root in allowed:
        if resolved == root or root in resolved.parents:
            return resolved
    raise Forbidden(
        "That path is outside the folders the API may read.",
        code="path_not_allowed",
        details={"allowed_roots": [str(root) for root in allowed]},
    )
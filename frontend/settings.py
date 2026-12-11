"""Frontend settings from environment variables (and the project's .env, if present)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True)
class FrontendSettings:
    api_url: str = "http://127.0.0.1:8000"
    api_key: str = field(default="", repr=False)  # never printed
    timeout: float = 30.0
    long_timeout: float = 1800.0

    def __post_init__(self) -> None:
        parsed = urlparse(self.api_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("API_URL must look like http://host:port")
        if self.timeout <= 0 or self.long_timeout < self.timeout:
            raise ValueError("API timeouts must be positive, and the long one not shorter.")

    @property
    def is_local(self) -> bool:
        """This machine, or a single-label name such as a Docker service name ('api')."""
        host = urlparse(self.api_url).hostname or ""
        return host in LOCAL_HOSTS or ("." not in host and ":" not in host)

    @property
    def sends_key_in_clear(self) -> bool:
        """A key that would travel over plain HTTP to another machine."""
        scheme = urlparse(self.api_url).scheme
        return bool(self.api_key) and scheme == "http" and not self.is_local


def read_secret(env: Mapping[str, str], name: str) -> str:
    value = (env.get(name) or "").strip()
    file_name = (env.get(f"{name}_FILE") or "").strip()
    if value and file_name:
        raise ValueError(f"Set only one of {name} and {name}_FILE.")
    if not file_name:
        return value
    try:
        return Path(file_name).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"{name}_FILE could not be read: {exc.strerror or exc}") from exc


def _seconds(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc


def load_frontend_settings(environ: Mapping[str, str] | None = None) -> FrontendSettings:
    """Read the settings. Pass `environ` in tests; otherwise the real environment."""
    if environ is None:
        try:
            from dotenv import load_dotenv  # noqa: PLC0415 - optional
        except ImportError:
            pass
        else:
            if ENV_FILE.is_file():
                load_dotenv(ENV_FILE, override=False)
        environ = os.environ
    base = FrontendSettings()
    return FrontendSettings(
        api_url=(environ.get("API_URL") or base.api_url).strip().rstrip("/"),
        api_key=read_secret(environ, "API_KEY"),
        timeout=_seconds(environ, "API_TIMEOUT_SECONDS", base.timeout),
        long_timeout=_seconds(environ, "API_LONG_TIMEOUT_SECONDS", base.long_timeout),
    )
"""API settings from environment variables / .env. Secrets can come from a file (*_FILE)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from core.settings import DEFAULT_ENV_FILE, PROJECT_ROOT

TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
FALSE_WORDS = frozenset({"0", "false", "no", "off"})
MIN_KEY_CHARS = 16


@dataclass(frozen=True)
class ApiSettings:
    api_key: str = field(default="", repr=False)  # never printed
    require_key: bool = False
    allowed_roots: tuple[Path, ...] = (PROJECT_ROOT / "data",)
    allow_mock: bool = False
    results_dir: Path = PROJECT_ROOT / "results"
    benchmark_dir: Path = PROJECT_ROOT / "benchmarks"
    lock_wait_seconds: float = 30.0
    max_body_bytes: int = 2 * 1024 * 1024
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.require_key and not self.api_key:
            raise ValueError(
                "API_REQUIRE_KEY is on but no key is set (use API_KEY or API_KEY_FILE)."
            )
        if self.api_key and len(self.api_key) < MIN_KEY_CHARS:
            raise ValueError(f"The API key must be at least {MIN_KEY_CHARS} characters.")
        if not self.allowed_roots:
            raise ValueError("API_ALLOWED_ROOTS must list at least one folder.")
        if not 0 <= self.lock_wait_seconds <= 600:
            raise ValueError("API_LOCK_WAIT_SECONDS must be between 0 and 600.")
        if not 1024 <= self.max_body_bytes <= 64 * 1024 * 1024:
            raise ValueError("API_MAX_BODY_BYTES must be between 1024 and 67108864.")


def read_secret(env: Mapping[str, str], name: str) -> str:
    """The value of NAME, or the content of the file named by NAME_FILE (Docker secrets)."""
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


def _flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = (env.get(name) or "").strip().lower()
    if not raw:
        return default
    if raw in TRUE_WORDS:
        return True
    if raw in FALSE_WORDS:
        return False
    raise ValueError(f"{name} must be on or off, got {raw!r}.")


def _number(env: Mapping[str, str], name: str, default, cast):
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc


def load_api_settings(
    environ: Mapping[str, str] | None = None, env_file: Path | None = DEFAULT_ENV_FILE
) -> ApiSettings:
    """Read the settings. Pass `environ` in tests; otherwise .env and the real environment."""
    if environ is None:
        if env_file is not None:
            load_dotenv(env_file, override=False)
        environ = os.environ
    base = ApiSettings()
    raw_roots = (environ.get("API_ALLOWED_ROOTS") or "").strip()
    roots = tuple(
        Path(part).resolve() for part in raw_roots.split(os.pathsep) if part.strip()
    ) or base.allowed_roots
    return ApiSettings(
        api_key=read_secret(environ, "API_KEY"),
        require_key=_flag(environ, "API_REQUIRE_KEY"),
        allowed_roots=roots,
        allow_mock=_flag(environ, "API_ALLOW_MOCK"),
        results_dir=Path(environ.get("API_RESULTS_DIR") or base.results_dir),
        benchmark_dir=Path(environ.get("API_BENCHMARK_DIR") or base.benchmark_dir),
        lock_wait_seconds=_number(environ, "API_LOCK_WAIT_SECONDS", base.lock_wait_seconds, float),
        max_body_bytes=_number(environ, "API_MAX_BODY_BYTES", base.max_body_bytes, int),
        log_level=(environ.get("LOG_LEVEL") or base.log_level).strip().upper(),
    )
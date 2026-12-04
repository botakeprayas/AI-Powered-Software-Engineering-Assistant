"""LLM wrappers for the experiments: a fixed seed, Ollama's own timings, per-call records.

MeasuredOllamaLLM subclasses the Phase 3 OllamaLLM (no Phase 3 file is changed). It reuses two
private helpers of that class (_call and _parse_chat), so it must be revisited if they change.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from services.llm_service import LLMError, LLMResponse, LLMService, LLMStatus, OllamaLLM

NANOSECONDS = 1_000_000_000


@dataclass(frozen=True)
class LLMCallRecord:
    wall_seconds: float
    prompt_chars: int
    response_chars: int
    prompt_tokens: int | None
    completion_tokens: int | None
    llm_seconds: float | None  # Ollama's own total duration for the call
    load_seconds: float | None  # time Ollama spent loading the model for the call
    ok: bool
    error: str
    options: dict

    def to_dict(self) -> dict:
        return asdict(self)


def stats_from_response(data: dict) -> dict:
    """Token counts and durations from an Ollama chat response (None when absent)."""

    def seconds(key: str) -> float | None:
        value = data.get(key)
        return value / NANOSECONDS if isinstance(value, int | float) else None

    def count(key: str) -> int | None:
        value = data.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    return {
        "prompt_tokens": count("prompt_eval_count"),
        "completion_tokens": count("eval_count"),
        "llm_seconds": seconds("total_duration"),
        "load_seconds": seconds("load_duration"),
    }


class MeasuredOllamaLLM(OllamaLLM):
    """OllamaLLM that sends a fixed seed and keeps the timings of the last call."""

    def __init__(self, *args, seed: int | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._seed = seed
        self.last_stats: dict | None = None

    def generate(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        options = {"temperature": temperature, "num_ctx": self._num_ctx, "num_predict": max_tokens}
        if self._seed is not None:
            options["seed"] = self._seed
        payload = {"model": self._model, "messages": messages, "stream": False, "options": options}
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            try:
                data = self._call("/api/chat", payload, self._timeout)
                self.last_stats = stats_from_response(data)
                return self._parse_chat(data)
            except LLMError as exc:
                if not exc.retryable or attempt == attempts - 1:
                    raise
                self._sleep(self._backoff_base * (2**attempt))
        raise LLMError("No attempt was made.")  # only reachable if attempts == 0

    def server_info(self) -> dict:
        """Ollama's version and the model's digest, for the run header. Never raises."""
        info: dict = {"seed": self._seed, "num_ctx": self._num_ctx, "version": None}
        try:
            info["version"] = self._call("/api/version", None, 5.0).get("version")
        except LLMError:
            pass
        try:
            models = self._call("/api/tags", None, 5.0).get("models", [])
        except LLMError:
            models = []
        names = (self._model, f"{self._model}:latest")
        for entry in models:
            if isinstance(entry, dict) and entry.get("name") in names:
                info["model_digest"] = entry.get("digest")
                info["model_size_bytes"] = entry.get("size")
                break
        return info


class MeteredLLM(LLMService):
    """Wraps any LLMService and records one LLMCallRecord per call."""

    def __init__(self, inner: LLMService) -> None:
        self._inner = inner
        self.calls: list[LLMCallRecord] = []

    @property
    def provider(self) -> str:
        return self._inner.provider

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def is_mock(self) -> bool:
        return self._inner.is_mock

    @property
    def is_local(self) -> bool:
        return self._inner.is_local

    @property
    def endpoint(self) -> str:
        return self._inner.endpoint

    def check_ready(self) -> LLMStatus:
        return self._inner.check_ready()

    def server_info(self) -> dict:
        info = getattr(self._inner, "server_info", None)
        return info() if callable(info) else {}

    def generate(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> LLMResponse:
        options = {
            "temperature": temperature, "max_tokens": max_tokens,
            "seed": getattr(self._inner, "_seed", None),
            "num_ctx": getattr(self._inner, "_num_ctx", None),
        }
        sent = len(prompt) + len(system or "")
        if hasattr(self._inner, "last_stats"):
            self._inner.last_stats = None
        started = time.perf_counter()
        try:
            response = self._inner.generate(
                prompt, system=system, temperature=temperature, max_tokens=max_tokens
            )
        except LLMError as exc:
            wall = time.perf_counter() - started
            self.calls.append(
                LLMCallRecord(wall, sent, 0, None, None, None, None, False, str(exc), options)
            )
            raise
        wall = time.perf_counter() - started
        stats = getattr(self._inner, "last_stats", None) or {}
        self.calls.append(
            LLMCallRecord(
                wall, sent, len(response.text), stats.get("prompt_tokens"),
                stats.get("completion_tokens"), stats.get("llm_seconds"),
                stats.get("load_seconds"), True, "", options,
            )
        )
        return response

    def drain(self) -> list[LLMCallRecord]:
        """The calls since the last drain (and forget them)."""
        calls, self.calls = self.calls, []
        return calls


def summarize_calls(calls: Iterable[LLMCallRecord]) -> dict:
    items = list(calls)

    def total(values):
        known = [v for v in values if v is not None]
        return sum(known) if known else None

    return {
        "n_calls": len(items),
        "wall_seconds": sum(c.wall_seconds for c in items),
        "prompt_tokens": total(c.prompt_tokens for c in items),
        "completion_tokens": total(c.completion_tokens for c in items),
        "llm_seconds": total(c.llm_seconds for c in items),
        "all_timed": all(c.llm_seconds is not None for c in items),
    }


def check_determinism(
    llm: LLMService, prompt: str, system: str | None = None, runs: int = 2, max_tokens: int = 200
) -> dict:
    """Run one prompt several times at temperature 0. Identical text is good news, not proof."""
    texts = [
        llm.generate(prompt, system=system, temperature=0.0, max_tokens=max_tokens).text
        for _ in range(runs)
    ]
    hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] for text in texts]
    return {"runs": runs, "identical": len(set(texts)) == 1, "hashes": hashes}
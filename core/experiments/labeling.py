"""Helpers for HUMAN labeling. They list CANDIDATES; they never decide a gold answer.

They use plain text search and the Phase 1 scanner and symbol extractor. They deliberately do
not use semantic search, the dependency graph or any model, so labels made with them are not
circular with the systems that will be evaluated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from core.impact.changes import innermost
from core.repo.extractor import extract_symbols, normalize_newlines
from core.repo.scanner import scan_repository
from core.semantic.models import Symbol

MODULE_LEVEL = "(module level)"


class LabelingError(ValueError):
    """A problem with the request, phrased for the user."""


@dataclass(frozen=True)
class TextMatch:
    file: str
    line: int
    symbol: str
    text: str


@dataclass(frozen=True)
class RangeView:
    file: str
    start: int
    end: int
    lines: tuple[tuple[int, str], ...]
    suggestion: dict


def indexed_python_files(root: Path) -> list[str]:
    try:
        scan = scan_repository(Path(root))
    except NotADirectoryError as exc:
        raise LabelingError(str(exc)) from exc
    return sorted(item.path for item in scan.files if item.is_python)


def _read(root: Path, rel: str) -> list[str] | None:
    try:
        text = (root / rel).read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    return normalize_newlines(text).split("\n")


def _symbols(rel: str, lines: list[str]) -> list[Symbol]:
    try:
        return extract_symbols(rel, "\n".join(lines))
    except (SyntaxError, ValueError, RecursionError):
        return []


def symbols_in_file(root: Path, rel: str) -> list[Symbol]:
    root = Path(root).resolve()
    rel = rel.replace("\\", "/")
    if rel not in set(indexed_python_files(root)):
        raise LabelingError(f"{rel} is not an indexed Python file")
    lines = _read(root, rel)
    return _symbols(rel, lines) if lines is not None else []


def find_text(
    root: Path, needle: str, regex: bool = False, ignore_case: bool = True, limit: int = 40
) -> tuple[list[TextMatch], bool]:
    """Lines containing `needle` in the scanner-kept Python files. Returns (matches, truncated)."""
    root = Path(root).resolve()
    if not needle:
        raise LabelingError("Give some text to search for.")
    flags = re.IGNORECASE if ignore_case else 0
    try:
        pattern = re.compile(needle if regex else re.escape(needle), flags)
    except re.error as exc:
        raise LabelingError(f"Not a valid regular expression: {exc}") from exc
    found: list[TextMatch] = []
    for rel in indexed_python_files(root):
        lines = _read(root, rel)
        if lines is None:
            continue
        symbols: list[Symbol] | None = None
        for number, text in enumerate(lines, start=1):
            if not pattern.search(text):
                continue
            if len(found) >= limit:
                return found, True
            if symbols is None:
                symbols = _symbols(rel, lines)
            owner = innermost(symbols, number)
            found.append(
                TextMatch(
                    rel, number, owner.qualname if owner else MODULE_LEVEL, text.strip()[:160]
                )
            )
    return found, False


def show_range(root: Path, rel: str, start: int, end: int) -> RangeView:
    """The numbered lines of a range, with a JSON snippet to paste into gold.evidence."""
    root = Path(root).resolve()
    rel = rel.replace("\\", "/")
    if rel not in set(indexed_python_files(root)):
        raise LabelingError(f"{rel} is not an indexed Python file")
    lines = _read(root, rel)
    if lines is None:
        raise LabelingError(f"{rel} could not be read")
    total = len(lines) - 1 if lines and lines[-1] == "" else len(lines)
    if start < 1 or end < start or end > total:
        raise LabelingError(f"lines {start}-{end} are not inside {rel} ({total} lines)")
    shown = tuple((number, lines[number - 1]) for number in range(start, end + 1))
    anchor = next((text.strip()[:80] for _, text in shown if text.strip()), "")
    suggestion = {"file": rel, "start_line": start, "end_line": end, "anchor": anchor}
    return RangeView(rel, start, end, shown, suggestion)
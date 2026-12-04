"""Benchmark format for the Phase 9 experiments: loading, validation and anchoring.

This module creates NO gold answers. It only checks that a benchmark written by a HUMAN is
well formed, consistent with its question category, and anchored to the exact repository
version it was labeled against.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from core.memory.gitrepo import GitRepo
from core.memory.hashing import tree_digest
from core.memory.manifest import build_manifest
from core.repo.extractor import normalize_newlines

SCHEMA_VERSION = 1
SINGLE_FILE = "single_file"
CROSS_FILE = "cross_file"
DEPENDENCY = "dependency"
DEBUGGING = "debugging"
UNANSWERABLE = "unanswerable"
IMPACT = "impact"
CATEGORIES = (SINGLE_FILE, CROSS_FILE, DEPENDENCY, DEBUGGING, UNANSWERABLE, IMPACT)
SPLITS = ("dev", "test")
ROLES = ("primary", "supporting")
PHRASINGS = ("identifier", "paraphrase")
UNANSWERABLE_KINDS = ("plausible_but_absent", "off_topic")
LABEL_METHODS = ("read_code", "ran_code", "git_history", "tool_assisted")
IMPACT_BASES = ("old", "new", "auto")
IMPACT_DERIVATIONS = ("reading", "executed_change")
DEBUG_ORIGINS = ("real_bug", "injected_bug")
MIN_PER_CATEGORY = 10  # a rule of thumb for "enough to say anything", not a guarantee
MAX_FACTS = 6

ERROR = "error"
WARNING = "warning"
HASH = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
DIGEST = re.compile(r"[0-9a-f]{64}")
IDENTIFIER_LIKE = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b|\b[A-Z][a-z]+[A-Z]\w*\b")


@dataclass(frozen=True)
class Problem:
    severity: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.severity.upper()} {self.where}: {self.message}"


@dataclass(frozen=True)
class GoldEvidence:
    id: str
    file: str
    start_line: int
    end_line: int
    role: str = "primary"
    anchor: str = ""
    note: str = ""


@dataclass(frozen=True)
class RequiredFact:
    id: str
    text: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class Label:
    labeler: str
    date: str
    method: str
    verified: bool
    verified_by: str
    verified_date: str
    blind_to_system_output: bool
    notes: str


@dataclass(frozen=True)
class ImpactTask:
    diff_file: str
    base: str
    affected_files: tuple[str, ...]
    affected_tests: tuple[str, ...]
    derivation: str


@dataclass(frozen=True)
class DebugTask:
    traceback_file: str
    root_cause: GoldEvidence
    gold_patch_file: str
    regression_tests: tuple[str, ...]
    origin: str


@dataclass(frozen=True)
class RepoSpec:
    id: str
    path: str
    commit: str
    tree_digest: str
    source: str
    license: str
    own_project: bool


@dataclass(frozen=True)
class Item:
    id: str
    repo: str
    split: str
    category: str
    phrasing: str
    question: str
    evidence: tuple[GoldEvidence, ...]
    facts: tuple[RequiredFact, ...]
    forbidden: tuple[str, ...]
    unanswerable_kind: str
    unanswerable_reason: str
    absence_check: str
    impact: ImpactTask | None
    debug: DebugTask | None
    label: Label

    @property
    def answerable(self) -> bool:
        return self.category != UNANSWERABLE


@dataclass(frozen=True)
class Benchmark:
    version: int
    name: str
    repos: tuple[RepoSpec, ...]
    items: tuple[Item, ...]
    digests: dict[str, str] = field(default_factory=dict)

    def item(self, item_id: str) -> Item:
        return next(i for i in self.items if i.id == item_id)

    def items_in(self, split: str) -> list[Item]:
        return [i for i in self.items if i.split == split]


@dataclass
class ParseResult:
    benchmark: Benchmark | None
    problems: list[Problem]

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == ERROR]

    @property
    def warnings(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors


def _squash(text: str) -> str:
    return " ".join(text.split())


def safe_relpath(path: str) -> bool:
    """A relative path that cannot leave its folder."""
    if not path or path.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", path):
        return False
    return ".." not in path.replace("\\", "/").split("/")


def normalize_path(path: str) -> str:
    text = path.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _is_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _duplicates(values: Iterable[str]) -> list[str]:
    return [value for value, count in Counter(values).items() if count > 1]


class _Reader:
    """Reads typed fields and records every problem instead of stopping at the first."""

    def __init__(self) -> None:
        self.problems: list[Problem] = []

    def error(self, where: str, message: str) -> None:
        self.problems.append(Problem(ERROR, where, message))

    def warn(self, where: str, message: str) -> None:
        self.problems.append(Problem(WARNING, where, message))

    def obj(self, value: object, where: str) -> dict:
        if isinstance(value, dict):
            return value
        self.error(where, "must be an object")
        return {}

    def text(
        self, data: dict, key: str, where: str, required: bool = True, placeholder: bool = True
    ) -> str:
        value = data.get(key)
        if value is None:
            if required:
                self.error(f"{where}.{key}", "is required")
            return ""
        if not isinstance(value, str):
            self.error(f"{where}.{key}", "must be text")
            return ""
        value = value.strip()
        if placeholder and value.upper().startswith("TODO"):
            self.error(f"{where}.{key}", "is still a TODO placeholder")
        elif required and not value:
            self.error(f"{where}.{key}", "must not be empty")
        return value

    def whole(self, data: dict, key: str, where: str) -> int:
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            self.error(f"{where}.{key}", "must be a whole number")
            return 0
        return value

    def flag(self, data: dict, key: str, where: str, default: bool = False) -> bool:
        value = data.get(key, default)
        if not isinstance(value, bool):
            self.error(f"{where}.{key}", "must be true or false")
            return default
        return value

    def choice(
        self, data: dict, key: str, where: str, options: tuple[str, ...],
        required: bool = True, default: str = "",
    ) -> str:
        value = self.text(data, key, where, required)
        if not value:
            return default
        if value not in options:
            self.error(f"{where}.{key}", f"must be one of {', '.join(options)}; got {value!r}")
            return default
        return value

    def items(self, data: dict, key: str, where: str) -> list:
        value = data.get(key, [])
        if value is None:
            return []
        if not isinstance(value, list):
            self.error(f"{where}.{key}", "must be a list")
            return []
        return value

    def texts(self, data: dict, key: str, where: str) -> tuple[str, ...]:
        found = []
        for index, entry in enumerate(self.items(data, key, where)):
            if isinstance(entry, str) and entry.strip():
                found.append(entry.strip())
            else:
                self.error(f"{where}.{key}[{index}]", "must be non-empty text")
        return tuple(found)

    def paths(self, data: dict, key: str, where: str) -> tuple[str, ...]:
        found = []
        for index, entry in enumerate(self.texts(data, key, where)):
            if safe_relpath(entry):
                found.append(normalize_path(entry))
            else:
                self.error(f"{where}.{key}[{index}]", f"unsafe path {entry!r}")
        return tuple(found)


def _evidence(r: _Reader, raw: object, where: str, need_id: bool = True) -> GoldEvidence:
    data = r.obj(raw, where)
    file = r.text(data, "file", where)
    if file and not safe_relpath(file):
        r.error(f"{where}.file", f"unsafe path {file!r}")
        file = ""
    start = r.whole(data, "start_line", where)
    end = r.whole(data, "end_line", where)
    if start < 1 or end < start:
        r.error(where, "needs 1 <= start_line <= end_line")
    return GoldEvidence(
        r.text(data, "id", where, required=need_id),
        normalize_path(file), start, end,
        r.choice(data, "role", where, ROLES, required=False, default="primary"),
        r.text(data, "anchor", where, required=False, placeholder=False),
        r.text(data, "note", where, required=False, placeholder=False),
    )


def _fact(r: _Reader, raw: object, where: str) -> RequiredFact:
    data = r.obj(raw, where)
    evidence = r.texts(data, "evidence", where)
    if not evidence:
        r.error(f"{where}.evidence", "needs at least one evidence id")
    return RequiredFact(r.text(data, "id", where), r.text(data, "text", where), evidence)


def _label(r: _Reader, raw: object, where: str) -> Label:
    data = r.obj(raw, where)
    when = r.text(data, "date", where)
    if when and not _is_date(when) and not when.upper().startswith("TODO"):
        r.error(f"{where}.date", "must look like 2026-11-02")
    verified = r.flag(data, "verified", where)
    verified_by = r.text(data, "verified_by", where, required=verified)
    verified_date = r.text(data, "verified_date", where, required=verified)
    if verified_date and not _is_date(verified_date):
        r.error(f"{where}.verified_date", "must look like 2026-11-02")
    return Label(
        r.text(data, "labeler", where), when,
        r.choice(data, "method", where, LABEL_METHODS),
        verified, verified_by, verified_date,
        r.flag(data, "blind_to_system_output", where, default=True),
        r.text(data, "notes", where, required=False, placeholder=False),
    )


def _impact(r: _Reader, raw: object, where: str) -> ImpactTask | None:
    if raw is None:
        r.error(where, "is required for impact questions")
        return None
    data = r.obj(raw, where)
    files = r.paths(data, "affected_files", where)
    tests = r.texts(data, "affected_tests", where)
    if not files and not tests:
        r.error(where, "needs at least one affected file or affected test")
    return ImpactTask(
        r.text(data, "diff_file", where),
        r.choice(data, "base", where, IMPACT_BASES, required=False, default="auto"),
        files, tests,
        r.choice(data, "derivation", where, IMPACT_DERIVATIONS),
    )


def _debug(r: _Reader, raw: object, where: str) -> DebugTask | None:
    if raw is None:
        r.error(where, "is required for debugging questions")
        return None
    data = r.obj(raw, where)
    return DebugTask(
        r.text(data, "traceback_file", where),
        _evidence(r, data.get("root_cause"), f"{where}.root_cause", need_id=False),
        r.text(data, "gold_patch_file", where),
        r.texts(data, "regression_tests", where),
        r.choice(data, "origin", where, DEBUG_ORIGINS),
    )


def _rules(r: _Reader, item: Item, where: str) -> None:
    """Rules that tie an item to its category."""
    ids = [e.id for e in item.evidence]
    for dup in _duplicates(ids):
        r.error(where, f"duplicate evidence id {dup!r}")
    for fact in item.facts:
        for evidence_id in fact.evidence:
            if evidence_id not in ids:
                r.error(where, f"fact {fact.id} refers to unknown evidence id {evidence_id!r}")
    files = {e.file for e in item.evidence if e.file}
    category = item.category
    if category == UNANSWERABLE:
        if item.evidence or item.facts:
            r.error(where, "unanswerable questions must not have gold evidence or facts")
        return
    if category != IMPACT:
        if not item.evidence:
            r.error(where, "answerable questions need gold evidence")
        if not item.facts:
            r.error(where, "needs at least one entry in required_facts")
        elif len(item.facts) > MAX_FACTS:
            count = len(item.facts)
            r.warn(where, f"has {count} required facts; more than {MAX_FACTS} is hard to grade")
    if category == SINGLE_FILE and len(files) != 1:
        r.error(where, "single_file questions must have gold evidence in exactly one file")
    if category == CROSS_FILE and len(files) < 2:
        r.error(where, "cross_file questions need gold evidence in at least 2 files")
    if category == DEPENDENCY and len(item.evidence) < 2:
        r.error(where, "dependency questions need at least 2 evidence entries")
    if category == DEBUGGING and item.debug is not None:
        cause = item.debug.root_cause
        covered = any(
            e.file == cause.file
            and e.start_line <= cause.end_line
            and cause.start_line <= e.end_line
            for e in item.evidence
        )
        if not covered:
            r.warn(where, "the root cause is not covered by any gold evidence entry")
    if item.phrasing == "paraphrase" and IDENTIFIER_LIKE.search(item.question):
        r.warn(where, "is marked paraphrase but the question contains an identifier-like word")


def _item(r: _Reader, raw: object, index: int, repo_ids: set[str]) -> Item:
    where = f"items[{index}]"
    data = r.obj(raw, where)
    item_id = r.text(data, "id", where)
    where = f"item {item_id}" if item_id else where
    category = r.choice(data, "category", where, CATEGORIES)
    repo = r.text(data, "repo", where)
    if repo and repo not in repo_ids:
        r.error(f"{where}.repo", f"unknown repository {repo!r}")
    question = r.text(data, "question", where)
    if question and len(question) < 10:
        r.error(f"{where}.question", "is too short to be a real question")
    gold = r.obj(data.get("gold", {}), f"{where}.gold")
    gwhere = f"{where}.gold"
    unanswerable = category == UNANSWERABLE
    for key, wanted in (("impact", IMPACT), ("debug", DEBUGGING)):
        if key in data and category != wanted:
            r.warn(f"{where}.{key}", "is ignored for this category")
    item = Item(
        id=item_id, repo=repo,
        split=r.choice(data, "split", where, SPLITS),
        category=category,
        phrasing=r.choice(data, "phrasing", where, PHRASINGS),
        question=question,
        evidence=tuple(
            _evidence(r, e, f"{gwhere}.evidence[{i}]")
            for i, e in enumerate(r.items(gold, "evidence", gwhere))
        ),
        facts=tuple(
            _fact(r, e, f"{gwhere}.required_facts[{i}]")
            for i, e in enumerate(r.items(gold, "required_facts", gwhere))
        ),
        forbidden=r.texts(gold, "forbidden_claims", gwhere),
        unanswerable_kind=r.choice(
            gold, "unanswerable_kind", gwhere, UNANSWERABLE_KINDS, required=unanswerable
        ),
        unanswerable_reason=r.text(gold, "unanswerable_reason", gwhere, required=unanswerable),
        absence_check=r.text(gold, "absence_check", gwhere, required=unanswerable),
        impact=_impact(r, data.get("impact"), f"{where}.impact") if category == IMPACT else None,
        debug=_debug(r, data.get("debug"), f"{where}.debug") if category == DEBUGGING else None,
        label=_label(r, data.get("label"), f"{where}.label"),
    )
    _rules(r, item, where)
    return item


def _repo(r: _Reader, raw: object, index: int) -> RepoSpec:
    where = f"repositories[{index}]"
    data = r.obj(raw, where)
    repo_id = r.text(data, "id", where)
    where = f"repository {repo_id}" if repo_id else where
    commit = r.text(data, "commit", where, required=False)
    digest = r.text(data, "tree_digest", where, required=False)
    if not commit and not digest:
        r.error(where, "needs a commit or a tree_digest that pins the exact version")
    if commit and not HASH.fullmatch(commit) and not commit.upper().startswith("TODO"):
        message = "must be a full lower-case commit hash (40 or 64 hex characters)"
        r.error(f"{where}.commit", message)
    if digest and not DIGEST.fullmatch(digest):
        r.error(f"{where}.tree_digest", "must be 64 hex characters")
    own = r.flag(data, "own_project", where)
    return RepoSpec(
        repo_id, r.text(data, "path", where, required=False), commit, digest,
        r.text(data, "source", where, required=not own),
        r.text(data, "license", where, required=False), own,
    )


def _split_digests(raw_items: list, raw_repos: list) -> dict[str, str]:
    """A hash per split (items plus the repositories they use). If the test split's digest
    is recorded before the first run, any later edit to it is visible."""
    repos = {r["id"]: r for r in raw_repos if isinstance(r, dict) and "id" in r}
    groups: dict[str, list[dict]] = {}
    for raw in raw_items:
        if isinstance(raw, dict) and raw.get("split") in SPLITS:
            groups.setdefault(raw["split"], []).append(raw)
    digests = {}
    for split, items in groups.items():
        items.sort(key=lambda entry: str(entry.get("id", "")))
        used = sorted({entry.get("repo") for entry in items if entry.get("repo") in repos})
        payload = {"repositories": [repos[i] for i in used], "items": items}
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digests[split] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return digests


def parse_benchmark(data: object) -> ParseResult:
    """Check structure and category rules. Returns benchmark=None if there is any error."""
    r = _Reader()
    root = r.obj(data, "benchmark")
    version = root.get("benchmark_version")
    if version != SCHEMA_VERSION:
        r.error("benchmark.benchmark_version", f"must be {SCHEMA_VERSION}, got {version!r}")
    name = r.text(root, "name", "benchmark")
    repos = tuple(
        _repo(r, entry, i) for i, entry in enumerate(r.items(root, "repositories", "benchmark"))
    )
    if not repos:
        r.error("benchmark.repositories", "needs at least one repository")
    for dup in _duplicates(repo.id for repo in repos if repo.id):
        r.error("benchmark.repositories", f"duplicate repository id {dup!r}")
    raw_items = r.items(root, "items", "benchmark")
    if not raw_items:
        r.warn("benchmark.items", "has no items")
    repo_ids = {repo.id for repo in repos}
    items = tuple(_item(r, entry, i, repo_ids) for i, entry in enumerate(raw_items))
    for dup in _duplicates(item.id for item in items if item.id):
        r.error("benchmark.items", f"duplicate item id {dup!r}")
    questions = Counter(" ".join(i.question.lower().split()) for i in items if i.question)
    for text, count in questions.items():
        if count > 1:
            r.warn("benchmark.items", f"the question {text[:50]!r} appears {count} times")
    if any(p.severity == ERROR for p in r.problems):
        return ParseResult(None, r.problems)
    digests = _split_digests(raw_items, root.get("repositories", []))
    return ParseResult(Benchmark(SCHEMA_VERSION, name, repos, items, digests), r.problems)


def load_benchmark(path: str | Path) -> ParseResult:
    """Read a benchmark file. Problems become messages, never exceptions."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        why = getattr(exc, "strerror", None) or exc
        return ParseResult(None, [Problem(ERROR, str(path), f"could not be read: {why}")])
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        where = f"line {exc.lineno}, column {exc.colno}"
        message = f"is not valid JSON: {exc.msg} ({where})"
        return ParseResult(None, [Problem(ERROR, str(path), message)])
    return parse_benchmark(data)


def check_labels(benchmark: Benchmark, strict: bool = False) -> list[Problem]:
    """Human-verification checks. In strict mode (use it before any experiment) they are errors."""
    severity = ERROR if strict else WARNING
    problems = []
    for item in benchmark.items:
        where = f"item {item.id}"
        if not item.label.verified:
            message = "the gold answer is not verified by a human yet (label.verified is false)"
            problems.append(Problem(severity, where, message))
        if not item.label.blind_to_system_output:
            message = "was labeled after seeing system output (blind_to_system_output is false)"
            problems.append(Problem(severity, where, message))
    return problems


def check_balance(benchmark: Benchmark) -> list[Problem]:
    """Warn about categories too thin for per-category conclusions."""
    problems = []
    if not benchmark.items_in("test"):
        message = "there is no test split, so nothing is held out"
        problems.append(Problem(WARNING, "benchmark", message))
    for split in SPLITS:
        items = benchmark.items_in(split)
        if not items:
            continue
        counts = Counter(i.category for i in items)
        for category in CATEGORIES:
            count = counts.get(category, 0)
            if count < MIN_PER_CATEGORY:
                label = "no items" if count == 0 else f"only {count} item(s)"
                message = (
                    f"{category}: {label}; fewer than {MIN_PER_CATEGORY}, "
                    "too few for category-level comparisons"
                )
                problems.append(Problem(WARNING, f"{split} split", message))
    return problems


def _lines_of(root: Path, rel: str) -> list[str] | None:
    try:
        text = (root / rel).read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    return normalize_newlines(text).split("\n")


def _line_total(lines: list[str]) -> int:
    return len(lines) - 1 if lines and lines[-1] == "" else len(lines)


def check_against_repos(
    benchmark: Benchmark, roots: Mapping[str, Path], base_dir: Path
) -> list[Problem]:
    """Check pins, line ranges, anchors and helper files against the real repositories."""
    problems: list[Problem] = []
    base = Path(base_dir).resolve()
    views: dict[str, tuple[Path, set[str]]] = {}
    cache: dict[tuple[str, str], list[str] | None] = {}

    def error(where: str, message: str) -> None:
        problems.append(Problem(ERROR, where, message))

    def lines_for(repo_id: str, rel: str) -> list[str] | None:
        key = (repo_id, rel)
        if key not in cache:
            cache[key] = _lines_of(views[repo_id][0], rel)
        return cache[key]

    def in_repo(where: str, repo_id: str, rel: str) -> bool:
        if repo_id not in views:
            return False
        if rel not in views[repo_id][1]:
            error(where, f"{rel} is not an indexed Python file at this version "
                         "(missing, skipped by the scanner, or not .py)")
            return False
        return True

    def check_range(where: str, repo_id: str, rel: str, start: int, end: int, anchor: str) -> None:
        if not in_repo(where, repo_id, rel):
            return
        lines = lines_for(repo_id, rel)
        if lines is None:
            error(where, f"{rel} could not be read")
            return
        total = _line_total(lines)
        if end > total:
            error(where, f"lines {start}-{end} are beyond the end of {rel} ({total} lines)")
        elif not anchor:
            message = "has no anchor, so a stale line range could not be detected"
            problems.append(Problem(WARNING, where, message))
        elif _squash(anchor) not in _squash("\n".join(lines[start - 1 : end])):
            error(
                where,
                "the anchor text was not found in these lines "
                "(the line numbers may be wrong or stale)",
            )

    def check_helper(where: str, rel: str) -> None:
        target = (base / rel).resolve()
        if base not in target.parents or not target.is_file():
            error(where, f"{rel} was not found next to the benchmark file")

    used = {item.repo for item in benchmark.items}
    for spec in benchmark.repos:
        if spec.id not in used:
            continue
        where = f"repository {spec.id}"
        root = roots.get(spec.id)
        if root is None:
            error(where, "no folder was given (use --repo ID=PATH)")
            continue
        root = Path(root).resolve()
        if not root.is_dir():
            error(where, f"folder not found: {root}")
            continue
        manifest = build_manifest(root)
        views[spec.id] = (root, set(manifest.files))
        if spec.tree_digest and tree_digest(manifest.files) != spec.tree_digest:
            error(where, "the Python files in this folder are not the version the benchmark was "
                         "labeled against (tree digest differs)")
        if spec.commit:
            git = GitRepo(root)
            head = git.head() if git.available() else None
            if head != spec.commit:
                shown = head[:12] if head else "unknown"
                error(where, f"HEAD is {shown} but the benchmark was labeled at {spec.commit[:12]}")
            elif git.is_dirty():
                error(
                    where,
                    "the working tree has uncommitted changes, so it is not the pinned commit",
                )
    for item in benchmark.items:
        where = f"item {item.id}"
        for ev in item.evidence:
            check_range(
                f"{where} evidence {ev.id}", item.repo, ev.file,
                ev.start_line, ev.end_line, ev.anchor,
            )
        if item.impact is not None:
            check_helper(f"{where} impact.diff_file", item.impact.diff_file)
            for rel in item.impact.affected_files:
                in_repo(f"{where} impact.affected_files", item.repo, rel)
            for test in item.impact.affected_tests:
                in_repo(f"{where} impact.affected_tests", item.repo, test.split("::", 1)[0])
        if item.debug is not None:
            check_helper(f"{where} debug.traceback_file", item.debug.traceback_file)
            check_helper(f"{where} debug.gold_patch_file", item.debug.gold_patch_file)
            cause = item.debug.root_cause
            check_range(f"{where} debug.root_cause", item.repo, cause.file,
                        cause.start_line, cause.end_line, cause.anchor)
            for test in item.debug.regression_tests:
                in_repo(f"{where} debug.regression_tests", item.repo, test.split("::", 1)[0])
    return problems


def summarize(benchmark: Benchmark) -> dict:
    items = benchmark.items
    return {
        "items": len(items),
        "verified": sum(1 for i in items if i.label.verified),
        "by_category": dict(sorted(Counter(i.category for i in items).items())),
        "by_split": dict(sorted(Counter(i.split for i in items).items())),
        "by_repo": dict(sorted(Counter(i.repo for i in items).items())),
        "phrasing": dict(sorted(Counter(i.phrasing for i in items).items())),
        "unanswerable_kinds": dict(
            sorted(Counter(i.unanswerable_kind for i in items if i.unanswerable_kind).items())
        ),
        "by_split_category": {
            split: dict(sorted(Counter(i.category for i in items if i.split == split).items()))
            for split in SPLITS if any(i.split == split for i in items)
        },
    }


def format_summary(benchmark: Benchmark) -> str:
    summary = summarize(benchmark)
    lines = [
        f"Benchmark: {benchmark.name} (format version {benchmark.version})",
        f"Items: {summary['items']} (verified {summary['verified']}, "
        f"not verified {summary['items'] - summary['verified']})",
    ]
    for title, key in (("By category", "by_category"), ("By split", "by_split"),
                       ("By repository", "by_repo"), ("Phrasing", "phrasing"),
                       ("Unanswerable kinds", "unanswerable_kinds")):
        if summary[key]:
            lines.append(f"{title}: " + ", ".join(f"{k}={v}" for k, v in summary[key].items()))
    for split, counts in summary["by_split_category"].items():
        lines.append(f"  {split} split: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    for split, digest in sorted(benchmark.digests.items()):
        lines.append(f"Digest of the {split} split: {digest}")
    return "\n".join(lines)
"""Turn core objects into response models."""

from __future__ import annotations

from api.registry import RepoEntry
from api.schemas import (
    ChangesOut,
    FreshnessOut,
    IngestResult,
    RepoOut,
    SearchHit,
    VersionOut,
)
from core.memory.freshness import Freshness
from core.memory.indexer import IndexUpdate
from core.memory.models import FileChanges, VersionRecord

NAME_CAP = 200
SNIPPET_CHARS = 1200


def version_out(version: VersionRecord) -> VersionOut:
    return VersionOut(
        id=version.id, label=version.label, commit=version.commit_hash, dirty=version.dirty,
        branch=version.branch, indexed_at=version.indexed_at, file_count=version.file_count,
        symbol_count=version.symbol_count,
    )


def repo_out(entry: RepoEntry) -> RepoOut:
    return RepoOut(
        id=entry.id, path=str(entry.path), name=entry.name, added_at=entry.added_at,
        indexed_at=entry.indexed_at, version_label=entry.version_label,
    )


def changes_out(changes: FileChanges) -> ChangesOut:
    renamed = [{"old": r.old_path, "new": r.new_path} for r in changes.renamed]
    lists = (changes.added, changes.modified, changes.deleted, renamed)
    return ChangesOut(
        counts={
            "added": len(changes.added), "modified": len(changes.modified),
            "deleted": len(changes.deleted), "renamed": len(changes.renamed),
            "unchanged": len(changes.unchanged),
        },
        added=changes.added[:NAME_CAP], modified=changes.modified[:NAME_CAP],
        deleted=changes.deleted[:NAME_CAP], renamed=renamed[:NAME_CAP],
        truncated=any(len(items) > NAME_CAP for items in lists),
    )


def ingest_result(entry: RepoEntry, update: IndexUpdate, vectors_ready: bool) -> IngestResult:
    stats = update.semantic
    return IngestResult(
        repo=repo_out(entry), version=version_out(update.version),
        created_version=update.created_version, first_index=update.first_index,
        changes=changes_out(update.changes), files_extracted=len(update.files_extracted),
        symbols_extracted=update.symbols_extracted, symbols_total=update.symbols_total,
        graph_mode=update.graph_mode, graph_reason=update.graph_reason,
        embedded=None if stats is None else stats.embedded,
        reused=None if stats is None else stats.reused,
        removed=None if stats is None else stats.removed,
        vectors_ready=vectors_ready, seconds=round(update.seconds, 3),
        notes=list(update.notes), warnings=list(update.warnings),
    )


def freshness_out(fresh: Freshness) -> FreshnessOut:
    return FreshnessOut(
        status=fresh.status, headline=fresh.headline, reasons=list(fresh.reasons),
        indexed_version=version_out(fresh.indexed) if fresh.indexed else None,
        head=fresh.head, dirty=fresh.dirty,
        changes=changes_out(fresh.changes) if fresh.changes else None,
    )


def _float(value) -> float | None:
    return None if value is None else float(value)  # numpy scalars are not JSON-ready


def search_hit(rank: int, hit, include_code: bool) -> SearchHit:
    symbol = hit.symbol
    return SearchHit(
        rank=rank, key=symbol.key, file=symbol.file, start_line=symbol.start_line,
        end_line=symbol.end_line, kind=symbol.kind, qualname=symbol.qualname,
        semantic_score=_float(hit.semantic_score),
        keyword_rank=None if hit.keyword_rank is None else int(hit.keyword_rank),
        keyword_score=_float(hit.keyword_score),
        code=symbol.code[:SNIPPET_CHARS] if include_code else None,
    )
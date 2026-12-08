"""Dependency-graph queries over the stored index. No file is parsed and no model is used."""

from fastapi import APIRouter, Depends, Query

from api.convert import version_out
from api.deps import RepoId, entry_or_404, get_state
from api.errors import NotFound
from api.loaders import stored_context
from api.schemas_analysis import (
    DependentOut,
    DependentsOut,
    GraphSummary,
    NeighborsOut,
    RelationOut,
    SymbolList,
    SymbolOut,
)
from api.security import require_api_key
from api.state import AppState
from core.impact.changes import ChangedUnit
from core.impact.traverse import TraversalConfig, traverse_unit

router = APIRouter(prefix="/v1/repos", tags=["graph"], dependencies=[Depends(require_api_key)])
RELATION_CAP = 200
NOTE = (
    "Confirmed edges are relationships the analysis resolved. Uncertain ones (for example a "
    "call on an object of unknown type) list candidates and are NOT confirmed. Dynamic calls "
    "are invisible to static analysis."
)
SymbolQuery = Query(min_length=1, max_length=500, description="a symbol key from /graph/symbols")


def _counts(values) -> dict[str, int]:
    found = {}
    for key, count in dict(values).items():
        name = "/".join(str(part) for part in key) if isinstance(key, tuple) else str(key)
        found[name] = int(count)
    return found


def symbol_out(symbol) -> SymbolOut:
    return SymbolOut(
        key=symbol.key, file=symbol.file, kind=symbol.kind, qualname=symbol.qualname,
        start_line=symbol.start_line, end_line=symbol.end_line,
    )


def relation_out(rel) -> RelationOut:
    return RelationOut(
        kind=rel.kind, certainty=rel.certainty, source=rel.source, source_label=rel.source_label,
        target=rel.target, target_label=rel.target_label, file=rel.file, line=rel.line,
        reason=rel.reason, candidates=[str(c) for c in rel.candidates][:5],
    )


def dependent_out(dep) -> DependentOut:
    return DependentOut(
        label=dep.label, file=dep.file, kind=dep.kind, depth=dep.depth, status=dep.status,
        why=dep.explain(),
    )


def known_symbol(context, key: str):
    symbol = context.symbols.get(key)
    if symbol is None:
        raise NotFound(f"There is no symbol {key!r} in the index.", code="symbol_not_found")
    return symbol


@router.get("/{repo_id}/graph/summary", response_model=GraphSummary)
def graph_summary(repo_id: RepoId, state: AppState = Depends(get_state)) -> GraphSummary:
    context, version = stored_context(state, entry_or_404(state, repo_id))
    stats = context.graph.stats
    return GraphSummary(
        version=version_out(version), files_analyzed=int(stats.files_analyzed),
        files_skipped=int(stats.files_skipped), nodes=_counts(stats.nodes),
        edges=_counts(stats.edges), ignored=_counts(stats.ignored),
    )


@router.get("/{repo_id}/graph/symbols", response_model=SymbolList)
def graph_symbols(
    repo_id: RepoId, q: str = Query("", max_length=200),
    limit: int = Query(50, ge=1, le=200), state: AppState = Depends(get_state),
) -> SymbolList:
    """Find symbols by part of their name or file path (case-insensitive)."""
    context, _ = stored_context(state, entry_or_404(state, repo_id))
    needle = q.strip().lower()
    found = [
        s for s in context.symbols.values()
        if not needle or needle in s.qualname.lower() or needle in s.file.lower()
    ]
    found.sort(key=lambda s: (s.file, s.start_line, s.qualname))
    return SymbolList(
        total=len(found), truncated=len(found) > limit,
        symbols=[symbol_out(s) for s in found[:limit]],
    )


@router.get("/{repo_id}/graph/neighbors", response_model=NeighborsOut)
def graph_neighbors(
    repo_id: RepoId, symbol: str = SymbolQuery, state: AppState = Depends(get_state)
) -> NeighborsOut:
    """Direct callers and callees of one symbol, with their certainty."""
    context, _ = stored_context(state, entry_or_404(state, repo_id))
    target = known_symbol(context, symbol)
    graph = context.graph
    callers = graph.callers_of(symbol)
    seen = {(r.source, r.line, r.target) for r in callers}
    possible = [
        r for r in graph.possible_callers_of(symbol)
        if (r.source, r.line, r.target) not in seen
    ]
    return NeighborsOut(
        symbol=symbol_out(target),
        callers=[relation_out(r) for r in callers[:RELATION_CAP]],
        callees=[relation_out(r) for r in graph.callees_of(symbol)[:RELATION_CAP]],
        possible_callers=[relation_out(r) for r in possible[:RELATION_CAP]],
        note=NOTE,
    )


@router.get("/{repo_id}/graph/dependents", response_model=DependentsOut)
def graph_dependents(
    repo_id: RepoId, symbol: str = SymbolQuery, max_depth: int = Query(4, ge=1, le=5),
    max_dependents: int = Query(60, ge=1, le=200), state: AppState = Depends(get_state),
) -> DependentsOut:
    """Transitive dependents: KNOWN (every link confirmed) apart from INFERRED (at least one
    uncertain link), plus the tests that reach the symbol."""
    context, _ = stored_context(state, entry_or_404(state, repo_id))
    target = known_symbol(context, symbol)
    unit = ChangedUnit(target.key, target.file, target.kind, target.qualname)
    config = TraversalConfig(max_depth=max_depth, max_dependents=max_dependents)
    result = traverse_unit(context.graph, unit, config)
    return DependentsOut(
        symbol=symbol_out(target),
        known=[dependent_out(d) for d in result.known],
        inferred=[dependent_out(d) for d in result.inferred],
        known_tests=[dependent_out(d) for d in result.known_tests],
        inferred_tests=[dependent_out(d) for d in result.inferred_tests],
        truncated=result.truncated, notes=list(result.notes), note=NOTE,
    )
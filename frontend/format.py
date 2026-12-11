"""Pure formatting helpers (no Streamlit, no network), so they are easy to test."""

from __future__ import annotations

KINDS = {"fresh": "success", "behind": "info", "stale": "error", "not_indexed": "warning"}


def error_text(exc) -> str:
    """A message for people: what failed, the field problems if any, and the request id."""
    text = exc.message
    if isinstance(exc.details, list):
        fields = [
            f"{d.get('field') or 'request'}: {d.get('message')}"
            for d in exc.details if isinstance(d, dict)
        ]
        if fields:
            text += " (" + "; ".join(fields) + ")"
    tag = exc.code + (f", request {exc.request_id}" if exc.request_id else "")
    return f"{text} [{tag}]"


def freshness_kind(status: str) -> str:
    return KINDS.get(status, "warning")


def version_text(version: dict | None) -> str:
    if not version:
        return "no indexed version"
    branch = f", branch {version['branch']}" if version.get("branch") else ""
    return f"version {version['label']} (indexed {version['indexed_at']}{branch})"


def score(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def ingest_lines(result: dict) -> list[str]:
    c = result["changes"]["counts"]
    lines = [
        f"Indexed {version_text(result['version'])}",
        f"Files: {c['added']} added, {c['modified']} modified, {c['deleted']} deleted, "
        f"{c['renamed']} renamed, {c['unchanged']} unchanged",
        f"Symbols: {result['symbols_extracted']} re-extracted from {result['files_extracted']} "
        f"file(s); {result['symbols_total']} in total",
    ]
    if result.get("embedded") is not None:
        lines.append(
            f"Embeddings: {result['embedded']} computed, {result['reused']} reused, "
            f"{result['removed']} removed"
        )
    lines.append(f"Graph: {result['graph_mode']} - {result['graph_reason']}")
    lines += [f"Note: {n}" for n in result["notes"]]
    lines += [f"Warning: {w}" for w in result["warnings"]]
    return lines


def repo_rows(repos: list[dict]) -> list[dict]:
    return [
        {"name": r["name"], "id": r["id"], "version": r["version_label"] or "not indexed",
         "indexed at": r["indexed_at"] or "-", "path": r["path"]}
        for r in repos
    ]


def hit_rows(hits: list[dict]) -> list[dict]:
    return [
        {"rank": h["rank"], "where": f"{h['file']}:{h['start_line']}-{h['end_line']}",
         "symbol": h["qualname"], "kind": h["kind"], "semantic": score(h["semantic_score"]),
         "keyword rank": h["keyword_rank"] if h["keyword_rank"] is not None else "-"}
        for h in hits
    ]


def citation_rows(citations: list[dict]) -> list[dict]:
    return [
        {"citation": c["id"], "where": c["location"], "symbol": c["symbol"],
         "version": c["version"], "commit": (c.get("commit") or "-")[:12],
         "valid": "-" if c.get("valid") is None else c["valid"]}
        for c in citations
    ]


def history_rows(answers: list[dict]) -> list[dict]:
    return [
        {"id": a["id"], "asked at": a["asked_at"], "question": a["question"],
         "status": a["status"], "version": a["version_label"],
         "state": "OUTDATED" if a["outdated"] else "valid", "index was": a["freshness"]}
        for a in answers
    ]


def relation_rows(relations: list[dict]) -> list[dict]:
    return [
        {"certainty": r["certainty"].upper(), "kind": r["kind"], "from": r["source_label"],
         "to": r["target_label"], "where": f"{r['file']}:{r['line']}", "why": r["reason"]}
        for r in relations
    ]


def dependent_rows(deps: list[dict]) -> list[dict]:
    return [
        {"code": d["label"], "file": d["file"], "kind": d["kind"], "depth": d["depth"],
         "why": d["why"]}
        for d in deps
    ]


def comparison_rows(comparisons: list[dict]) -> list[dict]:
    """Raw paired comparisons. The words 'improvement' and 'regression' live in the
    server-generated report, not here."""
    return [
        {"primary": c["primary"], "comparison": f"{c['first']} vs {c['second']}",
         "metric": c["metric"], "group": c["group"], "items": c["n"],
         "difference": score(c["mean_difference"]), "low": score(c["low"]),
         "high": score(c["high"]), "interval excludes 0": c["excludes_zero"],
         "better/worse counts": f"{len(c['wins'])} / {len(c['losses'])} / tied {c['ties']}"}
        for c in comparisons
    ]


def fmt_stat(stat: dict | None) -> str:
    if not isinstance(stat, dict) or "mean" not in stat:
        return "-"
    text = f"{stat['mean']:.2f}"
    if stat.get("low") is not None:
        text += f" [{stat['low']:.2f}-{stat['high']:.2f}]"
    return text


def available_groups(summary: dict) -> list[str]:
    return sorted({g for groups in summary.values() for g in groups})


def available_metrics(summary: dict, group: str) -> list[str]:
    found = set()
    for groups in summary.values():
        for name, stat in groups.get(group, {}).items():
            if isinstance(stat, dict) and "mean" in stat:
                found.add(name)
    return sorted(found)


def summary_table(
    summary: dict, systems: list[str], group: str, metrics: list[str]
) -> list[dict]:
    rows = []
    for system in systems:
        entry = summary.get(system, {}).get(group)
        if not entry:
            continue
        row = {"system": system, "items": entry.get("_n_items")}
        row.update({m: fmt_stat(entry.get(m)) for m in metrics})
        rows.append(row)
    return rows
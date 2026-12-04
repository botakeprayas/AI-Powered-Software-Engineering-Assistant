"""Builders for the metric tests: hand-made items and records with known answers."""

from __future__ import annotations

from core.experiments.benchmark import (
    DebugTask,
    GoldEvidence,
    ImpactTask,
    Item,
    Label,
    RequiredFact,
)

LABEL = Label("fx", "2026-11-02", "read_code", True, "fx", "2026-11-03", True, "")


def gold(ident: str, file: str, start: int, end: int) -> GoldEvidence:
    return GoldEvidence(ident, file, start, end, "primary", "", "")


def fact(ident: str, *evidence: str) -> RequiredFact:
    return RequiredFact(ident, f"fact {ident}", tuple(evidence))


def make_item(item_id="q1", category="cross_file", evidence=(), facts=(), forbidden=(),
              impact=None, debug=None) -> Item:
    return Item(
        item_id, "r", "dev", category, "paraphrase", "a question that is long enough",
        tuple(evidence), tuple(facts), tuple(forbidden),
        "plausible_but_absent" if category == "unanswerable" else "", "", "", impact, debug, LABEL,
    )


def impact_task(files, tests=()) -> ImpactTask:
    return ImpactTask("d.diff", "old", tuple(files), tuple(tests), "reading")


def debug_task(cause: GoldEvidence) -> DebugTask:
    return DebugTask("tb.txt", cause, "fix.diff", ("tests/test_x.py::test_y",), "injected_bug")


def entry(rank: int, file: str, start: int, end: int, **extra) -> dict:
    return {"rank": rank, "file": file, "start": start, "end": end, **extra}


def evidence(ident: str, file: str, start: int, end: int, **extra) -> dict:
    return {"id": ident, "file": file, "start": start, "end": end, **extra}


def claim(label: str, ids, text="a claim", verdict="supported", kept=True) -> dict:
    return {"label": label, "kind": "fact", "text": text, "evidence_ids": list(ids),
            "verdict": verdict, "kept": kept}


def answer_rec(retrieved=(), evidence_list=(), claims=(), status="answered", abstained=False, **extra):
    return {"type": "answer", "status": status, "abstained": abstained, "retrieved": list(retr)}
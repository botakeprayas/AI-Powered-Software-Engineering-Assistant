"""Blinded human grading sheets and their import.

Two sheets are exported: one grades whole answers against the gold facts, the other audits a
random sample of final claims against the code they cite. System names never appear in a sheet.
The key that maps rows back to systems is a separate file. Do not open it until you are done.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

from core.experiments.metrics import cited_evidence, kept_claims
from core.experiments.rundata import RunData
from core.experiments.stats import wilson_interval

ANSWER_GRADES = ("correct", "partial", "incorrect")
AUDIT_GRADES = ("supported", "partial", "not_supported", "unclear")
CODE_CHARS = 1200
INSTRUCTIONS = """GRADING INSTRUCTIONS (read before you start; do not open the key files)

answer sheet: for each row, compare the ANSWER with the REQUIRED FACTS and the gold locations.
  correct    every required fact is stated correctly, and nothing in the answer is wrong
  partial    some required facts are stated correctly, or all are stated with a small error
  incorrect  the key facts are missing or wrong, or the answer contradicts the code
  Judge the claims, not the style. A claim that cites the right place but says something
  false is wrong. Use the repository at the pinned commit if you need to check.

audit sheet: for each row, decide whether the CITED CODE supports the CLAIM.
  supported / partial / not_supported / unclear (use unclear sparingly)

Fill only the grade column (and notes if you like). Leave nothing blank.
Do not look at which system produced a row. Do not grade the same rows twice.
"""


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def gold_locations(item) -> str:
    return "; ".join(f"{g.file}:{g.start_line}-{g.end_line}" for g in item.evidence)


def _where(rec: dict, evidence_id: str) -> str:
    for e in rec.get("evidence", []):
        if e["id"] == evidence_id:
            return f"{e['file']}:{e['start']}-{e['end']}"
    return evidence_id


def answer_text(rec: dict) -> str:
    """The final answer as a grader should see it: kept claims with the code locations they cite."""
    lines = []
    for claim in kept_claims(rec):
        places = "; ".join(_where(rec, i) for i in claim.get("evidence_ids", []))
        lines.append(f"- {claim['text']} [{places}]")
    return "\n".join(lines)


def export_answer_sheet(run: RunData, out_dir: Path, seed: int = 0) -> dict:
    """Whole-answer grading. Abstentions, errors and answers with no claims are graded
    automatically (0), so they are not on the sheet."""
    items = run.items
    entries = []
    for rec in run.answers:
        item = items.get(rec["item"])
        if item is None or not item.answerable or rec.get("status") == "error":
            continue
        if not kept_claims(rec):
            continue
        entries.append((item, rec))
    entries.sort(key=lambda e: (e[1]["item"], e[1]["system"], e[1]["repeat"]))
    random.Random(seed).shuffle(entries)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet, key = [], []
    for number, (item, rec) in enumerate(entries, start=1):
        row_id = f"a{number:03d}"
        facts = " || ".join(f"{f.id}: {f.text}" for f in item.facts)
        forbidden = " || ".join(item.forbidden)
        sheet.append([
            row_id, item.question, facts, forbidden, gold_locations(item),
            answer_text(rec), "", "",
        ])
        key.append([row_id, rec["item"], rec["system"], rec["repeat"]])
    header = ["row", "question", "required_facts", "forbidden_claims", "gold_locations",
              "answer", "grade", "notes"]
    _write_csv(out_dir / "answer_sheet.csv", header, sheet)
    _write_csv(out_dir / "answer_key.csv", ["row", "item", "system", "repeat"], key)
    (out_dir / "GRADING_INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    return {"rows": len(sheet), "dir": str(out_dir)}


def _excerpt(entry: dict) -> str:
    code = entry.get("code", "(code was not logged)")[:CODE_CHARS]
    return f"{entry['file']}:{entry['start']}-{entry['end']}\n{code}"


def export_audit_sheet(run: RunData, out_dir: Path, per_system: int = 15, seed: int = 0) -> dict:
    """A random sample of FINAL claims (the same number per system, when available)."""
    by_system: dict[str, list[tuple]] = {}
    for rec in run.answers:
        if rec.get("status") == "error":
            continue
        for claim in kept_claims(rec):
            by_system.setdefault(rec["system"], []).append((rec, claim))
    rng = random.Random(seed)
    chosen = []
    for system in sorted(by_system):
        pool = sorted(
            by_system[system], key=lambda c: (c[0]["item"], c[0]["repeat"], c[1]["label"])
        )
        chosen += rng.sample(pool, min(per_system, len(pool)))
    rng.shuffle(chosen)
    sheet, key = [], []
    missing_code = 0
    for number, (rec, claim) in enumerate(chosen, start=1):
        row_id = f"c{number:03d}"
        wanted = claim.get("evidence_ids", [])
        cited = [e for e in cited_evidence(rec) if e["id"] in wanted]
        if any("code" not in e for e in cited):
            missing_code += 1
        code = "\n---\n".join(_excerpt(e) for e in cited)
        sheet.append([row_id, claim["text"], code or "(no cited code)", "", ""])
        key.append([row_id, rec["item"], rec["system"], rec["repeat"], claim["label"]])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ["row", "claim", "cited_code", "judgment", "notes"]
    _write_csv(out_dir / "audit_sheet.csv", header, sheet)
    _write_csv(out_dir / "audit_key.csv", ["row", "item", "system", "repeat", "label"], key)
    (out_dir / "GRADING_INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    counts = Counter(k[2] for k in key)
    return {"rows": len(sheet), "per_system": dict(sorted(counts.items())), "no_code": missing_code}


def _read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_grades(
    sheet: Path, key: Path, column: str, valid: tuple[str, ...], key_columns: tuple[str, ...]
) -> tuple[dict, list[str]]:
    """Grades by (item, system, repeat[, label]). Problems are returned, never raised."""
    problems: list[str] = []
    try:
        keyed = {row["row"]: row for row in _read_rows(Path(key))}
        graded = _read_rows(Path(sheet))
    except (OSError, KeyError, csv.Error, UnicodeDecodeError) as exc:
        return {}, [f"could not read the grading files: {exc}"]
    grades: dict = {}
    seen: set[str] = set()
    for row in graded:
        row_id = (row.get("row") or "").strip()
        if row_id in seen:
            problems.append(f"row {row_id} appears twice")
            continue
        seen.add(row_id)
        if row_id not in keyed:
            problems.append(f"row {row_id} is not in the key")
            continue
        value = (row.get(column) or "").strip().lower()
        if not value:
            problems.append(f"row {row_id} has no {column}")
        elif value not in valid:
            problems.append(f"row {row_id}: {value!r} is not one of {', '.join(valid)}")
        else:
            info = keyed[row_id]
            parts = [info[c] for c in key_columns]
            parts[2] = int(parts[2])
            grades[tuple(parts)] = value
    for row_id in keyed:
        if row_id not in seen:
            problems.append(f"row {row_id} is in the key but missing from the sheet")
    return grades, problems


def read_answer_grades(sheet: Path, key: Path) -> tuple[dict, list[str]]:
    return read_grades(sheet, key, "grade", ANSWER_GRADES, ("item", "system", "repeat"))


def read_audit_grades(sheet: Path, key: Path) -> tuple[dict, list[str]]:
    columns = ("item", "system", "repeat", "label")
    return read_grades(sheet, key, "judgment", AUDIT_GRADES, columns)


def audit_summary(grades: dict) -> dict:
    """Per system: how many sampled final claims were judged not supported (Wilson interval)."""
    result: dict = {}
    for system in sorted({k[1] for k in grades}):
        counts = Counter(v for k, v in grades.items() if k[1] == system)
        judged = sum(counts[g] for g in ("supported", "partial", "not_supported"))
        result[system] = {
            "sampled": sum(counts.values()), "judged": judged, "unclear": counts["unclear"],
            "counts": {g: counts[g] for g in AUDIT_GRADES},
            "not_supported_rate": wilson_interval(counts["not_supported"], judged),
            "note": (
                "claims from the same question are not independent, "
                "so the interval is optimistic"
            ),
        }
    return result
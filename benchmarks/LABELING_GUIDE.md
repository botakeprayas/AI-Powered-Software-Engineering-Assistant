# Labeling guide (Phase 9)

You are the only source of truth. The tools list candidates; they never decide a gold answer.

## Golden rules
1. **Pin the version.** Record the full commit hash (and/or the tree digest from `scripts\bench_validate.py`). Never label against a moving folder.
2. **Label before you look at any system output.** Set `blind_to_system_output` truthfully.
3. **Avoid circularity.** Decide gold by reading code, grep/editor search, running tests, or git history. Do NOT use the semantic index, the dependency graph or the impact tool to decide an answer. `bench_label_helper.py` (plain text search) is allowed; mark `method` as `tool_assisted` and still verify every location by reading.
4. **Anchor every location.** Copy a short exact snippet from the lines into `anchor`.
5. **Do not edit gold after seeing results.** If you find an error later, fix it, write it in the changelog with the reason, and re-run ALL systems.

## Choosing repositories
- Python, with tests, small or medium (so a local 7B model can index and answer in reasonable time).
- Permissive license. Prefer less famous projects (the model may have memorized famous ones).
- At least two repositories not used while building the tool. Your own project may be one, tagged `own_project: true`; report it separately.

## Writing questions
- Natural wording. Make about half `paraphrase` (do not use the code's identifier names) and half `identifier`.
- One question, one clear answer. Avoid "list everything" questions you cannot verify exhaustively.

## Per category
- **single_file:** the answer sits in one file. Gold = the smallest line range that contains the evidence (the function or statements, not the whole file).
- **cross_file:** the answer needs two or more files. Each file's contribution is its own evidence entry with its own required fact.
- **dependency:** "what calls / is called by / imports X". Find callers by reading call sites (grep for the name, then read each hit). Watch for traps: same-named methods in different classes, calls on unknown objects, dynamic calls. Decide each by reading. Gold evidence = the definition plus each real call site.
- **debugging:** take a real bug (the parent commit of a fixing commit) or inject one (`origin: injected_bug`, documented). The traceback must come from really running the failing test on the buggy version. `gold_patch_file` is the real fix diff (source files only); `regression_tests` are tests that fail before and pass after.
- **unanswerable:** a plausible question about something the repository does not contain. Confirm absence by searching the whole repository and reading the likely places; write what you did in `absence_check`. Prefer `plausible_but_absent`.
- **impact:** take a real commit diff (or write one). Gold `affected_files` / `affected_tests` must NOT be the files the diff edits; they are the code that depends on the changed code. Best method: apply the change (or a behaviour change of the same function), run the whole test suite, and record which tests fail (`derivation: executed_change`). Otherwise derive by reading (`reading`) and say so.

## Required facts
2 to 5 atomic, checkable statements per answerable question, each tied to evidence ids. Optionally add `forbidden_claims`: plausible but wrong statements that would make an answer incorrect.

## Verification
- Re-read every item at least a day later, check anchors with `scripts\bench_validate.py`, then set `verified: true` with `verified_by` and `verified_date`.
- Re-label a random 20% blind after a week. If locations disagree on more than 1 in 10 items, tighten this guide and re-check.
- Run `scripts\bench_validate.py ... --strict` before any experiment. It refuses unverified or non-blind labels.

## Splits
- `dev`: used for building, prompts and thresholds. `test`: locked. Record its digest (`--digest test`) in PREREGISTRATION.md before the first test run.
- Aim for the same mix of categories in both. Fewer than 10 items in a category means no category-level conclusions.

## Do not
- Put secrets or private code in the benchmark. Commit only the benchmark file and its helper files, not the evaluated repositories.
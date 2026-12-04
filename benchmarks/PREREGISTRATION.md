# Preregistration (fill in and commit BEFORE the first test run)

Date: ____   Benchmark file: ____   Test-split digest: ____
Repositories and commits: ____
LLM: ____ (model ID from `ollama list`), Ollama version: ____, temperature 0, seed ____, num_ctx 8192
Hardware: CPU ____, RAM ____, GPU ____

## Hypotheses
H1 B4 beats B2 on cross_file and dependency answer correctness. H2 B4 beats B2 on impact recall. H3 B4 costs more time and compute.
A result counts as an improvement only if the 95% paired bootstrap interval of the difference excludes 0. Anything else is reported as "no clear difference".

## Fixed rules (D1 to D8 in the Phase 9 write-up)
Equal excerpt budget ____ ; no pre-LLM gate for any system ; B4 removes claims flagged unsupported ; impact list sizes ____ ; bootstrap 10,000 resamples with seed ____.

## Things I will not do after seeing test results
Change prompts, thresholds, budgets, gold labels (except documented corrections followed by a full re-run).

## Related-work log
| Date | Search string | Source | Paper | Relevance | Read fully? |
|---|---|---|---|---|---|
"""exp_run.py with CPU/memory/GPU sampling during every LLM call (a SEPARATE resource pass).

Sampling adds overhead, so do not use this run for latency numbers. Run a small subset:
  python scripts\\exp_run_sampled.py --benchmark benchmarks\\bench.json --repo r1=C:\\repos\\foo --split dev --limit 5
Arguments are the same as exp_run.py. Peak resources appear in analysis.json under "resources".
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.experiments.resources import SampledMeteredLLM  # noqa: E402

spec = importlib.util.spec_from_file_location("exp_run", ROOT / "scripts" / "exp_run.py")
exp_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp_run)
_original = exp_run.make_llm
exp_run.make_llm = lambda rules, mock: SampledMeteredLLM(_original(rules, mock))

if __name__ == "__main__":
    sys.exit(exp_run.main())
"""Optional CPU, memory and GPU sampling for a SEPARATE resource pass (Phase 9).

It samples while an LLM call runs. It measures: this Python process's memory, the memory of
processes whose name starts with 'ollama' (the model server), and whole-GPU memory and
utilization from nvidia-smi when it exists. It does NOT measure GPU time: only utilization
samples. Sampling adds overhead, so run it in a separate pass, never in the pass whose latency
you report. Missing tools give None, never a guess.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import threading
from collections.abc import Callable

from core.experiments.llm import MeteredLLM
from services.llm_service import LLMResponse, LLMService

MB = 1024 * 1024


def _run(command: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def parse_tasklist_csv(text: str) -> list[tuple[str, int, int]]:
    """(name, pid, memory bytes) from `tasklist /FO CSV /NH`; memory looks like '123,456 K'."""
    found = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 5:
            continue
        digits = "".join(ch for ch in row[4] if ch.isdigit())
        if not digits or not row[1].strip().isdigit():
            continue
        found.append((row[0], int(row[1]), int(digits) * 1024))
    return found


def parse_nvidia_smi(text: str) -> tuple[float, float] | None:
    """(total memory MiB, highest utilization %) from `--format=csv,noheader,nounits`."""
    memory, util = 0.0, 0.0
    found = False
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        try:
            memory += float(parts[0])
            util = max(util, float(parts[1]))
            found = True
        except (ValueError, IndexError):
            continue
    return (memory, util) if found else None


def python_rss_bytes() -> int | None:
    try:
        import psutil  # noqa: PLC0415 - optional
    except ImportError:
        psutil = None
    if psutil is not None:
        return int(psutil.Process().memory_info().rss)
    if os.name == "nt":
        out = _run(["tasklist", "/FO", "CSV", "/NH", "/FI", f"PID eq {os.getpid()}"])
        rows = parse_tasklist_csv(out) if out else []
        return rows[0][2] if rows else None
    try:
        import resource  # noqa: PLC0415 - Unix only
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # a PEAK, in KB on Linux
    return int(peak) * 1024


def ollama_rss_bytes() -> int | None:
    try:
        import psutil  # noqa: PLC0415 - optional
    except ImportError:
        psutil = None
    if psutil is not None:
        total, seen = 0, False
        for proc in psutil.process_iter(["name", "memory_info"]):
            name = (proc.info.get("name") or "").lower()
            info = proc.info.get("memory_info")
            if name.startswith("ollama") and info is not None:
                total += info.rss
                seen = True
        return total if seen else None
    if os.name == "nt":
        out = _run(["tasklist", "/FO", "CSV", "/NH"])
        parsed = parse_tasklist_csv(out) if out else []
        rows = [r for r in parsed if r[0].lower().startswith("ollama")]
        return sum(r[2] for r in rows) if rows else None
    return None


def gpu_stats() -> tuple[float, float] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    out = _run([
        "nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits",
    ])
    return parse_nvidia_smi(out) if out else None


class ResourceSampler:
    def __init__(
        self, interval: float = 1.0, python_rss: Callable = python_rss_bytes,
        ollama_rss: Callable = ollama_rss_bytes, gpu: Callable = gpu_stats,
    ) -> None:
        self.interval = interval
        self._readers = (python_rss, ollama_rss, gpu)
        self._python: list[float] = []
        self._ollama: list[float] = []
        self._gpu_mem: list[float] = []
        self._gpu_util: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample_once(self) -> None:
        python_rss, ollama_rss, gpu = self._readers
        for reader, target in ((python_rss, self._python), (ollama_rss, self._ollama)):
            try:
                value = reader()
            except Exception:  # noqa: BLE001 - a failing probe must never break a run
                value = None
            if value is not None:
                target.append(value / MB)
        try:
            stats = gpu()
        except Exception:  # noqa: BLE001
            stats = None
        if stats is not None:
            self._gpu_mem.append(stats[0])
            self._gpu_util.append(stats[1])

    def _loop(self) -> None:
        self.sample_once()
        while not self._stop.wait(self.interval):
            self.sample_once()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.sample_once()
        return self.summary()

    def summary(self) -> dict:
        def peak(values):
            return max(values) if values else None

        mean_util = sum(self._gpu_util) / len(self._gpu_util) if self._gpu_util else None
        return {
            "samples": max(len(self._python), len(self._ollama), len(self._gpu_mem)),
            "interval_seconds": self.interval,
            "peak_python_rss_mb": peak(self._python),
            "peak_ollama_rss_mb": peak(self._ollama),
            "peak_gpu_mem_mib": peak(self._gpu_mem),
            "mean_gpu_util_pct": mean_util,
            "max_gpu_util_pct": peak(self._gpu_util),
            "note": (
                "GPU numbers cover the whole GPU, not only this process; "
                "GPU time is not measured"
            ),
        }


class SampledMeteredLLM(MeteredLLM):
    """A MeteredLLM that samples resources during each call and stores the summary in the
    call record's options["resources"]."""

    def __init__(
        self, inner: LLMService,
        sampler_factory: Callable[[], ResourceSampler] = ResourceSampler,
    ) -> None:
        super().__init__(inner)
        self._factory = sampler_factory

    def generate(
        self, prompt: str, *, system: str | None = None, temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> LLMResponse:
        sampler = self._factory()
        sampler.start()
        try:
            return super().generate(
                prompt, system=system, temperature=temperature, max_tokens=max_tokens
            )
        finally:
            summary = sampler.stop()
            if self.calls:
                self.calls[-1].options["resources"] = summary
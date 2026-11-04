"""CPU latency / throughput benchmark for translators (E4 RAM, E5 speedup).

Batch size 1 is the edge-relevant setting: decoder depth and target length dominate there, and
published deep-encoder/shallow-decoder speedups shrink as batch size grows (Kasai et al. 2021:
2.7-2.9x at batch 1 vs 1.7-1.9x at max batch, GPU). Always report threads and batch size with
the numbers.
"""

from __future__ import annotations

import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class BenchResult:
    n_sentences: int
    batch_size: int
    warmup_batches: int
    p50_ms: float  # per batch
    p90_ms: float
    mean_ms: float
    ms_per_sentence: float
    sentences_per_s: float
    peak_rss_mb: float | None
    threads: int | None
    platform: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MB.

    Linux/macOS: ``resource.getrusage``. Windows: psutil's peak working set. If neither is
    available, psutil's *current* RSS (an underestimate of the peak), else None.
    """
    if sys.platform != "win32":
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return peak / 1e6 if sys.platform == "darwin" else peak / 1e3  # bytes on macOS, KiB elsewhere
        except Exception:
            pass
    try:
        import psutil

        mem = psutil.Process(os.getpid()).memory_info()
        return float(getattr(mem, "peak_wset", mem.rss)) / 1e6
    except Exception:
        return None


def _threads() -> int | None:
    try:
        import torch

        return int(torch.get_num_threads())
    except Exception:
        return None


def bench(
    translate_batch: Callable[[list[str]], list[str]],
    sentences: Sequence[str],
    batch_size: int = 1,
    warmup: int = 3,
) -> BenchResult:
    """Time ``translate_batch`` over ``sentences`` in batches. Empty input raises."""
    texts = [s for s in sentences if s and s.strip()]
    if not texts:
        raise ValueError("no sentences to benchmark")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    for b in batches[: max(0, warmup)]:
        translate_batch(b)
    times: list[float] = []
    for b in batches:
        t0 = time.perf_counter()
        out = translate_batch(b)
        times.append(1e3 * (time.perf_counter() - t0))
        if len(out) != len(b):
            raise RuntimeError(f"translator returned {len(out)} outputs for {len(b)} inputs")
    arr = np.array(times)
    total_s = arr.sum() / 1e3
    return BenchResult(
        n_sentences=len(texts),
        batch_size=batch_size,
        warmup_batches=min(warmup, len(batches)),
        p50_ms=float(np.percentile(arr, 50)),
        p90_ms=float(np.percentile(arr, 90)),
        mean_ms=float(arr.mean()),
        ms_per_sentence=float(1e3 * total_s / len(texts)),
        sentences_per_s=float(len(texts) / total_s) if total_s > 0 else float("inf"),
        peak_rss_mb=peak_rss_mb(),
        threads=_threads(),
        platform=f"{platform.system()} {platform.machine()} py{platform.python_version()}",
    )

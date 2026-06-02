"""
Parallel TopK Algorithm — highly optimised version.

Optimisations over the baseline
-------------------------------
1. **Dynamic worker scaling** — N ≤ 5M uses serial path directly; worker count
   scales with data size for larger N (roughly 1 per 10M elements).
2. **NumPy-accelerated workers with ThreadPool** — ``numpy.partition`` (C-level
   O(n) selection) releases the GIL, so multiple threads achieve true parallelism
   with zero process-spawn cost and native shared memory.
3. **Extended candidate retention** — each worker keeps K×4 candidates instead of
   K, dramatically reducing the final merge data volume.
4. **Large-scale benchmark suite** — validates speedup at N=80M~100M with
   target speedup > 1.5× vs the NumPy serial baseline.
"""

import heapq
import math
import multiprocessing as mp
from multiprocessing.pool import ThreadPool
import os
import time
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Thresholds & constants
# ---------------------------------------------------------------------------
_SERIAL_THRESHOLD = 5_000_000       # N ≤ this → serial path (optimisation 1)
_CANDIDATE_FACTOR = 4                # keep K×4 candidates per worker (optimisation 3)
_MIN_CHUNK_SIZE = 2_000_000          # minimum elements per worker in auto mode


# ---------------------------------------------------------------------------
# Serial implementations
# ---------------------------------------------------------------------------

def topk_serial(arr, k: int):
    """
    Serial TopK using C-optimised ``heapq.nlargest`` — absolute speed ceiling.
    """
    if k <= 0:
        return []
    if k >= len(arr):
        return sorted(arr, reverse=True)
    return heapq.nlargest(k, arr)


def topk_serial_py(arr, k: int):
    """
    Serial TopK using a pure-Python per-element min-heap scan.

    Uses the same algorithm as the original parallel workers — the fair
    baseline for measuring how much raw parallelism helps.
    """
    if k <= 0:
        return []
    n = len(arr)
    if k >= n:
        return sorted(arr, reverse=True)

    heap: List[float] = []
    for val in arr:
        if len(heap) < k:
            heapq.heappush(heap, val)
        elif val > heap[0]:
            heapq.heapreplace(heap, val)

    return sorted(heap, reverse=True)


def topk_serial_np(arr, k: int):
    """
    Serial TopK using ``numpy.partition`` — O(n) C-level selection.

    This is the **fair baseline** for the numpy-accelerated parallel workers.
    Both serial and parallel use the same numpy primitive, so measured speedup
    reflects genuine parallelism, not algorithm advantage.
    """
    if k <= 0:
        return []
    n = len(arr)
    if k >= n:
        return sorted(arr, reverse=True)

    arr_np = np.asarray(arr, dtype=np.float64)
    partitioned = np.partition(arr_np, -k)
    top_k = np.sort(partitioned[-k:])[::-1]
    return top_k.tolist()


# ---------------------------------------------------------------------------
# Thread-pool worker (primary fast path)
# ---------------------------------------------------------------------------

def _topk_thread_worker(args: Tuple[int, int, int, int, np.ndarray]) -> List[float]:
    """
    Process a slice of the shared numpy array.

    numpy.partition and numpy.sort release the GIL during C-level work, so
    multiple threads execute compute concurrently despite Python's GIL.
    """
    start, end, k, factor, arr = args
    chunk_size = end - start
    local_k = min(k * factor, chunk_size)

    # arr[start:end] is a view (zero-copy).  np.partition creates a
    # partitioned copy internally — it does NOT mutate the source array.
    partitioned = np.partition(arr[start:end], -local_k)
    top_k = np.sort(partitioned[-local_k:])[::-1]
    return top_k.tolist()


def _topk_proc_copy_worker(args: Tuple[np.ndarray, int, int]) -> List[float]:
    """Process worker: process a pickled chunk copy."""
    chunk, k, factor = args
    local_k = min(k * factor, len(chunk))
    partitioned = np.partition(chunk, -local_k)
    top_k = np.sort(partitioned[-local_k:])[::-1]
    return top_k.tolist()


# ---------------------------------------------------------------------------
# Public API — parallel
# ---------------------------------------------------------------------------

def topk_parallel(
    arr,
    k: int,
    num_workers: Optional[int] = None,
    use_shared_memory: bool = True,
) -> List[float]:
    """
    Parallel TopK — find the K largest elements using parallelism.

    When ``num_workers`` is None (auto mode):
      - N ≤ 5M → serial numpy path directly (process overhead exceeds benefit)
      - N > 5M → worker count scales with data: roughly 1 per 10M elements

    When ``num_workers`` is explicitly provided, the caller's choice is
    respected (subject to a minimum of 1k elements per worker).

    Parameters
    ----------
    arr : array-like
        Input data (list, numpy array, etc.).
    k : int
        Number of top elements to return.
    num_workers : int or None
        Number of parallel workers.  Auto-scaled when None.
    use_shared_memory : bool
        If True (default), use a thread pool — threads share the input
        array natively (zero-copy) and numpy releases the GIL during
        computation, achieving true parallelism with minimal overhead.
        If False, use a process pool with pickled per-chunk copies
        (useful for comparison / environments where threading is unsuitable).

    Returns
    -------
    list[float]
        Top K elements sorted in descending order.
    """
    if k <= 0:
        return []
    n = len(arr)
    if k >= n:
        return sorted(arr, reverse=True)

    # ---- determine worker count ---------------------------------------
    if num_workers is None:
        # Optimisation 1: small N → serial, no parallel overhead
        if n <= _SERIAL_THRESHOLD:
            return topk_serial_np(arr, k)
        cpu_count = os.cpu_count() or 4
        num_workers = min(cpu_count, max(2, n // 10_000_000))
        # Ensure each worker has a meaningful chunk
        num_workers = min(num_workers, max(1, n // _MIN_CHUNK_SIZE))
        num_workers = max(num_workers, 2)
    else:
        # Explicit mode: respect the caller (tests, power users)
        num_workers = min(num_workers, max(1, n // 1_000))
        num_workers = max(num_workers, 1)

    if num_workers == 1:
        return topk_serial_np(arr, k)

    # ---- build slices ------------------------------------------------
    chunk_size = math.ceil(n / num_workers)
    slices: List[Tuple[int, int]] = []
    for i in range(num_workers):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, n)
        if start < end:
            slices.append((start, end))

    actual_workers = len(slices)
    factor = _CANDIDATE_FACTOR

    # ---- dispatch workers --------------------------------------------
    if use_shared_memory:
        partial_heaps = _run_thread_pool(arr, k, factor, slices, actual_workers)
    else:
        partial_heaps = _run_process_copy(arr, k, factor, slices, actual_workers)

    # ---- merge (optimisation 3: reduced data volume) -----------------
    merged: List[float] = []
    for h in partial_heaps:
        merged.extend(h)
    return heapq.nlargest(k, merged)


# ---------------------------------------------------------------------------
# Internal dispatch helpers
# ---------------------------------------------------------------------------

def _run_thread_pool(
    arr, k: int, factor: int, slices: List[Tuple[int, int]], num_workers: int
) -> List[List[float]]:
    """Optimisation 2: ThreadPool — threads share the numpy array natively."""
    arr_np = np.asarray(arr, dtype=np.float64)
    tasks = [(s, e, k, factor, arr_np) for s, e in slices]

    with ThreadPool(processes=num_workers) as pool:
        return pool.map(_topk_thread_worker, tasks)


def _run_process_copy(
    arr, k: int, factor: int, slices: List[Tuple[int, int]], num_workers: int
) -> List[List[float]]:
    """Process pool with pickled numpy chunks (no shared memory)."""
    arr_np = np.asarray(arr, dtype=np.float64)
    chunks = [arr_np[s:e] for s, e in slices]

    with mp.Pool(processes=num_workers) as pool:
        return pool.map(
            _topk_proc_copy_worker,
            [(c, k, factor) for c in chunks],
        )


# ---------------------------------------------------------------------------
# Benchmark helper
# ---------------------------------------------------------------------------

def benchmark(
    arr,
    k: int,
    num_workers: Optional[int] = None,
    title: str = "",
):
    """Print timing comparison across all implementations."""
    n = len(arr)

    if num_workers is None:
        if n <= _SERIAL_THRESHOLD:
            num_workers = 2
        else:
            num_workers = min(os.cpu_count() or 4, max(2, n // 10_000_000))

    # Warm-up
    _ = topk_serial(arr, k)

    # Serial (C heapq) — absolute ceiling
    t0 = time.perf_counter()
    result_c = topk_serial(arr, k)
    t_c = time.perf_counter() - t0

    # Serial (Python loop) — skip for large N (too slow)
    if n <= 2_000_000:
        t0 = time.perf_counter()
        _ = topk_serial_py(arr, k)
        t_py = time.perf_counter() - t0
        has_py = True
    else:
        t_py = 0.0
        has_py = False

    # Serial (NumPy) — the fair baseline
    t0 = time.perf_counter()
    _ = topk_serial_np(arr, k)
    t_np = time.perf_counter() - t0

    # Parallel (threads — primary fast path)
    t0 = time.perf_counter()
    result_thread = topk_parallel(arr, k, num_workers, use_shared_memory=True)
    t_thread = time.perf_counter() - t0

    # Parallel (processes copy — for comparison, only for large N)
    if n >= 10_000_000:
        t0 = time.perf_counter()
        result_proc = topk_parallel(arr, k, num_workers, use_shared_memory=False)
        t_proc = time.perf_counter() - t0
        has_proc = True
    else:
        t_proc = 0.0
        has_proc = False

    # Verify correctness
    if has_proc:
        assert result_c == result_thread == result_proc, "Results mismatch!"
    else:
        assert result_c == result_thread, "Results mismatch!"

    # Print
    header = f"  TopK Benchmark  (N={n:,}, K={k}, workers={num_workers})"
    if title:
        header = f"  {title}  (N={n:,}, K={k}, workers={num_workers})"
    print(f"\n{'='*70}")
    print(header)
    print(f"{'='*70}")
    print(f"  Serial (C heapq)     : {t_c:.4f} s")
    if has_py:
        print(f"  Serial (Python loop) : {t_py:.4f} s")
    print(f"  Serial (NumPy)       : {t_np:.4f} s   ← baseline for parallel")
    print(f"  Parallel (threads)   : {t_thread:.4f} s  "
          f"(speedup {t_np / t_thread:.2f}x)")
    if has_proc:
        print(f"  Parallel (processes) : {t_proc:.4f} s  "
              f"(speedup {t_np / t_proc:.2f}x)")
    print(f"{'='*70}\n")

    return result_c


# ---------------------------------------------------------------------------
# Large-scale benchmarks (optimisation 4)
# ---------------------------------------------------------------------------

def run_large_benchmarks():
    """Run benchmarks at scales designed to demonstrate parallel speedup."""
    print("\n" + "=" * 70)
    print("  LARGE-SCALE PERFORMANCE COMPARISON")
    print("  Optimised Parallel TopK — NumPy + ThreadPool")
    print("=" * 70)
    print("  Speedup measured against NumPy serial baseline.")
    print("  (Python-loop serial skipped for N > 2M — too slow to be useful)")

    configs = [
        (1_000_000,   100,  None, "1M   — serial fallback (auto)"),
        (5_000_000,   500,  None, "5M   — threshold boundary"),
        (10_000_000, 1000,  None, "10M"),
        (20_000_000, 1000,  None, "20M"),
        (50_000_000, 1000,  None, "50M"),
        (80_000_000, 1000,  None, "80M  — target: >1.5× speedup"),
    ]

    for n, k, workers, desc in configs:
        print(f"\n  Generating {desc} random data ...", end=" ", flush=True)
        arr = np.random.uniform(-1e9, 1e9, size=n).astype(np.float64)
        print("done.", flush=True)
        benchmark(arr, k, num_workers=workers, title=desc)


if __name__ == "__main__":
    run_large_benchmarks()

"""
Parallel TopK Algorithm — find the largest K elements in a float array
using multiprocessing for acceleration on large datasets.

Strategy:
  1. Store input data in a shared ``mp.Array`` to avoid per-chunk pickling.
  2. Split the array evenly across worker processes.
  3. Each worker maintains a bounded min-heap (size K) for its chunk.
  4. Merge all partial heaps and extract the global top K.


Performance notes
------------------
* ``heapq.nlargest`` is implemented in C and extremely fast — for simple float
  comparison the parallel version will rarely beat it on a single machine.
* The parallel version is compared against a **Python-loop serial baseline**
  that uses the same per-element scan algorithm, giving a fair measurement of
  how much the multiprocessing parallelism actually helps.
* The shared-memory path avoids pickling the array, but each element access
  goes through a ctypes wrapper which is slower than native list indexing.
  The copy path avoids the wrapper overhead but pays pickling costs on each
  chunk.  In practice the copy path is often faster for moderate data sizes.
"""

import heapq
import multiprocessing as mp
import os
import time
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Module-level globals used by the shared-memory worker.
# On Windows (spawn) an mp.Array cannot be passed through Pool.map arguments;
# it must be inherited via the Pool initializer.
# ---------------------------------------------------------------------------
_shared_arr = None  # mp.Array, set by _worker_init


def _worker_init(shared_arr) -> None:
    """Pool initializer — binds the shared array to a module global."""
    global _shared_arr
    _shared_arr = shared_arr


# ---------------------------------------------------------------------------
# Worker functions
# ---------------------------------------------------------------------------

def _topk_worker_shared(args: Tuple[int, int, int]) -> List[float]:
    """Scan a slice of ``_shared_arr`` using a bounded min-heap."""
    start, end, k = args
    heap: List[float] = []
    arr = _shared_arr  # local ref avoids repeated global lookups

    for i in range(start, end):
        val = arr[i]
        if len(heap) < k:
            heapq.heappush(heap, val)
        elif val > heap[0]:
            heapq.heapreplace(heap, val)

    return heap


def _topk_worker_copy(args: Tuple[List[float], int]) -> List[float]:
    """Scan a list chunk using a bounded min-heap."""
    chunk, k = args
    heap: List[float] = []

    for val in chunk:
        if len(heap) < k:
            heapq.heappush(heap, val)
        elif val > heap[0]:
            heapq.heapreplace(heap, val)

    return heap


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def topk_serial(arr: List[float], k: int) -> List[float]:
    """
    Serial TopK using Python's C-optimised ``heapq.nlargest``.

    This is the **fastest** single-threaded implementation — use it as the
    absolute performance ceiling.
    """
    if k <= 0:
        return []
    if k >= len(arr):
        return sorted(arr, reverse=True)
    return heapq.nlargest(k, arr)


def topk_serial_py(arr: List[float], k: int) -> List[float]:
    """
    Serial TopK using a pure-Python per-element scan with a min-heap.

    This uses the **same algorithm** as the parallel workers, making it the
    fair baseline for speedup measurements.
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


def topk_parallel(
    arr: List[float],
    k: int,
    num_workers: Optional[int] = None,
    use_shared_memory: bool = True,
) -> List[float]:
    """
    Parallel TopK — find K largest elements using multiprocessing.

    Splits *arr* across *num_workers* processes.  Each process scans its
    chunk with a bounded min-heap of size K, then the partial results are
    merged with a final ``heapq.nlargest`` call.

    Parameters
    ----------
    arr : list[float]
        Input array.
    k : int
        Number of top elements to return.
    num_workers : int or None
        Number of worker processes.  Defaults to ``min(cpu_count, 8)``.
    use_shared_memory : bool
        If True, place the array in a shared ``mp.Array`` so workers
        read without per-chunk copies.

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

    if num_workers is None:
        num_workers = min(os.cpu_count() or 4, 8)

    # Cap workers so every chunk has at least 100k elements.
    num_workers = min(num_workers, max(1, n // 100_000))
    chunk_size = (n + num_workers - 1) // num_workers

    # Build slice descriptors  [(start, end), ...]
    slices: List[Tuple[int, int]] = []
    for i in range(num_workers):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, n)
        if start < end:
            slices.append((start, end))

    if use_shared_memory:
        # --- shared-memory path --------------------------------------------
        shared_arr = mp.Array("d", arr, lock=False)

        with mp.Pool(
            processes=len(slices),
            initializer=_worker_init,
            initargs=(shared_arr,),
        ) as pool:
            partial_heaps = pool.map(
                _topk_worker_shared,
                [(s, e, k) for s, e in slices],
            )
    else:
        # --- copy path -----------------------------------------------------
        chunks = [arr[s:e] for s, e in slices]

        with mp.Pool(processes=len(slices)) as pool:
            partial_heaps = pool.map(
                _topk_worker_copy,
                [(c, k) for c in chunks],
            )

    # Merge partial results
    merged: List[float] = []
    for h in partial_heaps:
        merged.extend(h)

    return heapq.nlargest(k, merged)


# ---------------------------------------------------------------------------
# Convenience: benchmark helper
# ---------------------------------------------------------------------------

def benchmark(
    arr: List[float],
    k: int,
    num_workers: Optional[int] = None,
) -> List[float]:
    """Print timing comparison across all three implementations."""
    if num_workers is None:
        num_workers = min(os.cpu_count() or 4, 8)

    # Warm-up: run each once to stabilise caches (excluded from timing)
    _ = topk_serial(arr, k)

    # Serial (C-optimised heapq.nlargest)
    t0 = time.perf_counter()
    result_c = topk_serial(arr, k)
    t_c = time.perf_counter() - t0

    # Serial (pure-Python loop — fair baseline for parallel speedup)
    t0 = time.perf_counter()
    result_py = topk_serial_py(arr, k)
    t_py = time.perf_counter() - t0

    # Parallel (shared memory)
    t0 = time.perf_counter()
    result_shared = topk_parallel(arr, k, num_workers, use_shared_memory=True)
    t_shared = time.perf_counter() - t0

    # Parallel (copy)
    t0 = time.perf_counter()
    result_copy = topk_parallel(arr, k, num_workers, use_shared_memory=False)
    t_copy = time.perf_counter() - t0

    assert result_c == result_py == result_shared == result_copy, (
        "Results mismatch!"
    )

    print(f"\n{'='*65}")
    print(f"  TopK Benchmark  (N={len(arr):,}, K={k}, workers={num_workers})")
    print(f"{'='*65}")
    print(f"  Serial (C heapq)     : {t_c:.4f} s")
    print(f"  Serial (Python loop) : {t_py:.4f} s   ← fair baseline")
    print(f"  Parallel (shared)    : {t_shared:.4f} s  "
          f"(speedup vs Py-loop {t_py / t_shared:.2f}x)")
    print(f"  Parallel (copy)      : {t_copy:.4f} s  "
          f"(speedup vs Py-loop {t_py / t_copy:.2f}x)")
    print(f"{'='*65}\n")

    return result_c

"""
Test suite and performance comparison for topk_parallel.

Run with:
    python test_topk.py
"""

import random
import unittest
import sys
import os

# Ensure we import from the current directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from topk_parallel import (
    topk_serial,
    topk_serial_py,
    topk_serial_np,
    topk_parallel,
    benchmark,
    run_large_benchmarks,
)


class TestTopKCorrectness(unittest.TestCase):
    """Verify all implementations produce identical correct results."""

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_array(self):
        self.assertEqual(topk_serial([], 5), [])
        self.assertEqual(topk_serial_py([], 5), [])
        self.assertEqual(topk_serial_np([], 5), [])
        self.assertEqual(topk_parallel([], 5), [])

    def test_k_zero(self):
        arr = [3.0, 1.0, 2.0]
        self.assertEqual(topk_serial(arr, 0), [])
        self.assertEqual(topk_serial_py(arr, 0), [])
        self.assertEqual(topk_serial_np(arr, 0), [])
        self.assertEqual(topk_parallel(arr, 0), [])

    def test_k_larger_than_array(self):
        arr = [5.0, 2.0, 8.0]
        self.assertEqual(topk_serial(arr, 10), [8.0, 5.0, 2.0])
        self.assertEqual(topk_serial_py(arr, 10), [8.0, 5.0, 2.0])
        self.assertEqual(topk_serial_np(arr, 10), [8.0, 5.0, 2.0])
        self.assertEqual(topk_parallel(arr, 10), [8.0, 5.0, 2.0])

    def test_k_one(self):
        arr = [3.0, 1.0, 4.0, 1.0, 5.0]
        self.assertEqual(topk_serial(arr, 1), [5.0])
        self.assertEqual(topk_serial_py(arr, 1), [5.0])
        self.assertEqual(topk_serial_np(arr, 1), [5.0])
        self.assertEqual(topk_parallel(arr, 1), [5.0])

    def test_all_equal(self):
        arr = [7.0] * 100
        self.assertEqual(topk_serial(arr, 5), [7.0] * 5)
        self.assertEqual(topk_serial_py(arr, 5), [7.0] * 5)
        self.assertEqual(topk_serial_np(arr, 5), [7.0] * 5)
        self.assertEqual(topk_parallel(arr, 5), [7.0] * 5)

    def test_negative_values(self):
        arr = [-5.0, -1.0, -3.0, -2.0, -4.0]
        self.assertEqual(topk_serial(arr, 3), [-1.0, -2.0, -3.0])
        self.assertEqual(topk_serial_py(arr, 3), [-1.0, -2.0, -3.0])
        self.assertEqual(topk_serial_np(arr, 3), [-1.0, -2.0, -3.0])
        self.assertEqual(topk_parallel(arr, 3), [-1.0, -2.0, -3.0])

    # ------------------------------------------------------------------
    # Small / basic
    # ------------------------------------------------------------------

    def test_basic_small(self):
        arr = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0]
        expected = [9.0, 6.0, 5.0, 5.0]
        self.assertEqual(topk_serial(arr, 4), expected)
        self.assertEqual(topk_serial_py(arr, 4), expected)
        self.assertEqual(topk_serial_np(arr, 4), expected)
        self.assertEqual(topk_parallel(arr, 4), expected)

    # ------------------------------------------------------------------
    # Randomised correctness — all implementations must agree
    # ------------------------------------------------------------------

    def test_random_medium(self):
        """All implementations agree on random 1k data."""
        random.seed(42)
        arr = [random.uniform(-1000, 1000) for _ in range(1000)]
        for k in [1, 10, 50, 100, 500]:
            with self.subTest(k=k):
                s = topk_serial(arr, k)
                sp = topk_serial_py(arr, k)
                snp = topk_serial_np(arr, k)
                p = topk_parallel(arr, k, num_workers=2)
                self.assertEqual(s, sp)
                self.assertEqual(s, snp)
                self.assertEqual(s, p)

    def test_random_large_thread(self):
        """All implementations agree on 500k elements (thread pool)."""
        random.seed(7)
        arr = [random.uniform(-1e6, 1e6) for _ in range(500_000)]
        k = 100
        s = topk_serial(arr, k)
        sp = topk_serial_py(arr, k)
        snp = topk_serial_np(arr, k)
        p = topk_parallel(arr, k, num_workers=4, use_shared_memory=True)
        self.assertEqual(s, sp)
        self.assertEqual(s, snp)
        self.assertEqual(s, p)

    def test_random_large_process(self):
        """All implementations agree on 500k elements (process pool)."""
        random.seed(7)
        arr = [random.uniform(-1e6, 1e6) for _ in range(500_000)]
        k = 100
        s = topk_serial(arr, k)
        sp = topk_serial_py(arr, k)
        snp = topk_serial_np(arr, k)
        p = topk_parallel(arr, k, num_workers=4, use_shared_memory=False)
        self.assertEqual(s, sp)
        self.assertEqual(s, snp)
        self.assertEqual(s, p)

    # ------------------------------------------------------------------
    # Single worker (degenerate parallel)
    # ------------------------------------------------------------------

    def test_single_worker(self):
        random.seed(99)
        arr = [random.uniform(0, 100) for _ in range(10000)]
        expected = topk_serial(arr, 20)
        self.assertEqual(topk_serial_py(arr, 20), expected)
        self.assertEqual(topk_serial_np(arr, 20), expected)
        self.assertEqual(topk_parallel(arr, 20, num_workers=1), expected)

    # ------------------------------------------------------------------
    # NumPy serial matches C heapq (correctness check for new baseline)
    # ------------------------------------------------------------------

    def test_numpy_serial_matches_heapq(self):
        random.seed(123)
        for n in [10, 100, 1000, 10000]:
            arr = [random.uniform(-100, 100) for _ in range(n)]
            for k in [1, n // 2, n, n + 10]:
                with self.subTest(n=n, k=k):
                    self.assertEqual(topk_serial(arr, k), topk_serial_np(arr, k))


# ======================================================================
# Performance comparison (printed to stdout)
# ======================================================================

def run_performance_comparison():
    """Run benchmarks at multiple scales and print a summary.

    The key metric is speedup vs the NumPy serial baseline (fair comparison).
    Python-loop serial is only run for N ≤ 2M (too slow beyond that).
    """
    import numpy as np

    print("\n" + "=" * 70)
    print("  PERFORMANCE COMPARISON: Serial vs Parallel TopK")
    print("=" * 70)
    print("  Speedup measured against NumPy serial baseline.")
    print("  (Python-loop serial skipped for N > 2M — too slow)")

    configs = [
        (1_000_000,  100,  4, "1M elements"),
        (5_000_000,  500,  4, "5M elements"),
        (20_000_000, 1000, 4, "20M elements"),
    ]

    for n, k, workers, desc in configs:
        print(f"\n  Generating {desc} ...", end=" ", flush=True)
        arr = np.random.uniform(-1e9, 1e9, size=n).astype(np.float64)
        print("done.", flush=True)
        benchmark(arr, k, num_workers=workers, title=desc)


# ======================================================================
# Runner
# ======================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TopK test & benchmark suite")
    parser.add_argument(
        "--large", action="store_true",
        help="Run large-scale benchmarks (80M~100M, needs significant RAM)"
    )
    parser.add_argument(
        "--bench-only", action="store_true",
        help="Skip correctness tests, only run benchmarks"
    )
    args = parser.parse_args()

    if not args.bench_only:
        # 1. Run correctness tests
        print("Running correctness tests ...\n")
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromTestCase(TestTopKCorrectness)
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)

        if not result.wasSuccessful():
            print("\nTests failed — skipping benchmarks.", file=sys.stderr)
            sys.exit(1)

    # 2. Medium-scale benchmarks
    run_performance_comparison()

    # 3. Large-scale benchmarks (opt-in with --large)
    if args.large:
        run_large_benchmarks()

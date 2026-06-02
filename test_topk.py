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

from topk_parallel import topk_serial, topk_serial_py, topk_parallel, benchmark


class TestTopKCorrectness(unittest.TestCase):
    """Verify all three implementations produce identical correct results."""

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_array(self):
        self.assertEqual(topk_serial([], 5), [])
        self.assertEqual(topk_serial_py([], 5), [])
        self.assertEqual(topk_parallel([], 5), [])

    def test_k_zero(self):
        arr = [3.0, 1.0, 2.0]
        self.assertEqual(topk_serial(arr, 0), [])
        self.assertEqual(topk_serial_py(arr, 0), [])
        self.assertEqual(topk_parallel(arr, 0), [])

    def test_k_larger_than_array(self):
        arr = [5.0, 2.0, 8.0]
        self.assertEqual(topk_serial(arr, 10), [8.0, 5.0, 2.0])
        self.assertEqual(topk_serial_py(arr, 10), [8.0, 5.0, 2.0])
        self.assertEqual(topk_parallel(arr, 10), [8.0, 5.0, 2.0])

    def test_k_one(self):
        arr = [3.0, 1.0, 4.0, 1.0, 5.0]
        self.assertEqual(topk_serial(arr, 1), [5.0])
        self.assertEqual(topk_serial_py(arr, 1), [5.0])
        self.assertEqual(topk_parallel(arr, 1), [5.0])

    def test_all_equal(self):
        arr = [7.0] * 100
        self.assertEqual(topk_serial(arr, 5), [7.0] * 5)
        self.assertEqual(topk_serial_py(arr, 5), [7.0] * 5)
        self.assertEqual(topk_parallel(arr, 5), [7.0] * 5)

    def test_negative_values(self):
        arr = [-5.0, -1.0, -3.0, -2.0, -4.0]
        self.assertEqual(topk_serial(arr, 3), [-1.0, -2.0, -3.0])
        self.assertEqual(topk_serial_py(arr, 3), [-1.0, -2.0, -3.0])
        self.assertEqual(topk_parallel(arr, 3), [-1.0, -2.0, -3.0])

    # ------------------------------------------------------------------
    # Small / basic
    # ------------------------------------------------------------------

    def test_basic_small(self):
        arr = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0]
        expected = [9.0, 6.0, 5.0, 5.0]
        self.assertEqual(topk_serial(arr, 4), expected)
        self.assertEqual(topk_serial_py(arr, 4), expected)
        self.assertEqual(topk_parallel(arr, 4), expected)

    # ------------------------------------------------------------------
    # Randomised correctness — all three must agree
    # ------------------------------------------------------------------

    def test_random_medium(self):
        """All implementations agree on random 1k data."""
        random.seed(42)
        arr = [random.uniform(-1000, 1000) for _ in range(1000)]
        for k in [1, 10, 50, 100, 500]:
            with self.subTest(k=k):
                s = topk_serial(arr, k)
                sp = topk_serial_py(arr, k)
                p = topk_parallel(arr, k, num_workers=2)
                self.assertEqual(s, sp)
                self.assertEqual(s, p)

    def test_random_large_shared(self):
        """All implementations agree on 500k elements (shared memory)."""
        random.seed(7)
        arr = [random.uniform(-1e6, 1e6) for _ in range(500_000)]
        k = 100
        s = topk_serial(arr, k)
        sp = topk_serial_py(arr, k)
        p = topk_parallel(arr, k, num_workers=4, use_shared_memory=True)
        self.assertEqual(s, sp)
        self.assertEqual(s, p)

    def test_random_large_copy(self):
        """All implementations agree on 500k elements (copy mode)."""
        random.seed(7)
        arr = [random.uniform(-1e6, 1e6) for _ in range(500_000)]
        k = 100
        s = topk_serial(arr, k)
        sp = topk_serial_py(arr, k)
        p = topk_parallel(arr, k, num_workers=4, use_shared_memory=False)
        self.assertEqual(s, sp)
        self.assertEqual(s, p)

    # ------------------------------------------------------------------
    # Single worker (degenerate parallel)
    # ------------------------------------------------------------------

    def test_single_worker(self):
        random.seed(99)
        arr = [random.uniform(0, 100) for _ in range(10000)]
        expected = topk_serial(arr, 20)
        self.assertEqual(topk_serial_py(arr, 20), expected)
        self.assertEqual(topk_parallel(arr, 20, num_workers=1), expected)


# ======================================================================
# Performance comparison (printed to stdout)
# ======================================================================

def run_performance_comparison():
    """Run benchmarks at multiple scales and print a summary.

    Uses 4 workers — on most Windows machines process-spawn overhead
    exceeds the scan cost until the dataset is large enough.  The key
    metric is speedup vs the pure-Python serial loop (fair baseline),
    not vs C-optimised heapq.nlargest.
    """
    print("\n" + "=" * 65)
    print("  PERFORMANCE COMPARISON: Serial vs Parallel TopK")
    print("=" * 65)
    print("  (speedup is measured against the Python-loop serial baseline)")

    configs = [
        # (N, K, workers, description)
        (1_000_000, 100, 4, "1M elements"),
        (5_000_000, 500, 4, "5M elements"),
        (20_000_000, 1000, 4, "20M elements"),
    ]

    for n, k, workers, desc in configs:
        print(f"\n  Generating {desc} ...", end=" ", flush=True)
        arr = [random.uniform(-1e9, 1e9) for _ in range(n)]
        print("done.", flush=True)
        benchmark(arr, k, num_workers=workers)


# ======================================================================
# Runner
# ======================================================================

if __name__ == "__main__":
    # 1. Run correctness tests
    print("Running correctness tests ...\n")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestTopKCorrectness)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # 2. Only benchmark if tests pass
    if result.wasSuccessful():
        run_performance_comparison()
    else:
        print("\nTests failed — skipping benchmarks.", file=sys.stderr)
        sys.exit(1)

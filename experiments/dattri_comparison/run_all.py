"""Run all bergson vs dattri comparison experiments."""

from __future__ import annotations

import sys
import time
import traceback

EXPERIMENTS = [
    ("Pythia-14m + Pile-10k", "experiments.dattri_comparison.exp_pythia14m"),
    ("nanoGPT + Shakespeare", "experiments.dattri_comparison.exp_nanogpt"),
    ("SmolLM-135M + TinyStories", "experiments.dattri_comparison.exp_smollm135m"),
]


def main():
    results = []
    total_start = time.perf_counter()

    for name, module_path in EXPERIMENTS:
        print(f"\n{'=' * 70}")
        print(f"  Running: {name}")
        print(f"{'=' * 70}")

        start = time.perf_counter()
        try:
            mod = __import__(module_path, fromlist=["run"])
            passed = mod.run()
            elapsed = time.perf_counter() - start
            results.append((name, "PASS" if passed else "FAIL", elapsed))
        except Exception as e:
            elapsed = time.perf_counter() - start
            results.append((name, f"ERROR: {e}", elapsed))
            traceback.print_exc()

    total_elapsed = time.perf_counter() - total_start

    # Summary table
    print(f"\n{'=' * 70}")
    print(f"  SUMMARY")
    print(f"{'=' * 70}")
    print(f"  {'Experiment':<35} {'Status':<10} {'Time':>10}")
    print(f"  {'-' * 55}")
    all_passed = True
    for name, status, elapsed in results:
        status_str = status if len(status) <= 10 else status[:40] + "..."
        print(f"  {name:<35} {status_str:<10} {elapsed:>8.1f}s")
        if status != "PASS":
            all_passed = False
    print(f"  {'-' * 55}")
    print(f"  {'Total':<35} {'':>10} {total_elapsed:>8.1f}s")
    print(f"\n  Overall: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    print(f"{'=' * 70}\n")

    return all_passed


if __name__ == "__main__":
    passed = main()
    sys.exit(0 if passed else 1)

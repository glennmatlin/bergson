"""Run experiments with and without SDPA fix to document the mismatch.

Produces two sets of results per experiment:
  - runs/dattri_comparison/{exp}/default_sdpa/results.json  (Flash/efficient SDPA)
  - runs/dattri_comparison/{exp}/math_sdpa/results.json      (math-only SDPA)

The default SDPA run uses PyTorch's native backend selection (Flash when
available), which causes a mismatch: bergson uses Flash/efficient attention
via direct model(x), while dattri falls back to math attention inside
vmap(grad(functional_call(...))).  The math SDPA run forces both libraries
to use the same backend, producing near-exact agreement.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BASE_DIR = Path("runs/dattri_comparison")

EXPERIMENTS = [
    (
        "Pythia-14m + Pile-10k",
        "experiments.dattri_comparison.exp_pythia14m",
        "pythia14m",
    ),
    (
        "nanoGPT + Shakespeare",
        "experiments.dattri_comparison.exp_nanogpt",
        "nanogpt",
    ),
    (
        "SmolLM-135M + TinyStories",
        "experiments.dattri_comparison.exp_smollm135m",
        "smollm135m",
    ),
]


def run_variant(module_path: str, exp_dir: str, force_math: bool) -> tuple[str, float, dict | None]:
    """Run one experiment variant and return (status, elapsed, results_dict)."""
    variant = "math_sdpa" if force_math else "default_sdpa"
    output_dir = BASE_DIR / exp_dir / variant

    start = time.perf_counter()
    try:
        mod = __import__(module_path, fromlist=["run"])
        passed = mod.run(force_math_sdpa=force_math, output_dir=output_dir)
        elapsed = time.perf_counter() - start
        status = "PASS" if passed else "FAIL"

        # Load results for summary
        results_path = output_dir / "results.json"
        if results_path.exists():
            with open(results_path) as f:
                results = json.load(f)
        else:
            results = None

        return status, elapsed, results
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"ERROR: {e}", time.perf_counter() - start, None


def main():
    total_start = time.perf_counter()
    all_results = []

    for name, module_path, exp_dir in EXPERIMENTS:
        print(f"\n{'=' * 70}")
        print(f"  {name}")
        print(f"{'=' * 70}")

        # Run with default SDPA (Flash/efficient — produces mismatch)
        print(f"\n  --- Default SDPA (Flash/efficient) ---")
        default_status, default_time, default_results = run_variant(
            module_path, exp_dir, force_math=False
        )

        # Run with math SDPA (deterministic — should match)
        print(f"\n  --- Math SDPA (deterministic) ---")
        math_status, math_time, math_results = run_variant(
            module_path, exp_dir, force_math=True
        )

        all_results.append({
            "name": name,
            "default_sdpa": {"status": default_status, "time": default_time, "results": default_results},
            "math_sdpa": {"status": math_status, "time": math_time, "results": math_results},
        })

    total_elapsed = time.perf_counter() - total_start

    # Summary
    print(f"\n{'=' * 70}")
    print(f"  SDPA COMPARISON SUMMARY")
    print(f"{'=' * 70}")
    print(f"  {'Experiment':<25} {'Default SDPA':<18} {'Math SDPA':<18}")
    print(f"  {'':25} {'Pearson r':>12} {'Pearson r':>12}")
    print(f"  {'-' * 60}")

    for result in all_results:
        name = result["name"][:25]
        default_r = "N/A"
        math_r = "N/A"

        if result["default_sdpa"]["results"]:
            default_r = f"{result['default_sdpa']['results']['score_metrics']['pearson_r']:.6f}"
        if result["math_sdpa"]["results"]:
            math_r = f"{result['math_sdpa']['results']['score_metrics']['pearson_r']:.6f}"

        print(f"  {name:<25} {default_r:>12}       {math_r:>12}")

    print(f"  {'-' * 60}")
    print(f"  Total time: {total_elapsed:.1f}s")
    print(f"{'=' * 70}\n")

    # Save combined summary
    summary_path = BASE_DIR / "sdpa_comparison_summary.json"
    summary = {
        "description": (
            "Comparison of bergson vs dattri agreement with different SDPA backends. "
            "Default SDPA uses PyTorch's Flash/efficient attention for bergson but "
            "dattri falls back to math attention inside vmap, causing numerical "
            "divergence. Math SDPA forces both to use the same backend."
        ),
        "experiments": all_results,
        "total_time_seconds": total_elapsed,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Summary saved to {summary_path}")


if __name__ == "__main__":
    main()

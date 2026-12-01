#!/usr/bin/env python3
"""
Benchmark: compare MCG59, R2, Sobol for European option pricing.

Sweeps thread counts, point counts, and generators.
Records wall time and MC price for error analysis.
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
PROGRAM = PROJECT_DIR / "build" / "program"
OUTPUT_CSV = PROJECT_DIR / "benchmark.csv"

THREADS = [1, 2, 4, 8]
POINTS = [10_000, 100_000, 500_000, 1_000_000, 5_000_000]
GENERATORS = ["mcg59", "r2", "sobol"]
# Standard at-the-money parameters
S0, K, R, SIGMA, T = "100", "100", "0.05", "0.2", "1.0"
WARMUP = 1
MEASURED = 5


def build():
    print("Building...", flush=True)
    r = subprocess.run(["cmake", "--build", "build"], cwd=PROJECT_DIR,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        sys.exit(1)
    print("Build done.\n", flush=True)


def run_one(gen, threads, points):
    """Run once, return (seconds, absolute_error)."""
    t0 = time.perf_counter()
    r = subprocess.run(
        [str(PROGRAM), str(threads), str(points), gen, S0, K, R, SIGMA, T],
        capture_output=True, text=True, cwd=PROJECT_DIR,
    )
    t1 = time.perf_counter()
    if r.returncode != 0:
        print(f"Error [{gen} t={threads} n={points}]: {r.stderr}", file=sys.stderr)
        return t1 - t0, None

    # Parse "Absolute error:" line
    abs_err = None
    for line in r.stdout.splitlines():
        if line.startswith("Absolute error:"):
            abs_err = float(line.split(":")[1].strip())
            break
    return t1 - t0, abs_err


def main():
    parser = argparse.ArgumentParser(description="Benchmark option pricing")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    if not args.skip_build:
        build()

    rows = []

    for gen in GENERATORS:
        for threads in THREADS:
            for points in POINTS:
                label = f"{gen:6s} t={threads} n={points:>9,}"
                print(f"  {label}", end="", flush=True)

                # Warm-up
                for _ in range(WARMUP):
                    run_one(gen, threads, points)

                # Measured
                times, errors = [], []
                for run_id in range(1, MEASURED + 1):
                    t, e = run_one(gen, threads, points)
                    times.append(t)
                    if e is not None:
                        errors.append(e)
                    print(".", end="", flush=True)

                mean_t = sum(times) / len(times)
                min_t = min(times)
                mean_err = sum(errors) / len(errors) if errors else None
                print(f" {mean_t:.4f}s err={mean_err:.2e}" if mean_err else f" {mean_t:.4f}s", flush=True)

                for run_id, (t, e) in enumerate(zip(times, errors), start=1):
                    rows.append({
                        "generator": gen,
                        "threads": threads,
                        "points": points,
                        "run": run_id,
                        "seconds": t,
                        "abs_error": e,
                    })

    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["generator", "threads", "points", "run", "seconds", "abs_error"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
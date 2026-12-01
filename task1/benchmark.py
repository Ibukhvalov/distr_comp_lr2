#!/usr/bin/env python3
"""
Benchmark runner for Lab 2 Task 1: Monte Carlo pi estimation.

Runs the OpenMP program with varying thread counts and point counts,
measures wall time, and saves results to benchmark.csv.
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

THREAD_COUNTS = [1, 2, 4, 8]
POINT_COUNTS = [100_000, 500_000, 1_000_000, 5_000_000, 10_000_000]
WARMUP_RUNS = 1
MEASURED_RUNS = 5


def build() -> None:
    print("Building...", flush=True)
    r = subprocess.run(
        ["cmake", "--build", "build"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        sys.exit(1)
    print("Build done.\n", flush=True)


def run_one(threads: int, points: int) -> float:
    """Run the program once and return wall-clock seconds."""
    t0 = time.perf_counter()
    r = subprocess.run(
        [str(PROGRAM), str(threads), str(points)],
        capture_output=True,
        text=True,
        cwd=PROJECT_DIR,
    )
    t1 = time.perf_counter()
    if r.returncode != 0:
        print(f"Error (t={threads}, n={points}): {r.stderr}", file=sys.stderr)
    return t1 - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Monte Carlo pi")
    parser.add_argument("--skip-build", action="store_true", help="skip cmake build")
    args = parser.parse_args()

    if not args.skip_build:
        build()

    rows: list[dict] = []

    for threads in THREAD_COUNTS:
        for points in POINT_COUNTS:
            print(f"  threads={threads}, points={points:,}", end="", flush=True)

            # Warm-up
            for _ in range(WARMUP_RUNS):
                run_one(threads, points)

            # Measured runs
            times = []
            for run_id in range(1, MEASURED_RUNS + 1):
                t = run_one(threads, points)
                times.append(t)
                rows.append({
                    "threads": threads,
                    "points": points,
                    "run": run_id,
                    "seconds": t,
                })
                print(".", end="", flush=True)

            mean_t = sum(times) / len(times)
            min_t = min(times)
            print(f" mean={mean_t:.4f}s min={min_t:.4f}s", flush=True)

    # Write CSV
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["threads", "points", "run", "seconds"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
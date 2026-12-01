# Lab 2, Task 1: Monte Carlo estimation of π

Parallel π estimation using OpenMP with a Monte Carlo method.

## Build and run

```bash
cmake -B build && cmake --build build
./build/program nthreads npoints
```

Example:
```bash
./build/program 4 5000000
```

## Problem

Estimate π by sampling random points uniformly from $[-1, 1] \times [-1, 1]$.
Points inside the unit circle $x^2 + y^2 \leq 1$ are counted:

$$\pi \approx 4 \times \frac{\text{hits}}{\text{total}}$$

The method converges as $O(1/\sqrt{n})$.

## Solution

### OpenMP parallelization

Each thread maintains a private PRNG state (`my_rand` LCG) initialized
with `seed = thread_num + 1`. The loop is parallelized with
`#pragma omp for reduction(+:total_hits)`. Each thread accumulates hits
in a private variable; OpenMP's reduction clause atomically sums them at
the end — only one atomic per thread, not per iteration.

No shared state, no arrays. Memory usage: $O(1)$.

## Benchmarks

**Hardware:** AMD Ryzen 7 9800X3D (8 cores), WSL2, GCC 13.3.0, `-O2 -fopenmp`
**Date:** 30 November 2026

Methodology: 1 warm-up + 5 measured runs per configuration.

### Mean times (seconds)

| Points ↓ / Threads → | 1       | 2       | 4       | 8       |
|----------------------:|--------:|--------:|--------:|--------:|
| 100,000               | 0.00321 | 0.00290 | 0.00290 | 0.00307 |
| 500,000               | 0.00538 | 0.00393 | 0.00341 | 0.00345 |
| 1,000,000             | 0.00801 | 0.00535 | 0.00409 | 0.00384 |
| 5,000,000             | 0.02931 | 0.01566 | 0.00953 | 0.00655 |
| 10,000,000            | 0.05458 | 0.02873 | 0.01603 | 0.01016 |

### Speedup vs 1 thread

| Points ↓ / Threads → | 1    | 2    | 4    | 8    |
|----------------------:|-----:|-----:|-----:|-----:|
| 100,000               | 1.00 | 1.11 | 1.11 | 1.05 |
| 500,000               | 1.00 | 1.37 | 1.58 | 1.56 |
| 1,000,000             | 1.00 | 1.50 | 1.96 | 2.08 |
| 5,000,000             | 1.00 | 1.87 | 3.08 | 4.48 |
| 10,000,000            | 1.00 | 1.90 | 3.40 | 5.37 |

### Efficiency (speedup / nthreads)

| Points ↓ / Threads → | 1     | 2     | 4     | 8     |
|----------------------:|------:|------:|------:|------:|
| 100,000               | 100%  | 55%   | 28%   | 13%   |
| 500,000               | 100%  | 68%   | 39%   | 19%   |
| 1,000,000             | 100%  | 75%   | 49%   | 26%   |
| 5,000,000             | 100%  | 94%   | 77%   | 56%   |
| 10,000,000            | 100%  | 95%   | 85%   | 67%   |

### Conclusions

- At small point counts (100K), thread overhead dominates — speedup near $1\times$.
- At 10M points, speedup reaches $5.37\times$ on 8 threads (67% efficiency).
- Error/sigma ratio stays under 2 across all runs, confirming correct PRNG behavior.

Raw data: [`benchmark.csv`](benchmark.csv).
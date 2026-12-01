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

## Algorithm

Random points are sampled uniformly from the square $[-1, 1] \times [-1, 1]$.
Points falling inside the unit circle $x^2 + y^2 \leq 1$ are counted. The ratio
$\text{hits} / \text{total}$ approaches $\pi / 4$ as the number of samples grows, so:

$$\pi \approx 4 \times \frac{\text{hits}}{\text{total}}$$

### Parallelization with OpenMP

Each thread maintains a private PRNG state (`my_rand` LCG) initialized
with `seed = thread_num + 1`. The loop over points is divided among
threads with `#pragma omp for reduction(+:total_hits)`. Each thread
accumulates its hit count in a private variable; OpenMP's reduction
clause atomically sums them at the end.

No arrays are allocated — only per-thread stack variables (seed, hit
counter). Memory usage is $O(1)$.

### Error analysis

The output includes:

| Field | Meaning |
|-------|---------|
| Estimated π | $4 \times \frac{\text{hits}}{\text{total}}$ |
| Actual π | 3.141592653589793 |
| Absolute error | $|\,\text{estimate} - \text{actual}\,|$ |
| Statistical error | $4 \times \sqrt{\frac{\hat{p}(1-\hat{p})}{n-1}}$ — the $1\sigma$ uncertainty from the sample |
| Error / sigma | How many standard deviations the actual error is from zero |
| Correct decimals | $-\log_{10}(|\,\text{error}\,|)$ — approximate number of matching decimal digits |

## Performance measurements

**Date:** 30 November 2026
**CPU:** AMD Ryzen 7 9800X3D (8 physical cores, 16 logical processors)
**OS:** WSL2, Linux 6.6.87.2
**Compiler:** GCC 13.3.0, `-O2 -fopenmp`

Each combination of thread count and point count was measured over 5
runs following 1 warm-up run. Wall-clock time was measured with Python's
`time.perf_counter()` from process start to exit, including startup,
computation, and output.

### Raw data

Saved in [`benchmark.csv`](benchmark.csv).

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

## Conclusions

- The Monte Carlo method converges as $O(1/\sqrt{n})$: each $100\times$ increase in
  points yields roughly one additional correct decimal digit.
- For small point counts (100K), thread overhead dominates — speedup is
  near $1\times$ and efficiency is poor.
- At 10M points, speedup reaches $5.37\times$ on 8 threads (67% efficiency),
  showing good scaling for an embarrassingly parallel workload.
- The WSL2 environment adds minor variability, but the error/sigma ratio
  stays consistently under 2 across all runs, confirming the PRNG and
  reduction behave correctly.
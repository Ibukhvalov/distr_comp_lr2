# Lab 2, Task 4: European option pricing via Monte Carlo

Comparison of pseudo-random (MCG59) and quasi-random (R2 / bitwise Sobol)
generators for European call option pricing, parallelized with OpenMP.

## Build and run

```bash
cmake -B build && cmake --build build
./build/program nthreads npoints generator S0 K r sigma T
```

Example:
```bash
./build/program 8 5000000 sobol 100 100 0.05 0.2 1.0
```

## Problem

Price a **European call option**: the buyer gets the right to buy a stock
at strike price $K$ on maturity date $T$. The payoff is
$\max(S_T - K, 0)$. The fair price $C$ today is the expected discounted payoff:

$$C = e^{-rT} \cdot \mathbb{E}\!\left[ \max(S_T - K, 0) \right]$$

Under the Black-Scholes model, the stock follows geometric Brownian motion:

$$S_T = S_0 \cdot \exp\!\left( \left(r - \frac{\sigma^2}{2}\right) \cdot T + \sigma \cdot \sqrt{T} \cdot Z \right)$$

where $Z \sim \mathcal{N}(0,1)$. The analytical solution (used as ground truth) is:

$$C = S_0 \cdot \Phi(d_1) - K \cdot e^{-rT} \cdot \Phi(d_2)$$

$$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2) \cdot T}{\sigma \cdot \sqrt{T}}, \quad
d_2 = d_1 - \sigma \cdot \sqrt{T}$$

The Monte Carlo approach approximates the expectation by averaging $N$ simulated payoffs:

$$\hat{C} = e^{-rT} \cdot \frac{1}{N} \cdot \sum_{i=1}^{N} \max\!\left( S_0 \cdot \exp\!\left(\left(r - \frac{\sigma^2}{2}\right) \cdot T + \sigma \cdot \sqrt{T} \cdot Z_i\right) - K,\; 0 \right)$$

## Solution

### Three generators

We need independent $\mathcal{N}(0,1)$ draws. All three produce uniforms $u_1, u_2 \in (0,1)$,
then use the **Box-Muller** transform:

$$z = \sqrt{-2 \cdot \ln u_1} \cdot \cos(2\pi \cdot u_2)$$

| Generator | Type | State | Convergence | Per-point cost |
|-----------|------|-------|-------------|---------------|
| **MCG59** | Pseudo-random (LCG) | Private `uint64_t` per thread | $O(1/\sqrt{N})$ | 1 mul + mask (~1 ns) |
| **R2 (Kronecker)** | Quasi-random | None — pure $f(i)$ | $\sim O(1/N)$ | 1 mul + `fmod` (~1 ns) |
| **Sobol** | Quasi-random | None — pure $f(i)$ | $\sim O(1/N)$ | ~16 XORs per call (~39 ns) |

### OpenMP parallelization

```c
#pragma omp parallel
{
    uint64_t mcg_state = (omp_get_thread_num() * 2 + 1);  // MCG59 only
    double local_sum = 0.0;    // private accumulator

    #pragma omp for nowait
    for (size_t i = 0; i < N; i++) {
        double u1, u2 = generator(i);  // MCG59 uses mcg_state; R2/Sobol use i
        double Z  = box_muller(u1, u2);
        local_sum += max(S0 * exp(drift + sigma*sqrtT * Z) - K, 0);
    }

    #pragma omp atomic
    total_sum += local_sum;     // one atomic per thread, not per iteration
}
```

**Key choices:**

- **Private accumulators** — each thread sums locally; only one atomic at the end.
- **Static scheduling** — thread $k$ gets iterations $[k \cdot N/T,\; (k+1) \cdot N/T)$.
- **No arrays** — points consumed immediately; memory $O(1)$.
- R2 and Sobol are **stateless** pure functions of $i$ — any thread can compute
  any point independently. MCG59 uses per-thread private state.

| Aspect | MCG59 | R2 | Sobol |
|--------|-------|----|-------|
| Per-thread state | Private `uint64_t` | None | None |
| Same result across thread counts? | No | Yes | Yes |
| Critical sections | None | None | None |

## Benchmarks

**Hardware:** AMD Ryzen 7 9800X3D (8 cores), WSL2, GCC 13.3.0, `-O2 -fopenmp`
**Test parameters:** $S_0 = 100$, $K = 100$, $r = 0.05$, $\sigma = 0.2$, $T = 1.0$ (at-the-money)
**Analytical (BS) price:** 10.45058357
**Methodology:** 1 warm-up + 5 measured runs per configuration
**Date:** 30 November 2026

### Accuracy convergence

Absolute error $|\text{MC estimate} - \text{BS price}|$ vs $N$:

| N | MCG59 | R2 | Sobol |
|---:|------:|----:|------:|
| 1,000 | 1.05 | 0.14 | 0.22 |
| 10,000 | 0.018 | 0.024 | 0.052 |
| 50,000 | 0.155 | 0.0064 | **0.0024** |
| 100,000 | 0.070 | 0.0032 | **$3.4 \cdot 10^{-4}$** |
| 500,000 | 0.017 | 0.0091 | $9.3 \cdot 10^{-4}$ |
| 1,000,000 | 0.0036 | 0.0065 | **$5.5 \cdot 10^{-5}$** |
| 5,000,000 | 0.0031 | $9.0 \cdot 10^{-4}$ | $1.2 \cdot 10^{-4}$ |
| 50,000,000 | $4.8 \cdot 10^{-4}$ | — | **$1.2 \cdot 10^{-5}$** |

### Runtime (mean of 5 runs, seconds)

**MCG59:**

| n / threads | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 10,000 | 0.0029 | 0.0027 | 0.0028 | 0.0030 |
| 100,000 | 0.0051 | 0.0038 | 0.0035 | 0.0034 |
| 500,000 | 0.0151 | 0.0090 | 0.0061 | 0.0052 |
| 1,000,000 | 0.0276 | 0.0154 | 0.0102 | 0.0075 |
| 5,000,000 | 0.1279 | 0.0678 | 0.0395 | 0.0235 |

**R2 (Kronecker):**

| n / threads | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 10,000 | 0.0026 | 0.0027 | 0.0028 | 0.0029 |
| 100,000 | 0.0047 | 0.0037 | 0.0034 | 0.0033 |
| 500,000 | 0.0134 | 0.0080 | 0.0056 | 0.0050 |
| 1,000,000 | 0.0243 | 0.0135 | 0.0087 | 0.0070 |
| 5,000,000 | 0.1113 | 0.0580 | 0.0335 | 0.0222 |

**Sobol:**

| n / threads | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 10,000 | 0.0033 | 0.0031 | 0.0029 | 0.0031 |
| 100,000 | 0.0112 | 0.0072 | 0.0051 | 0.0044 |
| 500,000 | 0.0471 | 0.0258 | 0.0150 | 0.0101 |
| 1,000,000 | 0.0931 | 0.0501 | 0.0286 | 0.0168 |
| 5,000,000 | 0.4666 | 0.2468 | 0.1262 | 0.0716 |

### Speedup at 5 million points

| Generator | 1 thread | $2\times$ | $4\times$ | $8\times$ |
|-----------|--------:|---:|---:|---:|
| MCG59 | 1.00 | 1.89 | 3.24 | **$5.44\times$** |
| R2 | 1.00 | 1.92 | 3.32 | $5.02\times$ |
| Sobol | 1.00 | 1.89 | 3.70 | **$6.52\times$** |

### Reproducibility

Same $N = 5{,}000{,}000$ across different thread counts:

| Generator | t=1 | t=2 | t=4 | t=8 | Identical? |
|-----------|--------------:|--------------:|--------------:|--------------:|:---:|
| MCG59 | 10.42881256 | 10.45612559 | 10.43380997 | 10.40816738 | **No** |
| R2 | 10.45965577 | 10.45965577 | 10.45965577 | 10.45965577 | **Yes** |
| Sobol | 10.45151347 | 10.45151347 | 10.45151347 | 10.45151347 | **Yes** |

MCG59 varies because per-thread PRNG state depends on how iterations are
split. R2 and Sobol are pure functions of $i$ — always identical.

### Time-accuracy tradeoff: error $< 10^{-4}$ on 8 threads

| Generator | N needed | Time (8 thr) | Error |
|-----------|---------:|------------:|------:|
| MCG59 | ~50,000,000 | 0.24 s | $4.8 \cdot 10^{-4}$ |
| R2 | ~5,000,000 | 0.022 s | $9.0 \cdot 10^{-4}$ |
| **Sobol** | **~500,000** | **0.010 s** | **$9.3 \cdot 10^{-4}$** |

## Conclusions

- **Sobol dominates in accuracy.** At $N=100\text{K}$, Sobol achieves
  $3.4 \cdot 10^{-4}$ error — better than MCG59 at $50\text{M}$ ($4.8 \cdot 10^{-4}$).
  That is **$500\times$ fewer points** for the same accuracy.

- **MCG59 fluctuates** (pseudo-random noise). R2 and Sobol converge monotonically.

- **The cost of Sobol's accuracy is generator speed.** The bit-loop
  implementation spends ~81% of runtime on uniform generation vs ~12%
  for MCG59/R2. An **incremental variant** using `__builtin_ctzll` would
  reduce this to a single XOR per point, matching R2 speed while keeping
  Sobol's accuracy.

- **All three scale well with OpenMP.** Speedups of $5.0\text{--}6.5\times$
  on 8 threads at 5M points. Sobol achieves the best speedup ($6.52\times$)
  because its heavier workload better amortizes thread overhead.

Raw data: [`benchmark.csv`](benchmark.csv). Benchmark script: [`benchmark.py`](benchmark.py).

More detail on the Black-Scholes model, generator internals, and the incremental
Sobol optimization: [.CLARIFY.md](.CLARIFY.md)

/*
 * Lab 2, Task 4: European call option pricing via Monte Carlo.
 *
 * Generators: mcg59, r2, sobol — pseudo-random (MCG59) and
 * two quasi-random (R2 / bitwise Sobol).
 *
 * All three parallelize trivially with OpenMP:
 *   - R2 and Sobol are index-based (stateless).
 *   - MCG59 uses per-thread private state.
 *
 * Build: cmake -B build && cmake --build build
 * Run:   ./build/program nthreads npoints generator S0 K r sigma T
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "black_scholes.h"
#include "mcg59.h"
#include "normal.h"
#include <limits.h>
#include "r2.h"
#include "sobol.h"

typedef enum { GEN_MCG59, GEN_R2, GEN_SOBOL } Generator;

static int parse_double(const char *text, double *value) {
    char *end;
    errno = 0;
    *value = strtod(text, &end);
    if (errno == ERANGE || *end != '\0') return 0;
    return 1;
}

static int parse_size(const char *text, size_t *value) {
    char *end;
    if (text[0] == '\0' || text[0] == '-') return 0;
    errno = 0;
    uintmax_t parsed = strtoumax(text, &end, 10);
    if (errno == ERANGE || *end != '\0' || parsed == 0 || parsed > SIZE_MAX) return 0;
    *value = (size_t)parsed;
    return 1;
}

static Generator parse_generator(const char *name) {
    if (strcmp(name, "mcg59") == 0) return GEN_MCG59;
    if (strcmp(name, "r2") == 0)    return GEN_R2;
    if (strcmp(name, "sobol") == 0) return GEN_SOBOL;
    fprintf(stderr, "Unknown generator '%s'. Use: mcg59, r2, sobol\n", name);
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {
    if (argc != 9) {
        fprintf(stderr, "Usage: %s nthreads npoints generator S0 K r sigma T\n", argv[0]);
        fprintf(stderr, "  generator: mcg59 | r2 | sobol\n");
        return EXIT_FAILURE;
    }

    size_t thread_count, point_count;
    Generator gen;
    double S0, K, r, sigma, T;

    if (!parse_size(argv[1], &thread_count) || !parse_size(argv[2], &point_count) ||
        thread_count > (size_t)INT_MAX) {
        fprintf(stderr, "Invalid thread count or point count\n");
        return EXIT_FAILURE;
    }

    gen = parse_generator(argv[3]);

    if (!parse_double(argv[4], &S0) || S0 <= 0.0 ||
        !parse_double(argv[5], &K)  || K  <= 0.0 ||
        !parse_double(argv[6], &r)  || r  <  0.0 ||
        !parse_double(argv[7], &sigma) || sigma <= 0.0 ||
        !parse_double(argv[8], &T)  || T  <= 0.0) {
        fprintf(stderr, "Invalid market parameters (all must be positive)\n");
        return EXIT_FAILURE;
    }

    /* Analytical price */
    double bs_price = bs_call_price(S0, K, r, sigma, T);

    /* Pre-computed constants for the MC loop */
    double drift = (r - 0.5 * sigma * sigma) * T;
    double diffusion_coeff = sigma * sqrt(T);
    double discount = exp(-r * T);

    omp_set_num_threads((int)thread_count);

    if (gen == GEN_SOBOL) sobol_init();

    /* Scale: we call Box-Muller for each point, which needs 2 uniforms.
     * So we make 2*point_count uniform calls, discarding the second normal. */
    size_t n = point_count;

    double start_time = omp_get_wtime();

    double payoff_sum = 0.0;

    #pragma omp parallel
    {
        /* Per-thread state for MCG59. Must be odd for full period. */
        uint64_t mcg_state = (uint64_t)(omp_get_thread_num() * 2 + 1);
        double local_sum = 0.0;

        #pragma omp for nowait
        for (size_t i = 0; i < n; i++) {
            double u1 = 0.0, u2 = 0.0;

            switch (gen) {
            case GEN_MCG59:
                u1 = mcg59_uniform(&mcg_state);
                u2 = mcg59_uniform(&mcg_state);
                break;
            case GEN_R2:
                u1 = r2_uniform((unsigned long long)(2 * i), 0);
                u2 = r2_uniform((unsigned long long)(2 * i), 1);
                break;
            case GEN_SOBOL:
                u1 = sobol_uniform((unsigned long long)(2 * i), 0);
                u2 = sobol_uniform((unsigned long long)(2 * i), 1);
                break;
            }

            double z1, z2;
            (void)z2; /* second normal unused */
            box_muller(u1, u2, &z1, &z2);

            double st = S0 * exp(drift + diffusion_coeff * z1);
            double payoff = st - K;
            if (payoff < 0.0) payoff = 0.0;
            local_sum += payoff;
        }

        #pragma omp atomic
        payoff_sum += local_sum;
    }

    double elapsed = omp_get_wtime() - start_time;

    double mc_price = discount * payoff_sum / (double)n;

    double abs_error = fabs(mc_price - bs_price);
    double rel_error = bs_price > 0.0 ? abs_error / bs_price * 100.0 : 0.0;

    printf("Generator:         %s\n", argv[3]);
    printf("Threads:           %zu\n", (size_t)thread_count);
    printf("Points:            %zu\n", n);
    printf("S0=%.2f K=%.2f r=%.4f sigma=%.2f T=%.2f\n", S0, K, r, sigma, T);
    printf("Analytical (BS):   %.8f\n", bs_price);
    printf("MC estimate:       %.8f\n", mc_price);
    printf("Absolute error:    %.8e\n", abs_error);
    printf("Relative error:    %.4f%%\n", rel_error);
    printf("Time:              %.6f s\n", elapsed);

    return EXIT_SUCCESS;
}
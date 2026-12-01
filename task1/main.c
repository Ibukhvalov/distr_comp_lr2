/*
 * Lab 2, Task 1: Monte Carlo estimation of pi using OpenMP.
 *
 * Build: cmake -B build && cmake --build build
 * Run:   ./build/program nthreads npoints
 */

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "my_rand.h"

static int parse_positive_size(const char *text, size_t *value) {
    char *end;

    if (text[0] == '\0' || text[0] == '-') {
        return 0;
    }

    errno = 0;
    uintmax_t parsed = strtoumax(text, &end, 10);
    if (errno == ERANGE || *end != '\0' || parsed == 0 || parsed > SIZE_MAX) {
        return 0;
    }

    *value = (size_t)parsed;
    return 1;
}

int main(int argc, char *argv[]) {
    size_t thread_count;
    size_t point_count;

    if (argc != 3 || !parse_positive_size(argv[1], &thread_count) ||
        !parse_positive_size(argv[2], &point_count) ||
        thread_count > (size_t)INT_MAX) {
        fprintf(stderr, "Usage: %s nthreads npoints (both positive integers)\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    omp_set_num_threads((int)thread_count);

    unsigned long long total_hits = 0;

    #pragma omp parallel
    {
        unsigned seed = (unsigned)(omp_get_thread_num() + 1);

        #pragma omp for reduction(+:total_hits)
        for (size_t i = 0; i < point_count; i++) {
            double x = 2.0 * my_drand(&seed) - 1.0;
            double y = 2.0 * my_drand(&seed) - 1.0;
            if (x * x + y * y <= 1.0) {
                total_hits++;
            }
        }
    }

    double pi_estimate = 4.0 * (double)total_hits / (double)point_count;
    double pi_actual = 3.14159265358979323846;

    double p_hat = (double)total_hits / (double)point_count;
    double sigma_p = sqrt(p_hat * (1.0 - p_hat) / (double)(point_count - 1));
    double sigma_pi = 4.0 * sigma_p;

    double absolute_error = fabs(pi_estimate - pi_actual);
    double error_over_sigma = sigma_pi > 0.0 ? absolute_error / sigma_pi : 0.0;
    double correct_decimals =
        absolute_error > 0.0 ? -log10(absolute_error) : INFINITY;

    printf("Estimated pi       = %.15f\n", pi_estimate);
    printf("Actual pi          = %.15f\n", pi_actual);
    printf("Absolute error     = %.12e\n", absolute_error);
    printf("Statistical error  = %.12e  (1 sigma)\n", sigma_pi);
    printf("Error / sigma      = %.3f\n", error_over_sigma);
    printf("Correct decimals   = %.1f\n", correct_decimals);

    return EXIT_SUCCESS;
}
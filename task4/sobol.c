#include "sobol.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Direction numbers v[dim][bit] — 32-bit values.
 * v[dim][bit] is XORed into the result when bit 'bit' is set
 * in the Gray code of the index.
 *
 * Dimension 0: radical inverse base 2 (van der Corput)
 *   v[0][bit] = 1 << (31 - bit)
 *
 * Dimension 1: polynomial x^2 + x + 1, initial m=[1,1]
 *   Recurrence: m_k = 2*m_{k-1} XOR 5*m_{k-2}
 *   v[1][bit] = m_{bit+1} << (31 - bit)
 */
static uint32_t sobol_v[2][SOBOL_MAX_BITS];
static int sobol_ready = 0;

void sobol_init(void) {
    if (sobol_ready) return;

    /* Dimension 0: radical inverse base 2 */
    for (int j = 0; j < SOBOL_MAX_BITS; j++) {
        sobol_v[0][j] = 1u << (SOBOL_MAX_BITS - 1 - j);
    }

    /* Dimension 1: compute m_k via recurrence m_k = 2*m_{k-1} XOR 5*m_{k-2} */
    uint32_t m[SOBOL_MAX_BITS + 2]; /* 1-indexed, m[1]..m[32] */
    m[1] = 1;
    m[2] = 1;
    for (int k = 3; k <= SOBOL_MAX_BITS; k++) {
        m[k] = (2u * m[k - 1]) ^ (5u * m[k - 2]);
    }

    for (int j = 0; j < SOBOL_MAX_BITS; j++) {
        sobol_v[1][j] = m[j + 1] << (SOBOL_MAX_BITS - 1 - j);
    }

    sobol_ready = 1;
}

uint32_t sobol_dirnum(int dim, int bit) {
    if (!sobol_ready) {
        fprintf(stderr, "sobol_dirnum called before sobol_init()\n");
        abort();
    }
    return sobol_v[dim][bit];
}

double sobol_uniform(unsigned long long n, int dim) {
    if (!sobol_ready) {
        fprintf(stderr, "sobol_uniform called before sobol_init()\n");
        abort();
    }

    /* Gray code: g = n ^ (n >> 1) */
    unsigned long long g = n ^ (n >> 1);
    uint32_t result = 0;

    /* XOR direction numbers for each set bit in g */
    int bit = 0;
    while (g && bit < SOBOL_MAX_BITS) {
        if (g & 1) {
            result ^= sobol_v[dim][bit];
        }
        g >>= 1;
        bit++;
    }

    /* Scale to (0, 1). Add 0.5 ULP to avoid ever hitting exactly 0. */
    return ((double)result + 0.5) / (double)(1ULL << 32);
}
#ifndef SOBOL_H
#define SOBOL_H

#include <stdint.h>

#define SOBOL_MAX_BITS 32

/*
 * Bitwise Sobol sequence with Gray-code indexing.
 * Stateless: point n depends only on n, computed in O(bits) time.
 * Direction numbers are pre-computed at init.
 */

void sobol_init(void);

/*
 * Access a single direction number for dimension dim, bit position bit.
 * Used by the incremental Sobol variant for O(1) per-step updates.
 */
uint32_t sobol_dirnum(int dim, int bit);

/*
 * Returns uniform double in (0, 1) for index n, dimension dim.
 * dim must be 0 or 1.
 */
double sobol_uniform(unsigned long long n, int dim);

#endif
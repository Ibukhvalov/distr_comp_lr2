#ifndef MCG59_H
#define MCG59_H

#include <stdint.h>

/*
 * 59-bit Multiplicative Congruential Generator.
 * Modulus 2^59, multiplier 13^13, period 2^57.
 * State must be odd for full period.
 * Returns uniform double in (0, 1).
 */

uint64_t mcg59_next(uint64_t *state);
double mcg59_uniform(uint64_t *state);

#endif
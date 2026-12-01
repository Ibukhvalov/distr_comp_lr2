#include "mcg59.h"

/* 13^13 = 302875106592253 */
static const uint64_t MCG59_MULT = 302875106592253ULL;
/* Lower 59 bits mask */
static const uint64_t MCG59_MASK = (1ULL << 59) - 1;

/*
 * Advance the LCG state: state = (a * state) mod 2^59.
 * Uses 128-bit intermediate to avoid overflow.
 */
uint64_t mcg59_next(uint64_t *state) {
    unsigned __int128 prod = (unsigned __int128)(*state) * MCG59_MULT;
    *state = (uint64_t)(prod & MCG59_MASK);
    return *state;
}

/*
 * Return uniform double in (0, 1).
 * Takes the upper 53 bits (full double mantissa) to avoid
 * the poor randomness of lower bits in power-of-two LCGs.
 */
double mcg59_uniform(uint64_t *state) {
    uint64_t x = mcg59_next(state);
    return (double)(x >> 6) / (double)(1ULL << 53);
}
#ifndef R2_H
#define R2_H

/*
 * R2 (Kronecker / Generalized Golden Ratio) sequence.
 * Stateless, index-based, O(1) per point.
 * Uses two fixed irrational multipliers for 2D.
 * Returns uniform double in (0, 1).
 */

double r2_uniform(unsigned long long n, int dim);

#endif
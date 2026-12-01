#include "r2.h"
#include <math.h>

/*
 * Two carefully chosen irrational numbers.
 * x multiplier: fractional part of the plastic constant
 * y multiplier: fractional part of a related constant
 */
static const double R2_ALPHA_X = 0.7548776662466927;
static const double R2_ALPHA_Y = 0.5698402909980532;

/*
 * R2 uniform in (0, 1) for index n, dimension dim.
 * Formula: (0.5 + n * alpha) mod 1
 *
 * The 0.5 offset ensures the result is never exactly 0
 * (which would break Box-Muller's log(u)).
 */
double r2_uniform(unsigned long long n, int dim) {
    double alpha = (dim == 0) ? R2_ALPHA_X : R2_ALPHA_Y;
    double x = 0.5 + (double)n * alpha;
    return x - floor(x); /* fmod without library dependency on long double */
}
#include "black_scholes.h"
#include <math.h>

#define M_SQRT1_2_FALLBACK 0.70710678118654752440

/*
 * Standard normal CDF: Φ(x).
 * Uses erfc for accuracy: Φ(x) = 0.5 * erfc(-x / √2)
 */
static double normal_cdf(double x) {
    return 0.5 * erfc(-x * M_SQRT1_2_FALLBACK);
}

double bs_call_price(double S0, double K, double r, double sigma, double T) {
    double sigma_sqrt_T = sigma * sqrt(T);
    double d1 = (log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / sigma_sqrt_T;
    double d2 = d1 - sigma_sqrt_T;

    return S0 * normal_cdf(d1) - K * exp(-r * T) * normal_cdf(d2);
}
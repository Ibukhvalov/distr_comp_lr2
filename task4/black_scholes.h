#ifndef BLACK_SCHOLES_H
#define BLACK_SCHOLES_H

/*
 * European call option price via the Black-Scholes analytical formula.
 *
 * S0   - initial stock price
 * K    - strike price
 * r    - risk-free interest rate (annual, e.g. 0.05 for 5%)
 * sigma - volatility (annual, e.g. 0.2 for 20%)
 * T    - time to maturity in years (e.g. 1.0)
 *
 * Returns the fair option price.
 */
double bs_call_price(double S0, double K, double r, double sigma, double T);

#endif
"""
Task A5 - Probability of a major outbreak
-----------------------------------------
Starting from a single infected individual, runs many stochastic SIR
simulations and counts the fraction that grow into a "major outbreak"
(final I + R > 10). This is compared to the analytic branching-process
estimate.

Parameters (time in days):
    beta = 3e-4,  mu = 0.1,  N = 1e3,  I0 = 1

Analytic estimate:
    p = 1 - 1 / R0,   where R0 = beta * N / mu
"""

import numpy as np

BETA = 3e-4
MU = 0.1
N = 1_000
NUM_SIMS = 1_000

major_outbreaks = 0
for _ in range(NUM_SIMS):
    S, I, R = N - 1, 1, 0
    while I > 0:
        rate_inf = BETA * S * I
        rate_rec = MU * I
        total = rate_inf + rate_rec
        if np.random.rand() < rate_inf / total:   # infection
            S -= 1
            I += 1
        else:                                      # recovery
            I -= 1
            R += 1
    if (I + R) > 10:
        major_outbreaks += 1

simulated_prob = major_outbreaks / NUM_SIMS
R0 = BETA * N / MU
analytic_prob = 1 - 1 / R0

print(f"Total simulations: {NUM_SIMS}")
print(f"Number of major outbreaks (final cases > 10): {major_outbreaks}")
print(f"Simulated probability of a major outbreak: {simulated_prob}")
print(f"Analytic estimate (1 - 1/R0): {analytic_prob}")

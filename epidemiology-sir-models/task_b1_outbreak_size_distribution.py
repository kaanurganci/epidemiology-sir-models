"""
Task B1 (bullets 1-2) - Distribution of total outbreak size
-----------------------------------------------------------
Let M be the total number ever infected in a stochastic SIR run (the final
value of I + R, run until I hits zero). This script estimates P(M > m) as a
function of m from many simulations, and marks the positive root of the
deterministic final size equation.

Parameters (time in days):
    beta = 3e-4,  mu = 0.1,  N = 1e3,  I0 = 1

The simulations only need to be run once: each run gives one value of M, and
the whole P(M > m) curve is then read off from that sample.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

BETA = 3e-4
MU = 0.1
N = 1_000
NUM_SIMS = 1_000

# --- Sample the final outbreak size M from each simulation ---------------
final_M = np.zeros(NUM_SIMS)
for sim in range(NUM_SIMS):
    S, I, R = N - 1, 1, 0
    while I > 0:
        rate_inf = BETA * S * I
        rate_rec = MU * I
        total = rate_inf + rate_rec
        if np.random.rand() < rate_inf / total:
            S -= 1
            I += 1
        else:
            I -= 1
            R += 1
    final_M[sim] = I + R

# --- Empirical survival curve P(M > m) -----------------------------------
m_vals = np.arange(0, N + 1)
prob_M = np.array([np.mean(final_M > m) for m in m_vals])

# --- Deterministic final size (positive root) ----------------------------
def final_size(x):
    return x - (N - N * np.exp(-BETA * x / MU))


x_star = fsolve(final_size, 0.5 * N)[0]
print("Deterministic final size:", x_star)

plt.figure(figsize=(10, 8))
plt.plot(m_vals, prob_M, color="red")
plt.axvline(x_star, color="black", label="Deterministic final size")
plt.xlabel("Number of individuals (m)")
plt.ylabel("P(M > m)")
plt.title("Probability of an epidemic exceeding size m")
plt.legend()
plt.grid(True)
plt.show()

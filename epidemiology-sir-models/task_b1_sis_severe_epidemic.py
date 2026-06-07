"""
Task B1 (bullet 3) - SIS model and the "final size" definition of a severe epidemic
-----------------------------------------------------------------------------------
Reproduces the solid lines of Fig 4a from:

    Thompson, Gilligan & Cunniffe, "Will an outbreak exceed available resources
    for control? Estimating the risk from invading pathogens using practical
    definitions of a severe epidemic", J. R. Soc. Interface (2020).
    https://royalsocietypublishing.org/doi/epdf/10.1098/rsif.2020.0690

The key difference from SIR is that recovered individuals return to the
susceptible (S) compartment instead of a removed (R) compartment.

For each R0 we estimate the probability that the cumulative number of
infection events reaches at least F, for a range of thresholds F.

Note: this is the slow script in the repo (10,000 runs x 6 values of R0,
each capped at 2,000 infection events). Reduce NUM_SIMS or MAX_INFECTIONS
for a quicker preview.
"""

import numpy as np
import random
import matplotlib.pyplot as plt

MU = 0.1
N = 1_000
NUM_SIMS = 10_000
MAX_INFECTIONS = 2_000


def simulate(beta, mu):
    """Run NUM_SIMS SIS simulations; return cumulative infection counts."""
    cumulative_infections = np.empty(NUM_SIMS)
    for k in range(NUM_SIMS):
        S, I = N - 1, 1
        infections = 0
        # Stop early once the x-axis maximum is exceeded (or I dies out)
        while I > 0 and infections < MAX_INFECTIONS:
            total_rate = beta * I * S + mu * I
            if random.random() < beta * I * S / total_rate:  # infection
                S -= 1
                I += 1
                infections += 1
            else:                                             # recovery -> S
                I -= 1
                S += 1
        cumulative_infections[k] = infections
    return cumulative_infections


def survival_curve(counts):
    """P(cumulative infections >= F) for F = 1 .. MAX_INFECTIONS."""
    F_vals = np.arange(1, MAX_INFECTIONS + 1)
    return np.array([np.mean(counts >= F) for F in F_vals])


# Infection rates chosen to give a spread of R0 = beta * N / mu values
betas = [1 / 12500, 101 / 1_000_000, 11 / 100_000,
         13 / 100_000, 16 / 100_000, 1 / 5_000]

F_vals = np.arange(1, MAX_INFECTIONS + 1)
ax = plt.axes()
for beta in betas:
    counts = simulate(beta, MU)
    probs = survival_curve(counts)
    R0 = round(N * beta / MU, 2)
    ax.step(F_vals, probs, where="post", label=f"R\u2080 = {R0}")

ax.set_xscale("log")
ax.set_xlabel("number of infections (F)")
ax.set_ylabel("probability of at least F infections")
ax.set_xlim(xmin=1)
ax.set_ylim(0, 1)
ax.legend()
plt.show()

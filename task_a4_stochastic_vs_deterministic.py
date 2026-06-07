"""
Task A4 - Stochastic vs deterministic SIR
-----------------------------------------
Runs many simulations of the stochastic (Gillespie-style) SIR model, averages
the number of infected at fixed time points, and overlays the deterministic
solution for comparison.

Parameters (time in days):
    beta = 3e-4,  mu = 0.1,  N = 1e3,  I0 = 10

Because events in a stochastic simulation happen at random times, each run
records the value of I onto a fixed time grid (t = 0, 0.5, 1, ..., 100) so the
runs can be averaged together. The averaged curve sits slightly below the
deterministic peak (a consequence of Jensen's inequality - see the README).
"""

import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.integrate import odeint

BETA = 3e-4
MU = 0.1
N = 1_000
I0 = 10
N_SIMS = 100

# Fixed time grid that every stochastic run is sampled onto
t_grid = np.linspace(0, 100, 201)


def stochastic_simulation():
    """One stochastic SIR run; returns I sampled on t_grid."""
    I_vals = np.zeros(len(t_grid))
    S, I = N - I0, I0
    t = 0.0
    I_vals[0] = I0

    next_pos = 1  # next grid point still to be filled
    while I > 0 and next_pos < len(t_grid):
        # Time to the next event (exponential waiting time)
        total_rate = BETA * I * S + MU * I
        t -= np.log(random.random()) / total_rate

        # Fill every grid point that occurred before this event
        while next_pos < len(t_grid) and t_grid[next_pos] < t:
            I_vals[next_pos] = I
            next_pos += 1

        # Decide whether the event was an infection or a recovery
        if random.random() < BETA * I * S / total_rate:
            S -= 1
            I += 1
        else:
            I -= 1
    return I_vals


# --- Average the stochastic model over many runs -------------------------
I_sum = np.zeros(len(t_grid))
for _ in range(N_SIMS):
    I_sum += stochastic_simulation()
I_avg = I_sum / N_SIMS

plt.plot(t_grid, I_avg, lw=2,
         label=f"Stochastic (average of {N_SIMS} simulations)")

# --- Deterministic model for comparison ----------------------------------
def sir(y, t):
    S, I, R = y
    return -BETA * S * I, BETA * S * I - MU * I, MU * I


t_det = np.linspace(0, 100, 1001)
det = odeint(sir, [N - I0, I0, 0], t_det)
plt.plot(t_det, det[:, 1], lw=2, label="Deterministic")

plt.xlabel("time", fontsize=14)
plt.ylabel("I", fontsize=14)
plt.title("Stochastic vs deterministic - number of infected", fontsize=15)
plt.legend(fontsize=9, loc="upper right")
plt.show()

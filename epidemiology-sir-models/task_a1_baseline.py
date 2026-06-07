"""
Task A1 - Baseline deterministic SIR model
-------------------------------------------
Solves the deterministic SIR model for one baseline parameter set, then sweeps
the infection rate (beta) to show how the epidemic peak depends on it.

Parameters (time in days):
    beta = 2e-5    infection rate
    mu   = 0.1     recovery rate
    N    = 1e4     total population
    I0   = 3       initial infected (rest susceptible)

Outputs:
    - Time series S(t), I(t), R(t), with the peak of I marked
    - Phase plane in the (S, I) plane, with start/end/peak marked
    - Peak infected count (printed, floored to an integer)
    - A plot of peak I as a function of beta
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# Fixed model parameters
MU = 0.1
N = 10_000


def sir(y, t, beta):
    """Right-hand side of the SIR ODEs for a given infection rate beta."""
    S, I, R = y
    dS = -beta * S * I
    dI = beta * S * I - MU * I
    dR = MU * I
    return dS, dI, dR


# --- Baseline run ---------------------------------------------------------
beta0 = 2e-5
t = np.linspace(0, 100, 1001)
y0 = [N - 3, 3, 0]

sol = odeint(sir, y0, t, args=(beta0,))
S, I, R = sol.T

peak_pos = np.argmax(I)
print("Maximum number infected:", int(np.floor(I.max())))

# Time series
plt.figure()
plt.plot(t, S, label="S")
plt.plot(t, I, lw=4, label="I")
plt.plot(t, R, label="R")
plt.plot(t[peak_pos], I[peak_pos], "ko", ms=7)  # peak of I
plt.xlabel("time", fontsize=14)
plt.ylabel("S, I, R", fontsize=14)
plt.title("SIR model", fontsize=16)
plt.legend(fontsize=12)
plt.show()

# Phase plane
plt.figure()
plt.plot(S, I)
plt.plot(S[0], I[0], "rd", ms=10)        # start
plt.plot(S[-1], I[-1], "go", ms=10)      # end
plt.plot(S[peak_pos], I[peak_pos], "ko", ms=7)  # peak
plt.xlabel("S", fontsize=14)
plt.ylabel("I", fontsize=14)
plt.title("Phase plane for SIR model", fontsize=16)
plt.show()

# --- Sweep the infection rate --------------------------------------------
# For each beta, solve the model and record the epidemic peak (max of I).
betas = np.linspace(1e-4, 1e-3, 50)
peak_I = [odeint(sir, y0, t, args=(b,))[:, 1].max() for b in betas]

plt.figure()
plt.plot(betas, peak_I, "k.")
plt.xlabel("beta", fontsize=14)
plt.ylabel("max I", fontsize=14)
plt.title("Epidemic peak vs infection rate", fontsize=16)
plt.show()

"""
Task A2 - The effect of vaccination
-----------------------------------
Vaccination is modelled by instantaneously removing V susceptible individuals
into a separate (perfectly protected) compartment at t = 0. This is equivalent
to running the SIR model with a reduced effective population, N - V.

Parameters (time in days):
    beta = 2e-5,  mu = 0.1,  N = 1e4,  I0 = 5

The script sweeps V, plots the final outbreak size (I + R after 500 days)
against the number vaccinated, and overlays the strictly positive root of the
final size equation for V = 1000, 2000, 3000.

Final size equation (derivation in the README):
    x = (N - V) - (N - V) * exp(-beta * x / mu),   x = total ever infected
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import fsolve

BETA = 2e-5
MU = 0.1
N = 10_000


def sir(y, t):
    """Right-hand side of the SIR ODEs (fixed beta)."""
    S, I, R = y
    return -BETA * S * I, BETA * S * I - MU * I, MU * I


# --- Simulated final size vs number vaccinated ---------------------------
t = np.linspace(0, 500, 1001)
V_vals = np.arange(0, 9900, 100)

totals = []
for V in V_vals:
    y0 = [N - 5 - V, 5, 0]
    sol = odeint(sir, y0, t)
    totals.append(sol[-1, 1] + sol[-1, 2])  # I + R at the end

# --- Analytic final size equation markers --------------------------------
def final_size(x, N_eff):
    """Residual of the final size equation for effective population N_eff."""
    return x - (N_eff - N_eff * np.exp(-BETA * x / MU))


marker_Vs = [1000, 2000, 3000]
# A large initial guess steers fsolve toward the strictly positive root.
marker_vals = [fsolve(final_size, 5000, args=(N - V,))[0] for V in marker_Vs]

# --- Plot ----------------------------------------------------------------
plt.figure(figsize=(10, 6))
plt.plot(V_vals, totals, color="black", lw=1, label="Simulation")
plt.plot(marker_Vs, marker_vals, "rd", ms=8, label="Final size equation")
plt.xlabel("Vaccinated (V)", fontsize=13)
plt.ylabel("Total infected + removed (I + R)", fontsize=13)
plt.title("Effect of vaccination on outbreak size", fontsize=16)
plt.legend(fontsize=11)
plt.grid(True)
plt.show()

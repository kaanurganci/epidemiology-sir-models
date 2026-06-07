"""
Task A3 - The effect of social distancing
-----------------------------------------
Social distancing is modelled with a time-dependent infection rate that drops
for a 30-day window starting at time T:

    beta(t) = 2.0e-7        for t < T
    beta(t) = 1.5e-7        for T <= t <= T + 30
    beta(t) = 2.0e-7        for t > T + 30

Parameters (time in days):
    mu = 0.1,  N = 1e6,  initial (S, I, R) = (N - 5, 5, 0)

The script:
    1. Runs the model with T = 30 and plots the S, I, R time series.
    2. Sweeps integer T from 1 to 200, plots the epidemic peak (max I) vs T,
       and reports the T that "flattens the curve" most (lowest peak).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

MU = 0.1
N = 1_000_000


def sir(y, t, T):
    """SIR ODEs with a 30-day reduced-transmission window starting at T."""
    S, I, R = y
    beta = 1.5e-7 if T <= t <= T + 30 else 2e-7
    dS = -beta * S * I
    dI = beta * S * I - MU * I
    dR = MU * I
    return dS, dI, dR


t = np.linspace(0, 200, 1001)
y0 = [N - 5, 5, 0]

# --- 1. Baseline distancing scenario, T = 30 -----------------------------
sol = odeint(sir, y0, t, args=(30,))
S, I, R = sol.T

plt.figure()
plt.plot(t, S, label="S")
plt.plot(t, I, lw=3, label="I")
plt.plot(t, R, label="R")
plt.xlabel("time", fontsize=14)
plt.ylabel("S, I, R", fontsize=14)
plt.title("Social distancing window starting at T = 30", fontsize=15)
plt.legend(fontsize=12)
plt.show()

# --- 2. Find the T that minimises the epidemic peak ----------------------
T_span = np.arange(1, 201)
peak_I = np.array([odeint(sir, y0, t, args=(T,))[:, 1].max() for T in T_span])

best_T = T_span[np.argmin(peak_I)]
print(f"The value of T that flattens the curve the most is {best_T}")

plt.figure()
plt.plot(T_span, peak_I)
plt.xlabel("T (start of distancing window)", fontsize=14)
plt.ylabel("max number of infected", fontsize=14)
plt.title("Epidemic peak vs distancing start time", fontsize=15)
plt.show()

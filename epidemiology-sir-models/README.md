# Modelling in Epidemiology — Deterministic & Stochastic SIR Models

A small collection of Python scripts exploring **compartmental epidemic models**,
built around the classic **SIR model** (Susceptible → Infected → Recovered) and
its stochastic counterpart. The code looks at how public-health interventions
(vaccination, social distancing) change the course of an outbreak, and at the
randomness that governs whether a handful of early cases fizzles out or grows
into a major epidemic.

Originally written as a university computational-maths project; cleaned up here
into self-contained scripts.

---

## The model

The deterministic SIR model is a system of three ordinary differential equations:

```
dS/dt = -beta * S * I
dI/dt =  beta * S * I - mu * I
dR/dt =  mu * I
```

| Symbol | Meaning |
|--------|---------|
| `S`    | number of **susceptible** individuals |
| `I`    | number of **infected** individuals |
| `R`    | number of **recovered / removed** individuals |
| `beta` | infection rate (per susceptible–infected contact, per day) |
| `mu`   | recovery rate (per day); average infectious period is `1/mu` |
| `N`    | total population, `S + I + R` |
| `R0`   | basic reproduction number, `R0 = beta * N / mu` — the average number of new cases caused by one case in a fully susceptible population. `R0 > 1` allows an epidemic to grow. |

The **stochastic** version treats `S`, `I`, `R` as whole numbers of individuals
and simulates infection and recovery as discrete random events (a Gillespie /
continuous-time Markov chain approach). Averaging many stochastic runs is then
compared against the smooth deterministic solution.

Time is measured in **days** throughout.

---

## Repository structure

| File | What it does |
|------|--------------|
| `task_a1_baseline.py` | Baseline deterministic SIR; time series, phase plane, and how the epidemic peak scales with `beta`. |
| `task_a2_vaccination.py` | Vaccination as an instantaneous removal of susceptibles; final outbreak size vs number vaccinated, with the analytic final-size equation overlaid. |
| `task_a3_social_distancing.py` | A temporary drop in `beta` over a 30-day window; finds the start time `T` that most "flattens the curve". |
| `task_a4_stochastic_vs_deterministic.py` | Averages 100 stochastic runs and compares against the deterministic solution. |
| `task_a5_major_outbreak.py` | Estimates the probability that one initial case grows into a major outbreak; compares to the `1 - 1/R0` formula. |
| `task_b1_outbreak_size_distribution.py` | The full distribution `P(M > m)` of total outbreak size, with the deterministic final size marked. |
| `task_b1_sis_severe_epidemic.py` | A stochastic **SIS** model (recovered individuals become susceptible again); reproduces the "final size" definition of a severe epidemic from Thompson et al. (2020). |

---

## Tasks in detail

### A1 — Baseline
Solves the SIR model for `beta = 2e-5, mu = 0.1, N = 1e4`, starting from 3
infected. Produces a time series and a phase-plane plot (with the epidemic peak
marked), then sweeps `beta` to show the peak rising and saturating toward `N`.

### A2 — Vaccination
Vaccination is modelled by moving `V` susceptibles into a separate, perfectly
protected compartment at `t = 0` — equivalent to running SIR with a reduced
effective population `N - V`. The simulated final size is compared against the
positive root of the **final size equation**:

```
x = (N - V) - (N - V) * exp(-beta * x / mu)
```

where `x = R(∞)` is the total number ever infected.

<details>
<summary>Derivation of the final size equation</summary>

Dividing the `dI/dt` equation by `dS/dt` gives

```
dI/dS = -1 + mu / (beta * S)
```

Integrating:

```
I = -S + (mu/beta) ln(S) + C
```

Using the initial conditions `I(0) + S(0) = N - V`:

```
I = -S + (mu/beta) ln(S) + (N - V) - (mu/beta) ln(S(0))
```

At the end of the outbreak `I(∞) = 0` and `S(∞) + R(∞) = N - V`. Taking
`t → ∞` and approximating `S(0) ≈ N - V` gives

```
R(∞) = (N - V) - (N - V) exp(-(beta/mu) R(∞))
```

which, writing `x = R(∞)`, is the final size equation above.
</details>

### A3 — Social distancing
The infection rate drops to `1.5e-7` for a 30-day window starting at time `T`,
and is `2e-7` otherwise (`mu = 0.1, N = 1e6`). Sweeping `T` from 1 to 200 days
shows there is an optimal start time that minimises the epidemic peak — start
too early and the outbreak simply rebounds afterwards; start too late and the
peak has already passed.

### A4 — Stochastic vs deterministic
Because stochastic events happen at random times, each run records `I` onto a
fixed time grid so the runs can be averaged. The averaged stochastic peak sits
**slightly below** the deterministic peak. This is a consequence of **Jensen's
inequality**: the deterministic model computes infection rate as `beta · S̄ · Ī`
(a product of averages), whereas the stochastic model averages the product
`beta · S · I` over individual realisations. Since `S` and `I` are negatively
correlated, the average of the product is smaller than the product of the
averages.

### A5 — Probability of a major outbreak
From a single initial case, the proportion of runs reaching `I + R > 10` is
compared against the branching-process estimate `p = 1 - 1/R0`. With `R0 = 3`,
both come out near `0.67`.

### B1 — Extensions
* **Outbreak-size distribution** — `P(M > m)` for the total number ever infected,
  with the deterministic final size marked as a vertical line.
* **Stochastic SIS model** — recovered individuals return to `S`. Reproduces the
  "final size" severe-epidemic curves (Fig 4a) from Thompson, Gilligan &
  Cunniffe (2020) across a range of `R0` values.
* **Beyond SIR** (notes):
  * **SEIR** adds an *Exposed* compartment for an incubation period before
    individuals become infectious — appropriate for diseases such as measles.
  * Models incorporating behavioural feedback (e.g. distancing that tightens as
    cases rise) better capture diseases like COVID-19.
  * **Age-structured / network models** drop the well-mixed assumption and let
    contact rates depend on age or social structure, since some demographics are
    more exposed or more vulnerable than others.
  * The basic SIR model suits pathogens with fast transmission and lasting
    immunity (e.g. mumps).

---

## Running

```bash
pip install -r requirements.txt
python task_a1_baseline.py
```

Each script is standalone and pops up its figures with matplotlib. The two
stochastic B1 scripts run many simulations, so they take longer — in particular
`task_b1_sis_severe_epidemic.py` (10,000 runs × 6 values of `R0`). Lower the
`NUM_SIMS` constant at the top of those files for a faster preview.

---

## References

1. Thompson, Gilligan & Cunniffe (2020), *Will an outbreak exceed available
   resources for control? Estimating the risk from invading pathogens using
   practical definitions of a severe epidemic*, J. R. Soc. Interface.
   <https://doi.org/10.1098/rsif.2020.0690>
2. Hong, Wang & Yang (2021), *Implications of stochastic transmission rates for
   managing pandemic risks*, The Review of Financial Studies.
   <https://doi.org/10.1093/rfs/hhaa132>

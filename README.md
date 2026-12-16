![skewfold — stochastic volatility pricing and calibration. Synthetic implied volatility surface from 30 to 730 days.](docs/figures/hero.png)

# Skewfold

*The geometry of volatility.*

**How much of a calibration error comes from the model, and how much comes from the numerical solver?** This Python library prices European options under Heston, SABR and Rough Heston. It pairs a fast calibration path with independent repricing, convergence checks and reproducible experiments.

[Quick start](#quick-start) · [Surface experiment](#one-surface-three-calibrations) · [Solver benchmarks](#accuracy-and-computational-cost) · [Parameter recovery](#recovering-the-hurst-parameter) · [Equation audit](docs/audit.md)

## One surface, three calibrations

![Four common-scale implied volatility surfaces showing synthetic market, Heston, SABR and Rough Heston](docs/figures/surfaces.png)

The **synthetic market** mixes two Heston *prices* with weights 68% and 32%, then inverts each price to Black volatility. The mixture creates a surface outside a single parameter set. Eight expiries span 30–730 calendar days. Each has 15 forward strikes between 86% and 114%. We fit 88 observations and reserve 32 for strike interpolation at the same expiries.

| Fit and evaluation | Free parameters | Training IV RMSE | Held-out IV RMSE | Worst held-out error |
|---|---:|---:|---:|---:|
| Heston · Laguerre fit, sinh check | 5 | 12.13 bp | 11.44 bp | 21.90 bp |
| SABR · fixed β = 1 | 3 × 8 | 3.64 bp | 3.46 bp | 8.46 bp |
| Rough Heston · Padé (4,4) | 6 | 12.27 bp | 11.79 bp | 23.94 bp |
| Same rough fit · Adams repricing | unchanged | 12.60 bp | 12.10 bp | 23.61 bp |

One volatility basis point is 0.0001 in decimal IV. SABR fits each smile separately with 24 free parameters. Heston and Rough Heston share one vector across all maturities. The rough fit reached its upper bound $H=0.49$. These results measure interpolation on a single synthetic surface. They provide no time-forward or real-market performance evidence.

![Smiles at 30, 182 and 730 days with fitted lines and training and held-out markers](docs/figures/smiles.png)

The largest Heston-family errors concentrate in short-dated wings. Across all four evaluations, the sampled normalized calls passed calendar, vertical spread and butterfly checks. The triangles below mark withheld strikes at 90%, 96%, 102% and 108% of forward.

![Signed model minus market IV residuals with a shared zero-centered color scale](docs/figures/residuals.png)

[Panel and predictions](research/results/surface.csv) · [Parameters, losses and rejected trials](research/results/calibration.json) · [Data generator and optimization settings](research/surface.py)

## Quick start

Python 3.10 or later. From the repository root, install the package and development dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

For pricing alone use `python -m pip install -e .`. The `excel` and `research` extras add workbook support and plotting respectively.

```python
import numpy as np
from skewfold.heston import HestonPricer
from skewfold.sabr import SABRParams, SABRPricer
from skewfold.rough_heston import AdamsConfig, RoughHestonParams, RoughHestonPricer

trade = dict(T=0.5, K=np.array([90., 100., 110.]),
             option_params=(100., 0.04, 0.015), option_type="call")
variance = dict(kappa=1.5, theta=.04, sigma=.4, v0=.04, rho=-.7)
rough = RoughHestonParams(H=.2, **variance)

print(HestonPricer("sinh").vanilla_price(**trade, heston_params=variance))
print(SABRPricer().vanilla_price(**trade, sabr_params=SABRParams(.2, 1., -.4, .5)))
engine = RoughHestonPricer("adams", AdamsConfig(time_steps=1600))
print(engine.vanilla_price(**trade, rough_heston_params=rough))
```

The common market tuple is $(S_0,r,q)$, with years, decimal volatility and continuously compounded rates. Pass `F=` to override carry with a quoted forward. The same forward must be used for pricing, parity and inversion.

## Mathematical foundations

| Model | Stochastic mechanism | What the library computes | Main qualification |
|---|---|---|---|
| Heston | Mean-reverting square-root variance | Affine CF, two-probability Laguerre or covered-call sinh inversion | Fixed nodes can miss short-dated wings |
| SABR | Forward diffusion with elasticity β and lognormal volatility | Hagan lognormal IV and Black prices | Asymptotic expansion, no global arbitrage guarantee |
| Rough Heston | Power-law memory in the variance equation | Numba fractional Adams or two-point Padé orders 2–6, sinh inversion and conformal bootstrap | Time resolution, rational poles and contour sensitivity |

For normalized log-return $X_T=\log(S_T/F_T)$, set $a=H+1/2$ and $R(u,h)=-u(u+i)/2+(iu\rho\sigma-\kappa)h+\sigma^2 h^2/2$. The fractional Riccati equation and transform are

$$
h(t,u)=\frac{1}{\Gamma(a)}\int_0^t (t-s)^{a-1}R(u,h(s,u))\,ds,
\qquad
\log\phi_T(u)=\int_0^T[\kappa\theta h(t,u)+v_0R(u,h(t,u))]dt .
$$

With $H=1/2$ the kernel is constant and the Riccati equation becomes the classical Heston ODE. The diffusion coefficient $\sigma$ equals $\gamma\nu$ in the SINH paper and `nu` in Gatheral's R implementation. The [equation audit](docs/audit.md) reconciles the conventions and gives the Padé matching system, contour map and convergence criteria.

![Hurst sensitivity and convergence to classical Heston against time-step change](docs/figures/hurst.png)

At $H=0.499$ the maximum price difference to classical Heston is $8.66\times10^{-4}$ in this strip. At $H=0.5$ it falls to $2.43\times10^{-8}$, below the observed 1,200-to-2,400 step change.

## Accuracy and computational cost

![Convergence under time refinement and measured price error versus runtime for Adams and Padé](docs/figures/numerics.png)

| Method | 64 CF values, ms | Max absolute CF error | 41 prices, ms | Max absolute price error |
|---|---:|---:|---:|---:|
| Adams 400 | 3.28 | 2.03e−6 | 12.47 | 8.58e−6 |
| Adams 800 | 11.57 | 7.56e−7 | 44.68 | 2.77e−6 |
| Adams 1,600 | 45.97 | 2.46e−7 | 161.93 | 8.40e−7 |
| Adams 3,200 | 167.05 | 6.19e−8 | 651.50 | 2.04e−7 |
| Padé (2,2) | 1.51 | 1.64e−2 | 4.17 | 4.45e−2 |
| Padé (3,3) | 1.98 | 2.75e−3 | 5.62 | 7.06e−3 |
| Padé (4,4) | 2.63 | 3.15e−4 | 7.62 | 8.64e−4 |
| Padé (5,5) | 3.19 | 1.58e−4 | 9.63 | 4.70e−4 |
| Padé (6,6) | 4.33 | 1.13e−3 | 12.14 | 1.96e−3 |

Reference prices use Adams with 6,400 time steps. Doubling from 3,200 moved prices by at most $2.04\times10^{-7}$. Independently tightening the Fourier grid at 3,200 steps moved them by $9.24\times10^{-13}$. In this case order 6 lost accuracy relative to order 5. Reference differences are empirical.

The [benchmark](research/benchmark.py) uses the quick-start model, 41 calls at strikes 80–120 and a separate real-frequency grid from 0.1 to 20. Each time is the median of seven warm batch calls, excluding JIT compilation. Darwin x86-64, Python 3.10.11, NumPy 1.24.0, SciPy 1.14.0, Numba 0.61.0 with four threads. [All samples and reference changes](research/results/benchmark.json).

## Recovering the Hurst parameter

![Conditional profile loss and free-H estimates for four Adams-generated panels at three noise levels](docs/figures/recovery.png)

Four independent model specifications use $H\in\{.05,.10,.20,.40\}$ with the same five nuisance parameters. Each synthetic panel has 35 OTM or ATM quotes across five maturities. Adams generates the prices with 3,200 steps. We perturb Black IV by Gaussian noise with standard deviations 0, 2 and 10 bp. Seeds 17, 41 and 83 determine paired noise draws and distinct starting vectors.

For each fit, bounded least squares minimizes squared price residuals divided by squared market vega, with a floor of 1 on vega. Padé (4,4) evaluates the objective. Adams independently reprices the six fitted parameters at 2,400 steps. For seed 17 each profile fixes H at 12 points and reoptimizes the other five parameters in both directions away from the free solution.

| True H | Mean fitted H, no noise | Range at 2 bp | Range at 10 bp | H RMSE at 10 bp |
|---:|---:|---:|---:|---:|
| 0.05 | 0.05007 | 0.0486–0.0513 | 0.0433–0.0585 | 0.0063 |
| 0.10 | 0.10022 | 0.0981–0.1022 | 0.0895–0.1114 | 0.0091 |
| 0.20 | 0.20025 | 0.1975–0.2032 | 0.1860–0.2160 | 0.0128 |
| 0.40 | 0.40031 | 0.3978–0.4063 | 0.3865–0.4313 | 0.0247 |

All 36 free fits and 144 conditional fits reported successful termination. In the noiseless runs the median Adams-repriced IV RMSE ranged from 0.092 to 0.514 bp across the four panels. Generator time-step and tail probes changed IV by at most 0.0018 bp. In this setup the cross-solver discrepancy is measurable even before adding noise.

The profile is a local optimization diagnostic. A shallow minimum means changes to the variance parameters can compensate for H. Three starts and a coarse grid cannot establish global identification. Noise can break the original surface's static constraints. All perturbed quotes enter the loss.

[Parameter errors](research/results/recovery_summary.csv) · [Synthetic panels](research/results/panels.json) · [All fits, profiles, Jacobian singular values and statuses](research/results/recovery.json)

## Architecture

```mermaid
flowchart LR
    A[Explicit market schema] --> B[Forward quotes and Black inversion]
    S[Synthetic panels] --> B
    B --> C[Bounded calibration]
    C --> H[Heston affine CF]
    C --> R[Rough Riccati]
    C --> V[SABR smiles]
    H --> G[Gauss–Laguerre]
    H --> F[Covered-call sinh]
    R --> P[Adams or Padé]
    P --> F
    V --> D[Prices and implied vols]
    F --> D
    G --> D
    D --> Q[Parity, bounds and refinement]
    Q --> E[Benchmarks and figures]
```

## Reproduce the research

Run from the project root after installing the development extra. Each calculation writes into `research/results/`. To redraw the figures alone, run the last command against the saved files.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NUMBA_NUM_THREADS=4 MPLBACKEND=Agg
python -m research.published
python -m research.surface
python -m research.benchmark
python -m research.recovery
python -m research.summarize
python -m research.figures
```

The optional historical checks require the trusted Git revision and the original local Python files, respectively. Run `python -m research.audit_heston` and `python -m research.compare_reference /path/to/rough_heston_reference` only with those sources available.

## Evidence and limitations

The [audit](docs/audit.md) separates confirmed defects from modelling assumptions and numerical limitations. It includes the [unclipped Heston replay](research/results/legacy.json), [local source comparison](research/results/reference.json) and [published examples](research/results/published.json). The unresolved Table 1 discrepancy and a negative Padé wing price remain visible. Raw outputs are never projected onto price bounds. Inspect optimizer statuses and refinement histories before relying on a fit.

All new figures use computed synthetic data. The hero interpolates the synthetic IV grid for display. No redistribution rights have been established for private market quotes. No vendor workbook is included.

## Selected references

- [Heston (1993), A Closed-Form Solution for Options with Stochastic Volatility](https://doi.org/10.1093/rfs/6.2.327)
- [Hagan, Kumar, Lesniewski & Woodward (2002), Managing Smile Risk](https://derivativesacademy.com/storage/uploads/files/modules/resources/1702213496_hagan_kumar_lesniewski_woodward_managing_smile_risk.pdf)
- [El Euch & Rosenbaum, The characteristic function of rough Heston models](https://arxiv.org/abs/1609.02108)
- [Gatheral & Radoičić, Rational approximation of the rough Heston solution](https://doi.org/10.1142/S0219024919500109) and [Gatheral's reference implementations](https://github.com/jgatheral/RationalRoughHeston)
- [Boyarchenko, de Innocentis & Levendorskiĭ, Fast reliable pricing and calibration of the rough Heston model](https://arxiv.org/abs/2508.15080)

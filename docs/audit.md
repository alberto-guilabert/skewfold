# Numerical audit and conventions

The integration starts at `e58c12e` on `feat/rough-heston`, which contains main through `0e8e5b1`. All checks below use synthetic contracts. The reference was read only. The optional [comparison](../research/compare_reference.py) copies Python transform files to a temporary directory before importing them. The original workbooks, experiment paths, import-time calibration and unfinished path simulator are excluded.

## Model contract

At valuation time zero take deterministic carry, a positive forward $F_T$ and discount $D_T=e^{-rT}$. Use a supplied forward consistently for strikes, model prices, bounds, parity, implied volatility and vega. Otherwise $F_T=S_0e^{(r-q)T}$. The transform is of $X_T=\log(S_T/F_T)$ and uses $+iuX_T$. The covered call is $D_T E[\min(S_T,K)]$. Strike convexity is tested with divided differences. Calendar tests compare normalized call prices at constant forward moneyness on the reported panel.

Under the pricing measure, $dS_t/S_t=(r-q)dt+\sqrt{V_t}\,dW_t$, with $d\langle W,B\rangle_t=\rho\,dt$. For $a=H+1/2$,

$$
V_t=v_0+\int_0^t\frac{(t-s)^{a-1}}{\Gamma(a)}
\left[\kappa(\theta-V_s)ds+\sigma\sqrt{V_s}\,dB_s\right].
$$

The classical model uses $a=1$. We assume a true normalized stock martingale. The Feller condition $2\kappa\theta\ge\sigma^2$ is a classical boundary diagnostic, not a fitting constraint. Ratio, sign and time conventions matter more than parameter names.

| Symbol in skewfold | [El Euch & Rosenbaum, Theorem 4.1](https://arxiv.org/pdf/1609.02108) | [Boyarchenko, de Innocentis & Levendorskiĭ, v3](https://arxiv.org/pdf/2508.15080v3) | [Gatheral, RationalRoughHeston](https://github.com/jgatheral/RationalRoughHeston) |
|---|---|---|---|
| $a$ | $\alpha$ | $\alpha$ | al |
| $\kappa$ | $\lambda$ | $\gamma$ | lam |
| $\sigma$ | $\lambda\nu$ | $\gamma\nu$ | nu |
| $\theta,v_0$ | mean, initial variance | mean, initial variance | input forward variance curve in the CF routines |

### Equations and implementations

| Source | Equation or operation | Resolution in this repository |
|---|---|---|
| [Heston (1993)](https://doi.org/10.1093/rfs/6.2.327), (17)–(18), Appendix | Riccati probabilities $P_1,P_2$ | Normalize by forward. The stock numeraire shifts $u$ to $u-i$. Invert each probability separately with Gauss–Laguerre. The second engine integrates a covered payoff. |
| [The Little Heston Trap](https://www.ma.imperial.ac.uk/~ajacquie/IC_Num_Methods/IC_Num_Methods_Docs/Literature/HestonTrap.pdf) | Decaying square-root branch | Set $Q=u(u+i)$, $b=\kappa-i\rho\sigma u$, $d=\sqrt{b^2+\sigma^2 Q}$, $L=(1-e^{-dT})/d$. Use $L=T$ at zero. With $m=(b-d)/\sigma^2$, $A=1+\sigma^2mL/2$, the exponent is $\kappa\theta(mT-2\log(A)/\sigma^2)-v_0 QL/(2A)$. Rationalize $m=-Q/(b+d)$ for nonnegative real part of $b$. The zero diffusion branch integrates deterministic mean reversion. |
| [Hagan et al.](https://derivativesacademy.com/storage/uploads/files/modules/resources/1702213496_hagan_kumar_lesniewski_woodward_managing_smile_risk.pdf), (2.15)–(2.18) | $dF=\alpha F^\beta dW$, $d\alpha=\nu\alpha dB$ under the forward measure | For $v=\alpha/(FK)^{(1-\beta)/2}$ and $z=\nu\log(F/K)/v$, evaluate the lognormal expansion with both log-strike corrections and all three time terms. Evaluate $x(z)$ by inverse hyperbolic sines. For small $z$, $z/x=1-\rho z/2+(2-3\rho^2)z^2/12+O(z^3)$. Independently integrate $x'(z)$ in the tests. |
| El Euch & Rosenbaum (23)–(24), SINH paper (2.1)–(2.10) | $h=I^a R$ with zero initial fractional integral | $R= -Q/2+(i\rho\sigma u-\kappa)h+\sigma^2h^2/2$. The semigroup identity $I^{1-a}I^a=I^1$ gives $\log\phi=\int_0^T(\kappa\theta h+v_0R)dt$. This concerns inception. Conditioning at later dates requires variance history. |
| SINH paper §2.4.1–2, (2.17)–(2.21) | Scaled BL predictor and Picard iteration | Subtract $-Qt^a/(2\Gamma(1+a))$, scale by $1+|u|$ and remove constant forcing. Multiply by $\Delta^a/\Gamma(a+2)$ times second differences of $j^{a+1}$ for interior nodes, $k^{a+1}-(k-a)(k+1)^a$ for the first, and one for the last. The previous remainder starts the correction. The count includes that update. Trapezoid the ordinary exponent. Numba parallelizes frequencies. Lag storage is linear in time steps, work quadratic. |
| [Gatheral Adams R](https://github.com/jgatheral/RationalRoughHeston/blob/main/roughHestonAdamsLambda.R), hA and dhA | Unscaled Adams with rectangle predictor and linear corrector | The independent [benchmark](../research/published.py) uses $\Delta^a[(j+1)^a-j^a]/\Gamma(1+a)$ for prediction and one correction. Compare on the same time grid. The R curve-based characteristic function sums both endpoints at full weight in its Adams path. We use trapezoidal endpoints. |
| [Gatheral Padé R](https://github.com/jgatheral/RationalRoughHeston/blob/main/roughHestonPadeLambda.R), h.Pade22–66 and d.h.Pade22–66, [Gatheral & Radoičić](https://doi.org/10.1142/S0219024919500109), [generalization §§2–4](https://arxiv.org/pdf/2310.09181) | Two-point match in $y=t^a$ and evaluation of $R(u,h)$ | For each order $n$, solve the $n$ matching equations below. Evaluate the rational path by Horner's rule. Integrate the exponent with 128 Legendre nodes after $t=Tx^4$. |
| Gatheral curve convolution | $\int_0^T\xi_0(T-s)(R+\kappa h)ds$ | For the mean-reverting model $\xi_0=v_0+\kappa I^a(\theta-\xi_0)$. Exchanging convolution order gives the same exponent for an exact path. A general exogenous curve and approximate paths need not agree with our constant-parameter exponent. |
| [Lewis.R](https://github.com/jgatheral/RationalRoughHeston/blob/main/Lewis.R), SINH paper §§3.1–3.2 | $u=i\omega_1+b\sinh(y+i\omega)$, Jacobian $b\cosh(y+i\omega)$ | The contour passes through $-1<\Im u(0)<0$. Multiply by $e^{iu\log(F/K)}\phi(u)/(u(u+i))$, use conjugate symmetry and $DK/\pi$. Both ends of the **finite** half trapezoid have half weight. At $u=x-i/2$ the denominator is $x^2+1/4$. The independent Lewis rule uses composite Legendre in $x$. |
| SINH paper §§3.2–3.4, §6.2, Appendix B | Contour choice and convergence | The reference chooses the sign by $F-K$. Our bootstrap preserves it, uses $d=0.9(\pi/4-|\omega|)$, $b=1/[\sin(\omega+d)-\sin(\omega-d)]$, $\omega_1=-b\sin(\omega+d)$. The covered-call strip differs from direct OTM contours. We use explicit initial spacing and extent instead of relying on a Hardy norm of 100 or the heuristic (3.13)–(3.16). $N$ counts intervals and $\Lambda=N\zeta$. |
| SINH paper Appendix B.3 | Separate time, Picard, mesh and tail checks | Double time steps, increment corrections, halve spacing at constant extent and extend at constant spacing. Recheck all coordinates independently at the final anchor. Require absolute change $\le a_{tol}+r_{tol}\max(|p|,|p'|)$ per price. Two consecutive stabilized angle choices must agree. No automatic Padé switch, failure recursion, angle minimization or hybrid time grid. |

### Padé derivation and reference comparison

Write $R=A+Bh+Ch^2$, $d=\sqrt{B^2-4AC}$. The coefficient of $y^k$ in $R(u,\sum b_j y^j)$ times $\Gamma(1+ka)/\Gamma(1+(k+1)a)$ gives $b_{k+1}$, with $b_0=0$. For the formal tail set $g_0=(-B-d)/(2C)$ and

$$
d g_k=C\sum_{j=1}^{k-1}g_jg_{k-j}
-\frac{\Gamma(1-(k-1)a)}{\Gamma(1-ka)}g_{k-1}.
$$

Set $q_0=1$. For $i=1,\ldots,n$ solve
$\sum_{j=0}^{i-1} b_{i-j}q_j=\sum_{j=i}^n g_{j-i}q_j=p_i$.
At $a=1$ the inverse-power tails vanish. Use reciprocal gamma at denominator poles. Numerator poles in this formal recurrence make orders 5 and 6 unsupported at $a=2/3$, and order 6 at $a=3/4$. Close to poles, matching can be ill-conditioned. Check denominator roots over the whole integration interval and scaled magnitudes at nodes. This cannot guarantee uniform approximation quality.

[Local source comparison](../research/results/reference.json) uses six frequencies and 51 path times, $H=.2$. Adams CF agreed exactly at 400 steps. Padé paths 2–5 differed by at most $4.4\times10^{-13}$. The reference expanded order-6 denominator fails its own matching system with maximum scaled residual 0.01049. Direct solution gives $3.30\times10^{-15}$ and changes the path by up to 0.13068. This is distinct from the finite approximation error. The original CF perturbed the caller's H near poles. Parameters are now immutable.

## Confirmed defects and empirical checks

* **Heston inversion.** [Raw legacy replay](../research/results/legacy.json) restores prices before floors. For spot 100, one day, strike 105 and zero carry, old sinh returned −3.15469. Holding the mesh fixed and extending the contour by 40% gave the same error. Dividing spacing by eight gave approximately $3.01\times10^{-8}$. This was discretization error. The old tail scale also multiplied by $\sigma$ where the classical high-frequency decay uses division by $\sigma$. The new horizontal mesh independently probes extent and spacing. Legacy Laguerre at 64 nodes gave −0.003197 on this contract. Increasing nodes resolved truncation, but its branch selection also overflowed on the positive-correlation case. Use the decaying transform and exponentially scaled Laguerre recurrence. Fixed-order resolution remains heuristic.
* **Calibration.** Heston passed Laguerre controls to sinh, ignored the seed in DE, assumed one rate per expiry and required vega even when disabled. Both engines now work with grouped market inputs, explicit seeds and price or normalized price MSE. Report both optimizers and best valid evaluations. The former SABR module had invalid syntax, missing imports, unused starts, asymmetric ATM weighting and inconsistent parameter access. Replace the unusable script with bounded sliced calibration and optional sequential penalties. Its plotting and Excel history routines are retired. Rough calibration now checks discounted price bounds and records failed IV inversions by row. Optimizer penalties never count as model observations.
* **Market data and discounting.** The legacy loader accepted mismatched spot or date metadata, the pipelines overwrote supplied forwards, and calendar days were divided by 252 by default in Heston. Explicit units and day bases, ACT/365F by default, validation before filtering and rejection records replace these assumptions. The old rough routines could drop a supplied forward between refinements or mix its phase with discounted spot. Shared inversion now uses $DF$ throughout.
* **Reference refinement.** Early success on any finite vector, shrinking truncation after instability, in-place grid changes and unbounded retries could mask error. New histories retain every failed probe. Parity constructed by subtraction checks bookkeeping only. Independent references check transform and inversion.

## External replication and limits

[Reproduction output](../research/results/published.json) records the two Gatheral convergence notebooks at $u=3-i/2$, $T=3$, $H=.200001$ and $.49999999$. Padé (3,3) matches the displayed path and RHS. All ten real/imaginary maximum RHS errors in the rough notebook agree to displayed precision on its 1,000-step grid through 8 years. That grid is a replication target. Finer Adams comparisons are in the [benchmark](../research/results/benchmark.json).

For the SINH paper, Tables 4 and 5 ATM prices at 0.5 and 2 years reproduce to $10^{-11}$ absolute. Table 1 lists $(\theta,\nu)=(.331,.3156)$ in the caption but (.3156,.331) in (5.1). At one trading day the two ATM results are 0.0050135984 and 0.0050111443 against about 0.0050111581 in row A. The second is closer. The residual exceeds the observed time-step change and remains unresolved. Our contour, caps and parameters are not a bitwise replay. The one-month ATM IV rounds to 0.2075 as in Table 12. No vendor quote, published CPU time or historical calibration was reproduced.

Finite grids cannot certify no arbitrage between strikes. Subtraction can lose deep-wing time value. In the Table 3 case at $T=.1,K=.4$, Laguerre 175 gives a put of about $1.34\times10^{-6}$ while sinh is near machine zero. A tiny negative sinh call at $K=1.6$ remains in the file. The rough order-4 negative-wing regression also remains visible. At large frequencies Picard updates may diverge. Bent contours require analytic continuation outside guaranteed moments. Convergence against a finite reference is empirical. Hagan is a local asymptotic expansion and may give invalid smiles. The Feller boundary, fixed SABR beta, deterministic carry and admissible parameter boxes are modelling choices.

## Provenance and distribution

The GitHub files reviewed on main had blob prefixes `e1491bc` (Adams), `bcacfb7` (Padé), `ed187b3` (Lewis), `2be0941` (Black), `53f348b` and `41d28a3` (notebooks). No redistribution grant was found at the repository root. The mathematical implementations here use independently written equations and the user's local code. No R source, notebook, upstream figure or raw third-party market panel is distributed. The historical SPX illustrations are removed from the branch tip. Git history is unchanged. Check history and rights before any public release. No project license is granted by this audit.

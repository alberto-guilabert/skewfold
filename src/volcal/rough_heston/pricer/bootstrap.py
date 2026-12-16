"""Conformal bootstrap with bounded independent refinement for each contour."""
from dataclasses import dataclass, replace
import numpy as np

from .refinement import RefinementConfig, refine_prices, price_change
from .diagnostics import no_arbitrage_bounds, strike_convexity, strike_monotonicity


@dataclass(frozen=True)
class BootstrapResult:
    prices: tuple
    converged: bool
    history: tuple
    reason: str


def conformal_bootstrap(pricer, *, T, K, option_params, rough_heston_params,
                        option_type='call', F=None, angles=(0., .03, .06),
                        config=RefinementConfig()):
    """Require two distinct, individually stabilized contours to agree.

    The deformation changes sign across the forward for phase decay. The
    strip-intersection rule follows the reference with a 0.9 safety factor.
    Nonzero bends require analytic continuation. No implicit solver change.
    """
    angles = np.asarray(angles, float)
    if (angles.ndim != 1 or len(angles)<2 or not np.isfinite(angles).all() or
            np.any(np.diff(angles)<=0) or angles[0]<0 or angles[-1]>=np.pi/4):
        raise ValueError("need distinct increasing angles in [0, pi/4)")
    no_arbitrage_bounds(T=T,K=K,option_params=option_params,F=F,option_type=option_type)
    spot,r,q = option_params
    f = spot*np.exp((r-q)*T) if F is None else F
    strikes = np.atleast_1d(np.asarray(K,float))
    types = np.broadcast_to(option_type,strikes.shape)
    history = []
    previous = ()
    for angle in angles:
        prices = np.empty(len(strikes))
        trials = []
        failures = []
        for side, mask in [(1,strikes<=f),(-1,strikes>f)]:
            if not mask.any():
                continue
            w = side*angle
            d = .9*(np.pi/4-angle)
            b = 1/(np.sin(w+d)-np.sin(w-d))
            contour = replace(pricer.integration_config, omega=w, b=b, omega1=-b*np.sin(w+d))
            trial = refine_prices(replace(pricer,integration_config=contour),
                T=T,K=strikes[mask],option_params=option_params,F=F,
                rough_heston_params=rough_heston_params,option_type=types[mask],config=config)
            trials.append((side,trial))
            if trial.converged:
                prices[mask] = trial.final_prices
            else:
                failures.append(trial.termination_reason)
        if not failures:
            calls = prices + np.where(types=='put',np.exp(-r*T)*(f-strikes),0.)
            ks, ix = np.unique(strikes,return_index=True)
            for check in (strike_monotonicity,strike_convexity):
                if not check(ks,calls[ix],atol=config.sanity_atol).passed:
                    failures.append(check.__name__)
        history.append((float(angle),tuple(trials),tuple(failures)))
        if failures:
            previous = ()
            continue
        if previous and price_change(previous,prices,atol=config.atol,rtol=config.rtol)[2]:
            return BootstrapResult(tuple(prices),True,tuple(history),'successive contours agree')
        previous = tuple(prices)
    return BootstrapResult(previous,False,tuple(history),'no two consecutive stabilized contours agree')

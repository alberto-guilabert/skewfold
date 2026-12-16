"""Bounded global and local search for surface and slice objectives."""
import numpy as np
from scipy.optimize import differential_evolution, minimize


def bounded_fit(loss, bounds, x0, cfg, *, de_callback=None, local_callback=None):
    bounds = np.asarray(bounds, float)
    x0 = np.asarray(x0, float)
    if (x0.ndim != 1 or bounds.shape != (x0.size,2) or not np.isfinite(x0).all()
            or not np.isfinite(bounds).all() or (bounds[:,0]>bounds[:,1]).any()
            or (x0<bounds[:,0]).any() or (x0>bounds[:,1]).any()):
        raise ValueError("invalid bounds or seed outside bounds")
    best = np.inf
    chosen = None
    failures = []

    def objective(x):
        nonlocal best, chosen
        try:
            value = float(loss(x))
            if not np.isfinite(value):
                raise FloatingPointError('nonfinite loss')
        except (FloatingPointError, OverflowError) as exc:
            failures.append((tuple(x),str(exc)))
            return 1e12
        if value < best:
            best, chosen = value, x.copy()
        return value

    initial = objective(x0)
    de = differential_evolution(objective, bounds, x0=x0, seed=cfg.de_seed,
        popsize=cfg.de_popsize, maxiter=cfg.de_maxiter, tol=cfg.de_tol, atol=cfg.de_atol,
        mutation=cfg.de_mutation, recombination=cfg.de_recombination,
        polish=getattr(cfg,'de_polish',False), callback=de_callback)
    if chosen is None:
        raise FloatingPointError(f'no valid global candidate in {len(failures)} trials: {failures[0]}')
    local = minimize(objective,chosen,method='L-BFGS-B',bounds=bounds,callback=local_callback,
        options=dict(maxiter=cfg.lbfgs_maxiter,ftol=cfg.lbfgs_ftol,gtol=1e-9))
    return dict(x_opt=chosen, loss_opt=best, x_init=x0, loss_init=initial,
                x_de=de.x, loss_de=de.fun, de=de, local=local, failures=tuple(failures))

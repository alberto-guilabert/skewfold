# src/skewfold/heston/calibrator/main.py

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from skewfold.utils.optimization import bounded_fit
from skewfold.heston.characteristic import parameters

from skewfold.utils.params import vec_to_params
from skewfold.heston.pricer.main import HestonPricer

from skewfold.heston.calibrator.refine_data import refine_data
from skewfold.heston.calibrator.loss import loss_function, LossConfig
from skewfold.heston.calibrator.callbacks import make_de_callback, make_lbfgs_callback, DEEarlyStop
from skewfold.heston.calibrator.reporting import print_calibration_summary
from skewfold.heston.calibrator.checks import check_put_call_parity


@dataclass(frozen=True)
class HestonCalibrationConfig:
    # data filters
    mn_low: float = 0.8
    mn_high: float = 1.2
    vega: bool = True
    trading_days: int = 365
    market_quote: str = "otm"

    # pricer
    pricer_method: str = "laguerre"
    pricer_N: int = 185

    # loss
    vega_floor: float = 1e-12
    param_keys: Tuple[str, ...] = ("v0", "kappa", "theta", "sigma", "rho")

    # DE
    de_popsize: int = 10
    de_maxiter: int = 100
    de_tol: float = 1e-12
    de_atol: float = 1e-6
    de_mutation: Tuple[float, float] = (0.3, 0.8)
    de_recombination: float = 0.9
    de_seed: int = 7
    de_polish: bool = False

    # early stop DE
    patience: int = 8
    min_rel_improv: float = 1e-5
    min_abs_improv: float = 1e-6
    max_seconds: Optional[float] = None

    # LBFGS
    lbfgs_maxiter: int = 100
    lbfgs_ftol: float = 1e-12

    # checks
    parity_tol_abs: float = 1e-10


DEFAULT_BOUNDS = {
    "v0": (1e-4, 1.0),
    "kappa": (1e-4, 15.0),
    "theta": (1e-4, 1.0),
    "sigma": (1e-4, 2.0),
    "rho": (-0.9, 0.1),
}


def _bounds_to_list(bounds: Dict[str, Tuple[float, float]], keys: Tuple[str, ...]) -> list[tuple[float, float]]:
    return [tuple(bounds[k]) for k in keys]


def _seed_from_atm_iv(S0: float, df: pd.DataFrame, keys: Tuple[str, ...]) -> np.ndarray:
    iv_atm_guess = float(df.loc[(df["Moneyness"] - 1).abs().idxmin(), "IV"])
    v0_init = max(1e-6, iv_atm_guess**2)
    theta_init = v0_init
    kappa_init = 3.0
    sigma_init = 0.5
    rho_init = -0.5
    x = np.array([v0_init, kappa_init, theta_init, sigma_init, rho_init], dtype=float)

    # in case you ever reorder keys:
    if keys != ("v0", "kappa", "theta", "sigma", "rho"):
        d = {"v0": x[0], "kappa": x[1], "theta": x[2], "sigma": x[3], "rho": x[4]}
        x = np.array([d[k] for k in keys], dtype=float)
    return x


def calibrate_heston(
    *,
    S0: float,
    act_date,
    df: pd.DataFrame,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    cfg: HestonCalibrationConfig = HestonCalibrationConfig(),
    x0: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Fit one Heston parameter set and return both optimizer outcomes."""
    t0 = datetime.now()
    data = refine_data(S0,act_date,df,mn_low=cfg.mn_low,mn_high=cfg.mn_high,
        vega=cfg.vega,trading_days=cfg.trading_days,market_quote=cfg.market_quote)
    pricer = HestonPricer(cfg.pricer_method)
    if cfg.pricer_method=="laguerre":
        pricer.config(N=cfg.pricer_N)
    if sorted(cfg.param_keys)!=sorted(DEFAULT_BOUNDS):
        raise ValueError("param_keys must be a permutation of the Heston keys")
    limits = DEFAULT_BOUNDS if bounds is None else bounds
    if limits.keys()!=DEFAULT_BOUNDS.keys():
        raise ValueError("provide one bound per Heston parameter")
    limits = np.asarray(_bounds_to_list(limits,cfg.param_keys),float)
    for corner in limits.T:
        parameters(vec_to_params(corner,cfg.param_keys))
    if x0 is None:
        x0 = _seed_from_atm_iv(S0,data,cfg.param_keys)
        outside = (x0<limits[:,0]) | (x0>limits[:,1])
        x0[outside] = limits.mean(axis=1)[outside]
    loss_cfg = LossConfig(cfg.param_keys,cfg.vega_floor,cfg.vega)
    def objective(x):
        return loss_function(x,pricer=pricer,S0=S0,df=data,cfg=loss_cfg)
    def unpack(x):
        return vec_to_params(x,cfg.param_keys)
    callback = make_de_callback(objective,unpack,verbose=verbose,early=DEEarlyStop(
        cfg.patience,cfg.min_rel_improv,cfg.min_abs_improv,cfg.max_seconds))
    local,history = make_lbfgs_callback(objective,unpack,verbose=verbose)
    result = bounded_fit(objective,limits,x0,cfg,de_callback=callback,local_callback=local)
    params = unpack(result['x_opt'])
    parity = check_put_call_parity(df=data,pricer=pricer,S0=S0,heston_params=params,
                                   tol_abs=cfg.parity_tol_abs)
    if not parity['ok']:
        raise FloatingPointError(f"parity check failed: {parity}")
    if verbose:
        print_calibration_summary(title="Heston calibration",method=pricer.method,
            keys=cfg.param_keys,params_opt=params,t0=t0,
            **{k:result[k] for k in ("x_init","x_de","x_opt","loss_init","loss_de","loss_opt")})
    return dict(result,params=params,df_refined=data,pricer=pricer,loss_history=history,
                parity=parity,runtime_seconds=(datetime.now()-t0).total_seconds())

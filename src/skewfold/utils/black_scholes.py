"""Spot and continuous-carry API for the common Black implementation."""
import numpy as np
from . import black


def forward(T, option_params):
    s, r, q = map(np.asarray, option_params)
    with np.errstate(over='raise', invalid='raise', under='raise'):
        return s * np.exp((r-q)*np.asarray(T))


def price(iv, T, K, option_params, option_type='call'):
    return black.price(iv, T, K, F=forward(T, option_params), r=option_params[1],
                       option_type=option_type)


def vega(iv, T, K, option_params):
    return black.vega(iv, T, K, F=forward(T, option_params), r=option_params[1])


def iv_objective(iv, mkt_price, T, K, option_params, option_type='call'):
    return mkt_price - price(iv, T, K, option_params, option_type)


def iv_solver(mkt_price, T, K, option_params, option_type='call',
              sigma_lo=0., sigma_hi=5., max_expand=3, tol=1e-12):
    return black.iv_solver(mkt_price, T, K, F=forward(T, option_params),
                           r=option_params[1], option_type=option_type,
                           sigma_lo=sigma_lo, sigma_hi=sigma_hi,
                           max_expand=max_expand, tol=tol)

"""Covered-call inversion with a horizontal sinh mesh and separate refinement probes."""
import numpy as np
from skewfold.heston.characteristic import heston_cf, integrated_variance
from skewfold.utils import black
from skewfold.utils.contour import SinhConfig
from skewfold.utils.fourier import vanilla_price_from_cf
from skewfold.utils.diagnostics import no_arbitrage_bounds


def vanilla_price(T, K, option_params, heston_params, option_type="call",
                  eps=1e-12, safety=.95, F=None):
    """eps controls observed price change in units of discounted forward.

    Probe truncation and spacing independently. The half-strip avoids extrapolating
    the transform beyond known moments. A failed probe never substitutes a price.
    """
    if not 0 < eps < 1 or not 0 < safety <= 1:
        raise ValueError('require 0 < eps < 1 and 0 < safety <= 1')
    no_arbitrage_bounds(T=T,K=K,option_params=option_params,option_type=option_type,F=F)
    spot,r,q = option_params
    f = spot*np.exp((r-q)*T) if F is None else F
    var = integrated_variance(T, heston_params)
    if not T or var == 0 or heston_params['sigma'] == 0:
        return black.price(np.sqrt(var/T) if T else 0., T, K, F=f, r=r, option_type=option_type)
    spacing = .05*safety
    length = max(5., np.arcsinh(12/np.sqrt(var)))
    tolerance = eps*f*np.exp(-r*T)
    def evaluate(h, n):
        if n > 32768:
            raise FloatingPointError("sinh node budget exhausted")
        return vanilla_price_from_cf(lambda u: heston_cf(u,T,heston_params),
            T=T,K=K,option_params=option_params,F=F,option_type=option_type,
            integration_config=SinhConfig(spacing=h, nodes=n))
    n = int(np.ceil(length/spacing))
    base = evaluate(spacing, n)
    for _ in range(9):
        extra = int(np.ceil(1/spacing))
        extended = evaluate(spacing,n+extra)
        finer = evaluate(spacing/2,2*(n+extra))
        tail_ok = np.max(abs(extended-base)) <= tolerance
        mesh_ok = np.max(abs(finer-extended)) <= tolerance
        if tail_ok and mesh_ok:
            return finer
        n += extra
        if mesh_ok:
            base = extended
        else:
            n *= 2
            spacing /= 2
            base = finer
    raise FloatingPointError("sinh mesh or tail did not stabilize")

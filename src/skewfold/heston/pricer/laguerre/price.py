"""Gauss–Laguerre inversion of the two Heston probabilities."""
from functools import lru_cache
from numbers import Integral
import numpy as np
from scipy.special import roots_laguerre

from skewfold.heston.characteristic import heston_cf as normalized_cf, integrated_variance
from skewfold.utils import black
from skewfold.utils.diagnostics import no_arbitrage_bounds


@lru_cache(maxsize=32)
def laggauss_cached(n):
    """Nodes and weights for the ordinary Laguerre weight exp(-x)."""
    if isinstance(n, bool) or not isinstance(n, Integral) or not 2 <= n <= 320:
        raise ValueError("N must be an integer from 2 to 320")
    x, w = roots_laguerre(n)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


@lru_cache(maxsize=32)
def _rule(n):
    """Unweighted integral rule without forming exp(x) or dividing by tiny weights."""
    x, _ = laggauss_cached(n)
    # w_i exp(x_i) = x_i / [n exp(-x_i/2) L_{n-1}(x_i)]^2
    a = np.exp(-x/2)
    b = (1-x)*a
    for j in range(2, n):
        a, b = b, ((2*j-1-x)*b - (j-1)*a)/j
    w = x/(n*b)**2
    if not np.all(np.isfinite(w)):
        raise FloatingPointError("Laguerre weights outside floating point range")
    w.setflags(write=False)
    return x, w


def heston_cf(u, s0, T, r, q, params, which):
    """Legacy log-spot CF under the stock (+1) or cash (-1) numeraire."""
    if which not in (1,-1) or s0 <= 0 or not np.isfinite([s0,r,q]).all():
        raise ValueError("invalid numeraire or market")
    z = np.asarray(u, complex)
    return np.exp(1j*z*(np.log(s0)+(r-q)*T))*normalized_cf(z-1j if which==1 else z,T,params)


def vanilla_price(T, K, option_params, heston_params, option_type=None, N=128, F=None):
    types = np.asarray('call' if option_type is None else option_type)
    no_arbitrage_bounds(T=T, K=K, option_params=option_params, option_type=types, F=F)
    k = np.asarray(K, float)
    spot,r,q = option_params
    f = spot*np.exp((r-q)*T) if F is None else F
    var = integrated_variance(T, heston_params)
    x, w = _rule(N)
    if not T or var == 0 or heston_params['sigma'] == 0:
        return black.price(np.sqrt(var/T) if T else 0., T, k, F=f, r=r, option_type=types)
    # Scale the frequency window by the model variance, independently of strikes.
    scale = 1/max(.5, min(2., 7*np.sqrt(var)))
    u = x*scale
    phase = np.exp(1j*np.outer(np.log(f)-np.log(k), u))
    def probability(shift):
        values = normalized_cf(u+shift, T, heston_params)
        return (.5+(phase @ (w*values/(1j*x))).real/np.pi).reshape(k.shape)
    p1, p2 = probability(-1j), probability(0.)
    result = np.exp(-r*T)*np.where(types == 'call', f*p1-k*p2, k*(1-p2)-f*(1-p1))
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("nonfinite Laguerre price")
    return result

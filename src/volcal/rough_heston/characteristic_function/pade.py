"""Two-point Padé CFs with fixed time quadrature and no solver fallback.

The rational path matches n small-time and n formal large-time coefficients.
A numerator gamma pole in the tail recurrence is an explicit failure.
"""

from functools import lru_cache
from numbers import Integral

import numpy as np
from scipy.special import roots_legendre

from .pade_coefficients import COEFFICIENTS
from .riccati import _frequencies, _validate_maturity, _validate_params, riccati_rhs


def _error(reason, order, u, T, params):
    return FloatingPointError(
        f"Padé order={order}, u={u}, T={T}, params={params}: {reason}"
    )


def _checked_coefficients(u, T, params, order):
    try:
        with np.errstate(all="ignore"):
            p, q = COEFFICIENTS[order](np.asarray(u, complex), params)
    except np.linalg.LinAlgError as exc:
        raise _error("singular matching equations", order, u, T, params) from exc
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(q)):
        raise _error("nonfinite coefficients; singular matching equations or gamma ratios",
                     order, u, T, params)
    # q_0 = 1, so the reciprocal polynomial is monic even if q_n vanishes.
    end = T**params.alpha
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.moveaxis(q, 0, -1)*end**np.arange(len(q))
    if not np.all(np.isfinite(scaled)):
        raise _error("nonfinite scaled denominator", order, u, T, params)
    companion = np.zeros(scaled.shape[:-1]+(order,order),complex)
    companion[...,0,:] = -scaled[...,1:]
    idx = np.arange(1,order)
    companion[...,idx,idx-1] = 1
    try:
        inverse = np.linalg.eigvals(companion)
    except np.linalg.LinAlgError as exc:
        raise _error("denominator root calculation failed", order, u, T, params) from exc
    roots = np.divide(1.,inverse,out=np.full_like(inverse,np.inf),where=inverse!=0)
    suspect = (roots.real >= -1e-10) & (roots.real <= 1+1e-10) & (abs(roots.imag)<=1e-10)
    if suspect.any():
        i,j = np.argwhere(suspect.reshape(-1,order))[0]
        x = roots.reshape(-1,order)[i,j].real
        magnitude = abs(np.polynomial.polynomial.polyval(x,scaled.reshape(-1,order+1)[i]))
        raise _error(f"rational pole/near pole at t**alpha={x*end}; denominator magnitude={magnitude}",
                     order, np.ravel(u)[i], T, params)
    return p,q


@lru_cache(maxsize=1)
def _time_rule():
    nodes, weights = roots_legendre(128)
    x = (nodes+1)/2
    return x**4, 2*weights*x**3


def _evaluate(t, u, T, params, order, p, q):
    y = np.asarray(t)**params.alpha
    with np.errstate(all='ignore'):
        den = np.polynomial.polynomial.polyval(y, q)
        scale = np.polynomial.polynomial.polyval(abs(y), abs(q))
        bad = abs(den) <= 1e-12*scale
        if np.any(bad):
            raise _error(f'near-zero denominator magnitude={np.min(abs(den))}',
                         order, u, T, params)
        h = np.polynomial.polynomial.polyval(y, p)/den
    if not np.all(np.isfinite(h)):
        raise _error('nonfinite rational path', order, u, T, params)
    return h


def rough_heston_cf_pade(u, T, params, *, order=4):
    """Return normalized-forward log-return CF, using Padé order 2, 3, 4, 5 or 6.

    Order 4 is the recommended/default general-purpose approximation.
    Order 5 may provide better accuracy in some regions, but is unsupported
    at alpha=2/3. Order 6 also excludes 3/4. No automatic fallback between Padé orders or to Adams occurs.

    Scalar input returns Python complex; a 1-D vector returns complex128.
    Exact T=0, u=0 and u=-1j identities precede coefficient evaluation: both
    special frequencies have R(u,0)=0, hence the zero Riccati solution.
    H=0.5 uses zero inverse-power tails, without changing model parameters.

    Integrate kappa*theta*h + v0*R(u,h) using fixed 128-point Gauss-Legendre
    time quadrature with t=T*x**4 to smooth the origin. No Fourier integration,
    adaptive refinement, clipping, parameter perturbation or Adams fallback.
    Raises ValueError for invalid configuration and FloatingPointError with
    model context for singular coefficients, near poles or nonfinite output.
    """
    _validate_params(params)
    T = _validate_maturity(T)
    if (isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral)
            or order not in COEFFICIENTS):
        raise ValueError('order must be one of the supported integers: 2, 3, 4, 5, 6')
    frequencies = _frequencies(u)
    result = np.ones(frequencies.size, dtype=np.complex128)
    flat = frequencies.ravel()
    active = (flat != 0) & (flat != -1j)
    if T > 0 and active.any():
        t, w = _time_rule()
        z = flat[active]
        p, q = _checked_coefficients(z, T, params, order)
        h = _evaluate(T*t, z, T, params, order, p, q)
        with np.errstate(all="ignore"):
            exponent = (params.kappa*params.theta*h + params.v0*riccati_rhs(z[:,None], h, params)) @ (T*w)
            result[active] = np.exp(exponent)
        if not np.all(np.isfinite(exponent)) or not np.all(np.isfinite(result)):
            raise _error("nonfinite CF/exponent", order, z, T, params)
    return complex(result[0]) if frequencies.ndim == 0 else result

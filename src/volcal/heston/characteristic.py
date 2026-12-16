"""Affine transform for X = log(S_T / F_T) under deterministic carry."""
import numpy as np


def parameters(params):
    v0, k, theta, sigma, rho = (float(params[key]) for key in
                                ('v0', 'kappa', 'theta', 'sigma', 'rho'))
    if (not np.all(np.isfinite([v0, k, theta, sigma, rho])) or
            min(v0, theta, sigma) < 0 or k <= 0 or abs(rho) > 1):
        raise ValueError('require kappa>0, v0,theta,sigma>=0 and |rho|<=1')
    return v0, k, theta, sigma, rho


def integrated_variance(T, params):
    v0, k, theta, _, _ = parameters(params)
    return theta*T + (v0-theta)*(-np.expm1(-k*T)/k)


def heston_cf(u, T, params):
    """Normalized characteristic function. Complex moments must exist.

    Put L=(1-exp(-dT))/d. The affine denominator is 1+(b-d)L/2.
    This form avoids division by d at a double root and cancellation in b-d.
    """
    v0, k, theta, sigma, rho = parameters(params)
    u = np.asarray(u, dtype=complex)
    if np.ndim(T) or not np.isfinite(T) or T < 0 or not np.all(np.isfinite(u)):
        raise ValueError("invalid frequency or time")
    out = np.ones(u.shape, complex)
    active = (u != 0) & (u != -1j)
    z = u[active]
    if T and z.size:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            Q = z*(z+1j)
            if sigma == 0:
                exponent = -.5*Q*integrated_variance(T, params)
            else:
                b = k-1j*rho*sigma*z
                d = np.sqrt(b*b+sigma**2*Q)
                L = np.divide(-np.expm1(-d*T), d, out=np.full_like(d, T), where=d != 0)
                m = np.empty_like(d)  # (b-d)/sigma**2
                stable = b.real >= 0
                m[stable] = -Q[stable]/(b+d)[stable]
                m[~stable] = (b-d)[~stable]/sigma**2
                a = .5*sigma**2*m*L
                D = -.5*Q*L/(1+a)
                # log1p for complex inputs can round away the small real part.
                log = np.log(1+a)
                small = abs(a)<.25
                w = a[small]
                log[small] = .5*np.log1p(2*w.real+abs(w)**2) + 1j*np.angle(1+w)
                C = k*theta*(m*T-2*log/sigma**2)
                exponent = C + v0*D
            out[active] = np.exp(exponent)
    if not np.all(np.isfinite(out)):
        raise FloatingPointError('nonfinite Heston characteristic function')
    return out.item() if not u.ndim else out

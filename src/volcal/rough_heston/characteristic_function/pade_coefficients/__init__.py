"""Two-point matching in y=t**alpha, orders (2,2) through (6,6)."""
from functools import partial
import numpy as np
from scipy.special import gamma, rgamma


def coefficients(u, params, *, n):
    """Return ascending coefficients, vectorized over frequencies.

    At zero, match P=Q sum b_k y^k through degree n. At infinity,
    match P=Q sum g_k y^-k at degrees n down to 1. Equating the
    coefficients at degrees 1..n gives a small linear system for q_1..q_n.
    """
    a, s = params.alpha, params.sigma
    z = np.asarray(u, complex)
    linear = 1j*z*params.rho*s - params.kappa
    constant = -.5*z*(z+1j)
    c = .5*s*s
    d = np.sqrt(linear**2-4*c*constant)
    b = np.zeros((n+1,)+z.shape, complex)
    g = np.zeros_like(b)
    b[1] = constant/gamma(1+a)
    for i in range(1,n):
        rhs = linear*b[i] + c*sum(b[j]*b[i-j] for j in range(1,i))
        b[i+1] = rhs*gamma(1+i*a)*rgamma(1+(i+1)*a)
    # Rationalize the stable root near zero forcing.
    g[0] = np.where(linear.real <= 0, 2*constant/(d-linear), (-linear-d)/(2*c))
    if a != 1.:
        for i in range(1,n):
            arg = 1-(i-1)*a
            if arg <= 0 and arg == np.floor(arg):
                # A numerator gamma pole is not a reciprocal-gamma zero.
                return np.full_like(b,np.nan), np.full_like(b,np.nan)
            derivative = gamma(arg)*rgamma(1-i*a)*g[i-1]
            g[i] = (c*sum(g[j]*g[i-j] for j in range(1,i))-derivative)/d
    i,j = np.indices((n,n))
    mat = np.where((i>=j).reshape((n,n)+(1,)*z.ndim), b[i-j], -g[j-i])
    mat[i==j] = -g[0]
    mat = np.moveaxis(mat,(0,1),(-2,-1))
    rhs = -np.moveaxis(b[1:],0,-1)[...,None]
    q = np.ones_like(b)
    q[1:] = np.moveaxis(np.linalg.solve(mat,rhs)[...,0],-1,0)
    p = np.zeros_like(b)
    for i in range(1,n+1):
        p[i] = sum(q[j]*b[i-j] for j in range(i))
    return p,q


COEFFICIENTS = {n: partial(coefficients,n=n) for n in range(2,7)}

"""Reproduce legacy clipping on synthetic contracts using trusted historical code only."""
from subprocess import check_output
import json
import numpy as np
from scipy.integrate import quad_vec

REVISION = 'e58c12e'
CASES = [
    ('short', 1/365, .04, 1.5, .04, .4, -.7),
    ('steep', 30/365, .04125, 2., .0314, 1.2, -.73),
    ('positive', 4., .04, .2, .04, 1., .9),
    ('long', 10., .08, 3., .04, .25, -.5),
    ('small_sigma', .25, .04, 1.5, .04, .00001, -.7),
]


def reference(T, strikes, p, tol=1e-11):
    """Lewis integral on the half strip with direct decaying Riccati solution."""
    k, s, rho = p['kappa'], p['sigma'], p['rho']
    def integrand(x):
        z = x - .5j
        b = k - 1j*rho*s*z
        d = np.sqrt(b*b+s*s*(x*x+.25))
        m = -(x*x+.25)/(b+d)
        g = m*s*s/(b+d)
        e = np.exp(-d*T)
        D = m*(1-e)/(1-g*e)
        # Complex log1p can lose small real parts on some NumPy versions.
        a = g*(1-e)/(1-g*e)
        log = .5*np.log1p(-2*a.real+abs(a)**2) + 1j*np.angle(1-a)
        C = k*p['theta']*(m*T + 2*log/s**2)
        return (np.exp(C+p['v0']*D + 1j*x*np.log(100/strikes))).real/(x*x+.25)
    value, error, info = quad_vec(integrand, 0., np.inf, epsabs=tol, epsrel=tol, full_output=True)
    if not info.success:
        raise ArithmeticError(info.message)
    return 100 - np.sqrt(100*strikes)*value/np.pi


def legacy(engine):
    # Extract raw calls before the floors. Never import the current implementations.
    source = check_output(['git','show',f'{REVISION}:src/volcal/heston/pricer/{engine}/price.py'],text=True)
    source = source.split('if __name__')[0].replace('import matplotlib.pyplot as plt','')
    if engine == 'laguerre':
        source = source.replace('return np.maximum(calls, 0.0)', 'return calls')
    else:
        source = source.split('    # No-arbitrage clamps')[0]+'    return call, put, covered_call\n'
    namespace = {}
    exec(compile(source, engine, 'exec'), namespace)
    return namespace


def run():
    lag, sinh = legacy('laguerre'), legacy('sinh')
    strikes = np.array([70., 85., 95., 100., 105., 115., 130.])
    result = {}
    for case,T,v0,k,theta,sigma,rho in CASES:
        p = dict(v0=v0,kappa=k,theta=theta,sigma=sigma,rho=rho)
        ref = reference(T, strikes, p)
        row = dict(T=T, params=p, strikes=strikes.tolist(), reference=ref.tolist())
        for name in ['laguerre64', 'laguerre185','sinh']:
            try:
                if name.startswith('laguerre'):
                    x = lag['vanilla_price'](T,strikes,(100,0,0),p,N=int(name[8:]))
                    lower = 0.
                else:
                    args = (T,strikes,100.,0.,0.,p)
                    x,_,_ = sinh['compute_price_heston_sinh'](*args,*sinh['sinh_trap_params_heston'](*args))
                    lower = np.maximum(100-strikes,0)
                if not np.isfinite(x).all():
                    raise ArithmeticError(f'nonfinite prices at strikes {strikes[~np.isfinite(x)]}')
                row[name] = dict(raw=x.tolist(),max_error=float(max(abs(x-ref))),
                    below_floor=strikes[x<lower].tolist())
            except (ArithmeticError,ValueError) as exc:
                row[name] = dict(failure=str(exc))
            print(case,name,row[name])
        result[case] = row
    return result


if __name__ == '__main__':
    from pathlib import Path
    Path('research/results/legacy.json').write_text(json.dumps(run(), indent=2, allow_nan=False)+'\n')

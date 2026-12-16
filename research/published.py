"""Published numerical examples, with independent standard Adams and Lewis inversion.

Sources, identities and conventions are documented in docs/audit.md.
No external source tree or vendor data is needed to run this script.
"""
from pathlib import Path
from math import gamma
from dataclasses import replace
import json
import numpy as np
from scipy.special import roots_legendre

from skewfold.heston import HestonPricer
from skewfold.rough_heston import RoughHestonParams, RoughHestonPricer, AdamsConfig, SinhConfig
from skewfold.rough_heston.characteristic_function.pade import _checked_coefficients, _evaluate
from skewfold.rough_heston.characteristic_function import riccati_rhs
from skewfold.utils.black import iv_solver


def standard_adams(u,T,p,n):
    """Unscaled product integration with fractional rectangle predictor and one correction."""
    u = np.atleast_1d(u)
    dt, a = T/n, p.alpha
    h = np.zeros((n+1,len(u)),complex)
    f = np.zeros_like(h)
    def rhs(x):
        return -.5*u*(u+1j)+(1j*u*p.rho*p.sigma-p.kappa)*x+.5*(p.sigma*x)**2
    f[0] = rhs(0)
    t = np.arange(n+1,dtype=float)
    predictor = np.diff(t**a)*dt**a/gamma(1+a)
    factor = dt**a/gamma(2+a)
    interior = np.diff(t**(a+1),n=2)
    for k in range(1,n+1):
        guess = predictor[:k][::-1] @ f[:k]
        first = (k-1)**(1+a)-(k-1-a)*k**a
        h[k] = factor*(first*f[0]+interior[:k-1][::-1] @ f[1:k]+rhs(guess))
        f[k] = rhs(h[k])
    if not np.all(np.isfinite(f)):
        raise FloatingPointError('unstable standard Adams reference')
    return h,f


def lewis_reference(K,T,p,steps,limit=130,degree=48):
    """Independent unit-forward, zero-rate OTM price via composite Gauss–Legendre."""
    x,w = roots_legendre(degree)
    edges = np.array([0,1,5,20,60,limit])
    u = (edges[:-1,None]+np.diff(edges)[:,None]*(1+x)/2).ravel()
    weights = (np.diff(edges)[:,None]*w/2).ravel()
    h, rhs = standard_adams(u-.5j,T,p,steps)
    g = p.kappa*p.theta*h+p.v0*rhs
    phi = np.exp((g[1:]+g[:-1]).sum(axis=0)*T/(2*steps))
    integrals = (np.exp(-1j*np.outer(np.log(K),u)) @ (weights*phi/(u*u+.25))).real
    return np.minimum(1.,K)-np.sqrt(K)*integrals/np.pi


def notebook():
    u = 3-.5j
    ts = np.linspace(0,8,1001)
    p = RoughHestonParams(.200001,1.,.04,.4,.04,-.65)
    _,ref = standard_adams(u,8.,p,1000)
    rows = {}
    for n in range(2,7):
        h = _evaluate(ts,u,8.,p,n,*_checked_coefficients(u,8.,p,n))
        errors = riccati_rhs(u,h,p)-ref[:,0]
        rows[n] = [float(max(abs(errors.real))),float(max(abs(errors.imag)))]
    samples = {}
    for H in [.200001,.5-1e-8]:
        model = replace(p,H=H)
        h = _evaluate(3.,u,3.,model,3,*_checked_coefficients(u,3.,model,3))
        rhs = riccati_rhs(u,h,model)
        samples[str(H)] = [h.real,h.imag,rhs.real,rhs.imag]
    return dict(samples=samples, max_rhs_errors=rows)


def paper():
    hp = dict(kappa=1.5768,theta=.0398,sigma=.5751,rho=-.5711,v0=.0175)
    K = np.array([.4,.6,.8,1.,1.2,1.4,1.6])
    data = {}
    for T in [.1,.5,2.]:
        for method in ['laguerre','sinh']:
            pricer = HestonPricer(method)
            if method=='laguerre':
                pricer.config(N=175)
            data[f'heston_{T}_{method}'] = pricer.vanilla_price(T=T,K=K,option_params=(1.,0.,0.),
                heston_params=hp,option_type=np.where(K<=1,'put','call')).tolist()
    # Table 1 caption interchanges theta and nu relative to equation (5.1).
    for label,theta,nu in [('caption',.331,.3156),('eq5_1',.3156,.331)]:
        p = RoughHestonParams(.12,.1,theta,.1*nu,.0392,-.681)
        for T,K in [(1/252,np.linspace(.95,1.05,5)),(1/12,np.linspace(.8,1.2,9))]:
            if T==1/12 and label=='caption':
                continue
            sides = np.where(K<=1,'put','call')
            for steps in [2000,4000]:
                mesh = SinhConfig(spacing=.02,nodes=395 if T<.01 else 330)
                pricer = RoughHestonPricer('adams',AdamsConfig(steps),mesh)
                x = pricer.vanilla_price(T=T,K=K,option_params=(1.,0.,0.),option_type=sides,
                                         rough_heston_params=p)
                data[f'{label}_{T:.6g}_{steps}'] = dict(prices=x.tolist(), iv=[
                    iv_solver(y,T,k,F=1.,r=0.,option_type=typ) for k,y,typ in zip(K,x,sides)])
    return data


if __name__=='__main__':
    out = dict(gatheral=notebook(),boyarchenko=paper())
    Path('research/results/published.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2))

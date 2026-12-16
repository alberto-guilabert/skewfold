"""Reprice a synthetic strip. Retain all timings, convergence checks and raw errors."""
from dataclasses import replace
from pathlib import Path
import json
import platform
from time import perf_counter
import numpy as np
import scipy
import numba
from skewfold.heston import HestonPricer
from skewfold.rough_heston import (RoughHestonParams, RoughHestonPricer,
    PadeConfig, AdamsConfig, SinhConfig, rough_heston_cf_adams, rough_heston_cf_pade)
from skewfold.utils import black
from research.audit_heston import CASES, reference
from research.published import lewis_reference

ROOT = Path(__file__).parent/'results'
P = RoughHestonParams(.2,1.5,.04,.4,.04,-.7)
K = np.linspace(80.,120.,41)
T = .5
MARKET = (100.,.04,.015)
U = np.linspace(.1,20,64)
GRID = SinhConfig(spacing=.025,nodes=240)


def batch(method,cfg,mesh=GRID,p=P):
    return RoughHestonPricer(method,cfg,mesh).vanilla_price(T=T,K=K,
        option_params=MARKET,rough_heston_params=p)


def bench(fn,ref):
    price = fn()
    error = float(max(abs(price-ref)))
    times = []
    for _ in range(7):
        start = perf_counter()
        y = fn()
        times.append(1000*(perf_counter()-start))
        np.testing.assert_allclose(y,price,rtol=0,atol=1e-13)
    return dict(max_abs=error,median_ms=float(np.median(times)),samples_ms=times)


def accuracy():
    results = {}
    k = np.array([70.,85.,95.,100.,105.,115.,130.])
    for name,t,v,kappa,theta,sigma,rho in CASES:
        params = dict(v0=v,kappa=kappa,theta=theta,sigma=sigma,rho=rho)
        ref = reference(t,k,params)
        row = dict(reference_change=float(max(abs(reference(t,k,params,1e-12)-ref))))
        for engine in ['laguerre','sinh']:
            a = HestonPricer(engine)
            row[engine] = bench(lambda:a.vanilla_price(T=t,K=k,option_params=(100,0,0),
                                                        heston_params=params),ref)
        results[name] = row
    return results


def curves():
    levels = [.1,.2,.3,.4,.45,.49,.499,.5]
    hp = dict(kappa=P.kappa,theta=P.theta,v0=P.v0,sigma=P.sigma,rho=P.rho)
    classical = HestonPricer('sinh').vanilla_price(T=T,K=K,option_params=MARKET,heston_params=hp)
    data = []
    for h in levels:
        p = replace(P,H=h)
        a = batch('adams',AdamsConfig(2400),p=p)
        b = batch('adams',AdamsConfig(1200),p=p)
        f = 100*np.exp(.025*T)
        iv = [black.iv_solver(x,T,k,F=f,r=.04) for k,x in zip(K,a)]
        data.append(dict(H=h,iv=iv,max_price_gap=float(max(abs(a-classical))),
                         time_step_change=float(max(abs(a-b)))))
    return data


def main():
    ref = batch('adams',AdamsConfig(6400))
    grid_check = batch('adams',AdamsConfig(3200),SinhConfig(spacing=.0125,nodes=510))
    base = batch('adams',AdamsConfig(3200))
    cf_ref = rough_heston_cf_adams(U,T,P,time_steps=6400)
    checks = dict(time=float(max(abs(ref-base))),mesh_and_tail=float(max(abs(base-grid_check))),
        cf_time=float(max(abs(cf_ref-rough_heston_cf_adams(U,T,P,time_steps=3200)))))
    if max(checks.values())>1e-6:
        raise ArithmeticError(checks)
    print('resolution',checks,flush=True)
    coarse = lewis_reference(K[::10]/100,T,P,800)
    fine = lewis_reference(K[::10]/100,T,P,1600,150,64)
    target = RoughHestonPricer('adams',AdamsConfig(3200)).vanilla_price(
        T=T,K=K[::10]/100,option_params=(1,0,0),rough_heston_params=P,
        option_type=np.where(K[::10]<100,'put','call'))
    checks.update(independent_change=float(max(abs(fine-coarse))),
                  independent_gap=float(max(abs(fine-target))))
    print('independent',checks,flush=True)
    price,cf = {},{}
    for n in [400,800,1600,3200]:
        key = f'Adams {n}'
        price[key] = bench(lambda:batch('adams',AdamsConfig(n)),ref)
        cf[key] = bench(lambda:rough_heston_cf_adams(U,T,P,time_steps=n),cf_ref)
    for n in range(2,7):
        key = f'Padé {n}'
        price[key] = bench(lambda:batch('pade',PadeConfig(n)),ref)
        cf[key] = bench(lambda:rough_heston_cf_pade(U,T,P,order=n),cf_ref)
    out = dict(environment=dict(python=platform.python_version(),os=platform.system(),
        machine=platform.machine(),numpy=np.__version__,scipy=scipy.__version__,
        numba=numba.__version__,numba_threads=numba.get_num_threads()),
        checks=checks,price=price,cf=cf,heston=accuracy(),sensitivity=curves())
    (ROOT/'benchmark.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for key,row in price.items():
        print(key,row['median_ms'],row['max_abs'])


if __name__=='__main__':
    main()

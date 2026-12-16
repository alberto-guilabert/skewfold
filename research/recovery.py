"""Synthetic parameter recovery with seeded starts, quote noise and conditional profiles."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares
from skewfold.rough_heston import (RoughHestonParams, RoughHestonPricer, AdamsConfig,
                                 PadeConfig, SinhConfig)
from skewfold.rough_heston.calibrator import (PreparedQuotes, CalibrationObjective,
                                            CalibrationConfig)
from skewfold.rough_heston.calibrator.loss import quote_iv
from skewfold.utils import black

ROOT = Path(__file__).parent/'results'
TRUTHS = [.05,.1,.2,.4]
SEEDS = [17,41,83]
NOISE = [0,2,10]
GRID = [.025,.05,.075,.1,.15,.2,.25,.3,.35,.4,.45,.49]
TIMES = [.04,.125,.35,.75,1.5]
EXTENTS = [6.65,6.3,5.95,5.6,5.3]
BOUNDS = ((.025,.49),(.35,3.),(.02,.09),(.15,.55),(.02,.075),(-.85,-.25))
CONFIG = CalibrationConfig(bounds=BOUNDS)
FAST = RoughHestonPricer('pade',PadeConfig(4),SinhConfig(spacing=.06,nodes=112))


def adams_prices(p,n,extra=0.):
    rows = []
    for t,length in zip(TIMES,EXTENTS,strict=True):
        k = 100*np.exp(np.linspace(-.21,.21,7)*np.sqrt(t))
        sides = np.where(k<100,'put','call')
        pricer = RoughHestonPricer('adams',AdamsConfig(n),
            SinhConfig(spacing=.025,nodes=round((length+extra)/.025)))
        prices = pricer.vanilla_price(T=t,K=k,option_params=(100.,0.,0.),option_type=sides,
                                      rough_heston_params=p)
        rows.extend((t,x,side,y) for x,side,y in zip(k,sides,prices,strict=True))
    return rows


def ivs(rows):
    return np.array([black.iv_solver(x,t,k,F=100.,r=0.,option_type=side) for t,k,side,x in rows])


def generate():
    panels = []
    for h in TRUTHS:
        p = RoughHestonParams(h,1.35,.052,.32,.04,-.6)
        base = adams_prices(p,3200)
        vols = ivs(base)
        changes = {}
        for label,steps,extra in [('time',1600,0.),('tail',3200,.15)]:
            change = 1e4*abs(ivs(adams_prices(p,steps,extra))-vols)
            changes[label] = float(max(change))
        print('panel', h, changes,flush=True)
        if max(changes.values()) > .1:
            raise ArithmeticError(f'generator resolution change exceeds 0.1 bp: {changes}')
        panels.append(dict(truth=p.to_vector().tolist(),rows=base,iv=vols.tolist(),checks_bp=changes))
    (ROOT/'panels.json').write_text(json.dumps(panels,indent=2,allow_nan=False)+'\n')
    return panels


def quotes(panel,noise,seed):
    t,k,side,_ = zip(*panel['rows'])
    iv = np.array(panel['iv'])+noise*1e-4*np.random.default_rng(seed).standard_normal(len(t))
    price = black.price(iv,t,k,F=100.,r=0.,option_type=side)
    return PreparedQuotes(t,k,[100.]*len(t),[0.]*len(t),[0.]*len(t),side,price,iv)


def fit(q,start,h=None):
    cfg = replace(CONFIG,fixed_H=h)
    obj = CalibrationObjective(q,FAST,cfg)
    lo,hi = np.array(cfg.active_bounds).T
    result = least_squares(lambda x:1e4*obj.residuals(x),start,bounds=(lo,hi),x_scale=hi-lo,
        ftol=1e-8,gtol=1e-8,xtol=1e-8,max_nfev=80)
    nfail = len(obj.failures)
    residuals = 1e4*obj.residuals(result.x)
    if len(obj.failures)!=nfail:
        raise ArithmeticError(obj.failures[-1])
    params = cfg.parameters(result.x)
    row = dict(params=params.to_vector().tolist(),success=bool(result.success),status=int(result.status),
        loss_bp2=float(np.mean(residuals**2)),active=result.active_mask.tolist(),
        nfev=result.nfev,failures=[asdict(f) for f in obj.failures])
    if h is None:
        # H column orthogonal to the span of the other five sensitivity columns.
        J = result.jac
        projected = J[:,0]-J[:,1:]@np.linalg.lstsq(J[:,1:],J[:,0],rcond=None)[0]
        row['projected_bp_per_001_H'] = float(.01*np.sqrt(np.mean(projected**2)))
        row['singular_values'] = np.linalg.svd(J*(hi-lo),compute_uv=False).tolist()
        predicted = adams_prices(params,2400)
        row['adams_iv_rmse_bp'] = float(np.sqrt(np.mean((1e4*(ivs(predicted)-q.market_iv))**2)))
    return row


def run(panels):
    results = []
    lo,hi = np.array(BOUNDS).T
    for panel in panels:
        for noise in NOISE:
            for seed in SEEDS:
                q = quotes(panel,noise,seed)
                start = lo+(hi-lo)*np.random.default_rng(seed+1000).uniform(.22,.78,len(lo))
                free = fit(q,start)
                record = dict(H=panel['truth'][0],seed=seed,noise_bp=noise,start=start.tolist(),free=free)
                # Conditional profile for the same predeclared seed at each noise level.
                if seed==SEEDS[0]:
                    path = []
                    for direction in (-1,1):
                        x = free['params'][1:]
                        for h in sorted(GRID,reverse=direction<0):
                            if (h<=free['params'][0]) != (direction<0):
                                continue
                            point = fit(q,x,h)
                            path.append(point)
                            x = point['params'][1:]
                    record['profile'] = sorted(path,key=lambda a:a['params'][0])
                print(record['H'],noise,seed,free['params'][0],free['adams_iv_rmse_bp'],flush=True)
                results.append(record)
                (ROOT/'recovery.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    return results


if __name__=='__main__':
    run(generate())

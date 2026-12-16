"""Fit the same synthetic panel with three public pipelines. No external data."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
from skewfold.utils import black
from skewfold.heston import HestonPricer
from skewfold.heston.calibrator import HestonCalibrationConfig, calibrate_heston
from skewfold.heston.calibrator.refine_data import refine_data
from skewfold.sabr import calibrate_sliced_sabr, CalibrationConfig as SABRConfig, sabr_iv, SABRParams
from skewfold.rough_heston import RoughHestonPricer, AdamsConfig, PadeConfig, SinhConfig
from skewfold.rough_heston.calibrator import calibrate, PreparedQuotes, CalibrationConfig

ROOT = Path(__file__).parent/'results'
DATE = pd.Timestamp('2025-01-01')
DAYS = [30,60,91,182,273,365,548,730]
M = np.linspace(.86,1.14,15)
MARKET = (100.,.025,.01)
MIXTURE = [
    (.68,dict(kappa=2.2,theta=.034,sigma=.52,v0=.052,rho=-.78)),
    (.32,dict(kappa=.7,theta=.091,sigma=.32,v0=.029,rho=-.15)),
]


def implied(px,t,k,types):
    f = 100*np.exp(.015*t)
    return np.array([black.iv_solver(y,t,x,F=f,r=.025,option_type=side)
                     for y,x,side in zip(px,k,types,strict=True)])


def panel():
    rows = []
    for days in DAYS:
        t = days/365
        f = 100*np.exp(.015*t)
        k = f*M
        types = np.where(M>=1,'call','put')
        px = sum(weight*HestonPricer('sinh').vanilla_price(T=t,K=k,option_params=MARKET,
            option_type=types,heston_params=p) for weight,p in MIXTURE)
        for j,iv in enumerate(implied(px,t,k,types)):
            rows.append({'Exp Date':DATE+pd.Timedelta(days=days),'IV':iv,'ImplFwd':f,
                'Risk Free':.025,'Impl (Yld)':.01,'Moneyness':M[j],'fit':j%3!=2 or j==14})
    return pd.DataFrame(rows)


def status(result):
    return dict(de=result['de'].message,local=result['local'].message,
        local_success=bool(result['local'].success),failures=result['failures'],
        loss=result['loss_opt'],params=result['x_opt'].tolist())


def main():
    raw = panel()
    train = raw[raw.fit].copy()
    data = refine_data(100,DATE,train)
    full = refine_data(100,DATE,raw)
    settings = dict(de_seed=137,de_popsize=4,de_maxiter=4,lbfgs_maxiter=180,lbfgs_ftol=1e-14)
    cfg = HestonCalibrationConfig(**settings,vega_floor=1.)
    bounds = dict(kappa=(.2,5.),theta=(.01,.15),v0=(.01,.15),sigma=(.05,.85),rho=(-.9,.1))
    he = calibrate_heston(S0=100,act_date=DATE,df=train,bounds=bounds,cfg=cfg,verbose=False)
    scfg = SABRConfig(**settings,fixed_beta=1.,weights_setup='PerTenor')
    ts,sabr,logs = calibrate_sliced_sabr(data,100.,scfg,return_results=True)
    quotes = PreparedQuotes(T=data['To expiry'],K=data.Strike,S0=np.full(len(data),100.),
        r=data['Risk Free'],q=data['Impl (Yld)'],option_type=data['Option type'],
        market_price=data['Market price'],market_iv=data.IV,F=data.ImplFwd)
    rcfg = CalibrationConfig(seed=137,de_popsize=3,de_maxiter=3,lbfgsb_maxiter=150,
        bounds=((.1,.49),(.3,5.),(.01,.15),(.05,.75),(.01,.15),(-.9,.05)))
    rough = RoughHestonPricer('pade',PadeConfig(4),SinhConfig(spacing=.05,nodes=126))
    rh = calibrate(quotes,rough,rcfg)
    if not rh.final_repricing.passed:
        raise ArithmeticError(rh.final_repricing)
    out = dict(generator=MIXTURE, heston=status(he),sabr=[status(r) for r in logs],
        rough=dict(params=asdict(rh.params),de=asdict(rh.de),local=asdict(rh.lbfgsb),
                   loss=rh.final_loss,failures=[asdict(f) for f in rh.failures]))
    for i,t in enumerate(ts):
        mask = full['To expiry']==t
        sl = full[mask]
        k = sl.Strike.to_numpy()
        types = sl['Option type'].to_numpy()
        common = dict(T=t,K=k,option_params=MARKET,option_type=types)
        full.loc[mask,'Heston'] = implied(HestonPricer('sinh').vanilla_price(
            **common,heston_params=he['params']),t,k,types)
        full.loc[mask,'SABR'] = sabr_iv(t,k,sl.ImplFwd,SABRParams(*sabr[i]))
        for name,pricer in [('Rough',rough),('Adams',RoughHestonPricer('adams',
                AdamsConfig(2400),SinhConfig(spacing=.025,nodes=260 if t<.3 else 224)))]:
            full.loc[mask,name] = implied(pricer.vanilla_price(**common,
                rough_heston_params=rh.params),t,k,types)
    models = ['IV','Heston','SABR','Rough','Adams']
    if not np.isfinite(full[models].to_numpy()).all():
        raise ArithmeticError('incomplete IV panel')
    out['errors'] = {}
    for name in models:
        vols = full[name].to_numpy().reshape(len(ts),len(M))
        # Common normalized strikes under deterministic carry.
        calls = black.price(vols,ts[:,None],M,F=1.,r=0.)
        if (np.diff(calls,axis=0).min() < -1e-8 or np.diff(calls,axis=1).max()>1e-8 or
                np.diff(calls,2,axis=1).min() < -1e-8 or (np.diff(calls)/np.diff(M)).min() < -1-1e-8):
            raise ArithmeticError(f'{name} static arbitrage on evaluation grid')
        out['errors'][name] = {}
        for tag,sel in [('fit',full.fit),('holdout',~full.fit)]:
            e = 1e4*(full.loc[sel,name]-full.loc[sel,'IV']).to_numpy()
            out['errors'][name][tag] = dict(n=len(e),rmse=float(np.sqrt(np.mean(e*e))),
                                             max_abs=float(max(abs(e))))
    print(out['errors'])
    full[['To expiry','Moneyness','fit']+models].to_csv(ROOT/'surface.csv',index=False)
    (ROOT/'calibration.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

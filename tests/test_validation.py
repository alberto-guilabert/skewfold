"""Independent references, literature checks and cross-model regression tests."""
from dataclasses import replace
from math import exp, log, sqrt
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.special import ndtr
from research.audit_heston import CASES, reference
from research.published import lewis_reference, notebook
from skewfold.heston import HestonPricer, heston_cf
from skewfold.heston.calibrator import calibrate_heston, HestonCalibrationConfig
from skewfold.heston.calibrator.refine_data import refine_data
from skewfold.rough_heston import (RoughHestonParams, RoughHestonPricer, PadeConfig,
                                  AdamsConfig, SinhConfig, conformal_bootstrap)
from skewfold.rough_heston.pricer import RefinementConfig, FourierRefinementConfig
from skewfold.sabr import SABRParams, sabr_iv, sabr_price, calibrate_sliced_sabr, CalibrationConfig
from skewfold.utils import black
from skewfold.utils.diagnostics import price_bounds, put_call_parity, strike_convexity, strike_monotonicity

P = RoughHestonParams(.2,1.5,.04,.4,.04,-.7)
HP = dict(kappa=1.5,theta=.04,sigma=.4,v0=.04,rho=-.7)


@pytest.mark.parametrize('case',CASES)
def test_heston_vs_adaptive_lewis_and_ode(case):
    name,t,v,k,theta,s,rho = case
    p = dict(v0=v,kappa=k,theta=theta,sigma=s,rho=rho)
    strikes = np.array([70.,85.,95.,100.,105.,115.,130.])
    ref = reference(t,strikes,p)
    for method in ['laguerre','sinh']:
        x = HestonPricer(method).vanilla_price(T=t,K=strikes,option_params=(100,0,0),heston_params=p)
        budget = 2e-6 if name=='positive' and method=='laguerre' else 1e-9
        np.testing.assert_allclose(x,ref,atol=budget,rtol=0)
        if name=='short':
            assert 2.9e-8<x[4]<3.1e-8
    for u in [1,3-.5j,1-1j]:
        def ode(time,y):
            d = y[0]
            return [-.5*u*(u+1j)+(1j*rho*s*u-k)*d+.5*s*s*d*d,k*theta*d]
        sol = solve_ivp(ode,(0,t),[0j,0j],method='DOP853',rtol=1e-12,atol=1e-14)
        assert sol.success
        assert abs(heston_cf(u,t,p)-np.exp(sol.y[1,-1]+v*sol.y[0,-1]))<1e-10
    np.testing.assert_array_equal(heston_cf([0,-1j],t,p),[1.,1.])


@pytest.mark.parametrize('method',['laguerre','sinh'])
def test_heston_market_contract(method):
    pr = HestonPricer(method)
    k = np.array([75.,86.,95.,103.,110.,120.,131.])
    args = dict(T=.5,K=k,option_params=(80.,-.01,.02),F=103.)
    c,p = [pr.vanilla_price(**args,heston_params=HP,option_type=s) for s in ('call','put')]
    assert put_call_parity(c,p,**args).passed and price_bounds(c,**args).passed
    assert strike_convexity(k,c).passed and strike_monotonicity(k,c).passed
    for sigma in [0.,1e-9]:
        x = pr.vanilla_price(**args,heston_params=dict(HP,sigma=sigma))
        np.testing.assert_allclose(x,black.price(.2,.5,k,F=103.,r=-.01),atol=1e-7,rtol=0)
    with pytest.raises(ValueError):
        pr.vanilla_price(**args,heston_params=HP,option_type='bad')
    with pytest.raises(ValueError):
        HestonPricer('unknown')


@pytest.mark.parametrize('beta',[0.,.5,1.])
@pytest.mark.parametrize('rho',[-.95,.2,.95])
def test_sabr_against_hagan_integral(beta,rho):
    f = 100.
    a = .2*f**(1-beta)
    params = SABRParams(a,beta,rho,.5)
    strikes = np.array([80.,99.99999999,100.,100.00000001,110.])
    times = np.linspace(.25,.75,len(strikes))
    ref = []
    for t,k in zip(times,strikes):
        m = log(f/k)
        b = (1-beta)
        v = a/(f*k)**(b/2)
        z = .5*m/v
        ratio = 1/quad(lambda x:1/sqrt(1-2*rho*z*x+z*z*x*x),0,1,epsabs=1e-13)[0]
        vol = v*ratio/(1+b*b*m*m/24+(b*m)**4/1920)*(
            1+t*((b*v)**2/24+.125*rho*beta*v+(2-3*rho**2)/96))
        ref.append(vol)
        w = vol*sqrt(t)
        d = m/w+w/2
        expected = exp(-.02*t)*(f*ndtr(d)-k*ndtr(d-w))
        assert abs(sabr_price(t,k,f,.02,params)-expected)<1e-10
    np.testing.assert_allclose(sabr_iv(times,strikes,f,params),ref,atol=2e-13,rtol=0)
    np.testing.assert_allclose(sabr_iv(times,strikes,f,SABRParams(.2,1.,rho,0)),.2)
    with pytest.raises(FloatingPointError):
        sabr_iv(2.,100.,100.,SABRParams(.2,1.,-.99,10.))


def test_gatheral_notebooks():
    out = notebook()
    np.testing.assert_allclose(out['samples']['0.200001'],[-2.520564,1.086576,-.5154257,.3000039],
                               atol=5e-7,rtol=0)
    np.testing.assert_allclose(out['samples']['0.49999999'],[-2.731378,1.277413,-.0758689,.1287422],
                               atol=5e-7,rtol=0)
    np.testing.assert_allclose(list(out['max_rhs_errors'].values()),[
        [.1106496635,.0506409714],[.0214226955,.0111600089],[.0035125677,.0015407245],
        [.0004772788,.0009104491],[.0009795409,.0009191880]],rtol=0,atol=1e-9)


def test_rough_independent_and_limit():
    k = np.linspace(.8,1.2,5)
    args = dict(T=.5,K=k,option_params=(1.,0.,0.),option_type=np.where(k<1,'put','call'))
    r = lewis_reference(k,.5,P,1600,150,64)
    pr = RoughHestonPricer('adams',AdamsConfig(1600))
    assert max(abs(pr.vanilla_price(**args,rough_heston_params=P)-r))<5e-7
    for order,budget in zip(range(2,7),[.0006,.0001,.00002,.00002,.00004]):
        prices = RoughHestonPricer('pade',PadeConfig(order)).vanilla_price(**args,rough_heston_params=P)
        assert max(abs(prices-r))<budget
    target = HestonPricer('sinh').vanilla_price(**args,heston_params=HP)
    gaps = [max(abs(pr.vanilla_price(**args,rough_heston_params=replace(P,H=h))-target))
            for h in [.4,.49,.499,.5]]
    assert gaps[0]>gaps[1]>gaps[2]>gaps[3] and gaps[-1]<2e-9


@pytest.mark.parametrize('method',['adams','pade'])
def test_conformal_refinement(method):
    pr = RoughHestonPricer(method,AdamsConfig(400) if method=='adams' else PadeConfig(),
                           SinhConfig(spacing=.05,nodes=110))
    args = dict(T=.5,K=[90.,100.,110.],option_params=(100,0,0),rough_heston_params=P)
    cfg = RefinementConfig(atol=3e-6,rtol=1e-6,fourier=FourierRefinementConfig(truncation_increment=15))
    result = conformal_bootstrap(pr,config=cfg,angles=(0,.1),**args)
    assert result.converged and len(result.history)==2
    with pytest.raises(ValueError):
        conformal_bootstrap(pr,angles=(.1,.1),**args)
    cap = replace(cfg,fourier=FourierRefinementConfig(max_nodes=50))
    assert not conformal_bootstrap(pr,config=cap,**args).converged


def test_calibration_forward_date_weighting_and_seed():
    df = pd.DataFrame({'Exp Date':['2026-01-01']*7,'ImplFwd':110.,'Risk Free':.03,
        'Impl (Yld)':.01,'Moneyness':np.linspace(.88,1.12,7),'IV':.2})
    data = refine_data(100.,'2025-01-01',df)
    assert (data.ImplFwd==110.).all() and (data['To expiry']==1.).all()
    assert 'Strike' not in df
    cfg = HestonCalibrationConfig(pricer_method='sinh',vega=False,de_popsize=1,de_maxiter=0,lbfgs_maxiter=1)
    x = np.array([.04,1.5,.04,0.,-.7])
    bounds = dict(v0=(.03,.06),kappa=(1.,2.),theta=(.02,.08),sigma=(0.,.2),rho=(-.8,-.3))
    fit = calibrate_heston(S0=100.,act_date='2025-01-01',df=df,cfg=cfg,bounds=bounds,x0=x,verbose=False)
    assert fit['loss_opt']<1e-20 and fit['parity']['ok']
    with pytest.raises(ValueError):
        refine_data(100,'2025-01-01',df.assign(IV=np.nan))
    cfg = CalibrationConfig(fixed_beta=1.,de_popsize=1,de_maxiter=1,lbfgs_maxiter=100)
    _,params = calibrate_sliced_sabr(data,100,cfg)
    assert params[0,1]==1
    assert max(abs(sabr_iv(1.,data.Strike,110.,SABRParams(*params[0]))-.2))<1e-4

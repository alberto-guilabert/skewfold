"""Prepare decimal volatility quotes with calendar-day expiries and authoritative forwards."""
import numpy as np
import pandas as pd

from skewfold.utils import black


def refine_data(S0,act_date,df,mn_low=.5,mn_high=1.5,trading_days=365,
                vega=True,market_quote="otm"):
    """trading_days is the calendar-day denominator retained for API compatibility."""
    if (not np.isfinite([S0,trading_days,mn_low,mn_high]).all() or S0<=0
            or trading_days<=0 or not 0<=mn_low<=mn_high):
        raise ValueError("invalid spot, year basis or liquidity band")
    if market_quote not in ('call','put','otm'):
        raise ValueError('unknown market_quote')
    out = df.copy()
    out['Exp Date'] = pd.to_datetime(out['Exp Date'])
    out['To expiry'] = (out['Exp Date']-pd.Timestamp(act_date)).dt.days/trading_days
    t,r,q,m,iv = (out[name].to_numpy(float) for name in
                  ['To expiry','Risk Free','Impl (Yld)','Moneyness','IV'])
    if (not np.isfinite([t,r,q,m,iv]).all() or (t<=0).any() or (m<=0).any() or (iv<=0).any()):
        raise ValueError('invalid quotes or expiry')
    out['CalcFwd'] = S0*np.exp((r-q)*t)
    if 'ImplFwd' not in out:
        out['ImplFwd'] = out['CalcFwd']
    f = out['ImplFwd'].to_numpy(float)
    if 'Strike' in out and not np.allclose(out['Strike'],f*m,rtol=1e-10,atol=0):
        raise ValueError('strike inconsistent with forward moneyness')
    out['Strike'] = f*m
    args = dict(iv=iv,T=t,K=f*m,F=f,r=r)
    for side in ('call','put'):
        out[f'Market {side} price'] = black.price(**args,option_type=side)
    if vega:
        out['Vega'] = black.vega(**args)
    out['Option type'] = np.where(m>=1.,'call','put') if market_quote=='otm' else market_quote
    out['Market price'] = np.where(out['Option type']=='call',out['Market call price'],out['Market put price'])
    selected = out.loc[(m>=mn_low)&(m<=mn_high)].reset_index(drop=True)
    if selected.empty:
        raise ValueError('no observations in liquidity band')
    selected.attrs['outside_band'] = len(out)-len(selected)
    return selected

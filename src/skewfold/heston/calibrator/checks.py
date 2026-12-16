"""Post-fit checks using the exact same discounting as the objective."""
import numpy as np
from skewfold.utils import black
from .loss import model_prices


def check_put_call_parity(*,df,pricer,S0,heston_params,tol_abs=1e-10):
    call,put = (model_prices(df,pricer,S0,heston_params,s) for s in ('call','put'))
    t,r,q,k = (df[name].to_numpy() for name in ['To expiry','Risk Free','Impl (Yld)','Strike'])
    f = df['ImplFwd'].to_numpy() if 'ImplFwd' in df else S0*np.exp((r-q)*t)
    diff = call-put-np.exp(-r*t)*(f-k)
    return dict(ok=bool(max(abs(diff))<=tol_abs),max_abs=float(max(abs(diff))),
                mean=float(diff.mean()),std=float(diff.std()))


def add_model_columns(*,df,pricer,bs=None,S0,heston_params,
                      price_col="Heston price",iv_col="Heston IV"):
    out = df.copy()
    out[price_col] = model_prices(df,pricer,S0,heston_params)
    out[iv_col] = [black.iv_solver(row[price_col],row['To expiry'],row['Strike'],
        F=row['ImplFwd'],r=row['Risk Free'],option_type=row['Option type'])
        for row in out.to_dict('records')]
    return out

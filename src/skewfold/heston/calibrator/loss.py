from dataclasses import dataclass
import numpy as np

from skewfold.utils.params import vec_to_params
from skewfold.utils.diagnostics import price_bounds


@dataclass(frozen=True, slots=True)
class LossConfig:
    param_keys: tuple = ("v0","kappa","theta","sigma","rho")
    vega_floor: float = 1e-12
    vega: bool = True


def model_prices(df,pricer,S0,heston_params,side=None):
    """Preserve individual forwards, rates, yields and original row order."""
    model = np.empty(len(df))
    keys = ['To expiry','Risk Free','Impl (Yld)']
    if 'ImplFwd' in df:
        keys.append('ImplFwd')
    if not np.isfinite(df[keys].to_numpy(float)).all():
        raise ValueError("nonfinite market inputs")
    types = df['Option type'].to_numpy() if side is None else np.full(len(df),side)
    strikes = df['Strike'].to_numpy(float)
    for key,idx in df.groupby(keys,sort=False).indices.items():
        t,r,q = key[:3]
        inputs = dict(T=t,K=strikes[idx],option_params=(S0,r,q),
                      F=key[3] if len(key)>3 else None,option_type=types[idx])
        model[idx] = pricer.vanilla_price(**inputs,heston_params=heston_params)
        if not price_bounds(model[idx],**inputs).passed:
            raise FloatingPointError(f'Heston price outside financial bounds at T={t}')
    return model


def loss_function(x,*,pricer,S0,df,cfg=LossConfig()):
    prices = model_prices(df,pricer,S0,vec_to_params(x,cfg.param_keys))
    scale = 1.
    if cfg.vega:
        vega = df['Vega'].to_numpy(float)
        if (not np.isfinite(vega).all() or (vega<0).any()
                or not np.isfinite(cfg.vega_floor) or cfg.vega_floor<=0):
            raise ValueError('invalid vega normalization')
        scale = np.maximum(vega,cfg.vega_floor)
    return float(np.mean(((prices-df['Market price'].to_numpy())/scale)**2))

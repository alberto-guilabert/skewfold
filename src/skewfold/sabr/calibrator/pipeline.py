"""Sequential SABR smile fits. Inputs are validated, decimal forward IV quotes."""
from dataclasses import dataclass
import warnings
import numpy as np

from skewfold.utils.optimization import bounded_fit
from ..pricer.hagan import SABRParams, sabr_iv, sabr_price


@dataclass(frozen=True)
class CalibrationConfig:
    weights_setup: str = 'Vegas'
    fixed_beta: float | None = None
    lam_smooth: float = 0.
    lambda_atm_override: float = 0.
    de_popsize: int = 10
    de_maxiter: int = 100
    de_tol: float = 1e-12
    de_atol: float = 1e-9
    de_mutation: tuple = (.3,.8)
    de_recombination: float = .9
    de_seed: int = 7
    lbfgs_maxiter: int = 100
    lbfgs_ftol: float = 1e-14

    def __post_init__(self):
        if self.fixed_beta is not None and not 0 <= self.fixed_beta <= 1:
            raise ValueError('beta outside [0,1]')
        for x in (self.lam_smooth,self.lambda_atm_override):
            if not np.isfinite(x) or x < 0:
                raise ValueError('penalties must be nonnegative and finite')


def get_slice_weights(aux_df, weights_setup):
    distance = abs(aux_df['Strike'].to_numpy()/aux_df['ImplFwd'].to_numpy()-1)
    if weights_setup=='PerTenor':
        w = np.ones(len(aux_df))
    elif weights_setup=='ATMTriang':
        w = 1-distance
    elif weights_setup=='ATMExp':
        w = np.exp(-5*distance)
    elif weights_setup in ('Vegas','ExpVegas'):
        w = aux_df['Vega'].to_numpy(float)
        if weights_setup=='ExpVegas':
            w = w*np.exp(-2*distance**2)
    else:
        raise ValueError('unknown SABR weights')
    if np.any(w<=0) or not np.isfinite(w).all():
        raise ValueError('expected positive finite weights for every observation')
    return w


def initial_sabr_guess(df,S0=None,beta=.9):
    row = df.iloc[np.argmin(abs(df['Strike']/df['ImplFwd']-1))]
    return np.array([row['IV']*row['ImplFwd']**(1-beta),beta,-.3,.3])


def sabr_bounds():
    return [(1e-6,5.),(0.,1.),(-.99,.99),(0.,10.)]


def loss_sabr_slice(sabr_args,aux_df,weights,*,prev_params=None,lam_smooth=0.,lambda_atm_override=0.):
    f,t = aux_df['ImplFwd'].to_numpy(float),aux_df['To expiry'].to_numpy(float)
    k,obs = aux_df['Strike'].to_numpy(float),aux_df['IV'].to_numpy(float)
    if (not len(k) or not np.all(f==f[0]) or not np.all(t==t[0]) or t[0]<=0
            or not np.isfinite(obs).all() or np.any(obs<=0)):
        raise ValueError('each slice requires one positive time, one forward and positive finite IVs')
    err = sabr_iv(t,k,f,SABRParams(*sabr_args))-obs
    weights = np.asarray(weights,float)
    if weights.shape!=err.shape or not np.isfinite(weights).all() or np.any(weights<=0):
        raise ValueError('invalid slice weights')
    loss = np.average(err**2,weights=weights)
    if lambda_atm_override:
        loss += lambda_atm_override*err[np.argmin(abs(k-f))]**2
    if prev_params is not None:
        loss += lam_smooth*np.sum((sabr_args-prev_params)**2)
    return float(loss)


def calibrate_slice(aux_df, *, x0, bounds, cfg, prev_params=None, return_result=False):
    weights = get_slice_weights(aux_df,cfg.weights_setup)
    bounds = list(bounds)
    if cfg.fixed_beta is not None:
        bounds[1] = (cfg.fixed_beta,cfg.fixed_beta)
    for corner in zip(*bounds):
        SABRParams(*corner)
    def loss(x):
        return loss_sabr_slice(x,aux_df,weights,prev_params=prev_params,
            lam_smooth=cfg.lam_smooth,lambda_atm_override=cfg.lambda_atm_override)
    result = bounded_fit(loss,bounds,x0,cfg)
    if return_result:
        return result
    if result['failures'] or not result['local'].success:
        warnings.warn(f"{len(result['failures'])} invalid evaluations. {result['local'].message}",RuntimeWarning)
    return result['x_opt'],result['loss_opt']


def calibrate_sliced_sabr(df,S0,cfg=CalibrationConfig(),*,return_results=False):
    if df.empty or not np.isfinite(df['To expiry']).all():
        raise ValueError('empty or invalid time grid')
    ts = np.sort(df['To expiry'].unique())
    previous = None
    results = []
    for t in ts:
        sl = df[df['To expiry']==t]
        beta = .9 if cfg.fixed_beta is None else cfg.fixed_beta
        bounds = sabr_bounds()
        seed = initial_sabr_guess(sl,S0,beta) if previous is None else previous
        if cfg.fixed_beta is not None:
            bounds[0] = (1e-6, max(5.,3*initial_sabr_guess(sl,S0,beta)[0],2*seed[0]))
        result = calibrate_slice(sl,x0=seed,bounds=bounds,cfg=cfg,
                                 prev_params=previous,return_result=True)
        previous = result['x_opt']
        results.append(result)
        if not return_results and (result['failures'] or not result['local'].success):
            warnings.warn(f"T={t}: {len(result['failures'])} invalid evaluations. {result['local'].message}",RuntimeWarning)
    fitted = np.array([res['x_opt'] for res in results])
    return (ts,fitted,results) if return_results else (ts,fitted)


def build_param_dict(to_exp,params):
    return dict(zip(to_exp,params,strict=True))


def add_model_columns(df,sabr_params_by_T):
    out = df.copy()
    for t,group in df.groupby('To expiry'):
        params = SABRParams(*sabr_params_by_T[t])
        k,f = group['Strike'].to_numpy(),group['ImplFwd'].to_numpy()
        label = 'Option type' if 'Option type' in df else 'calc type'
        out.loc[group.index,'Model IV'] = sabr_iv(t,k,f,params)
        out.loc[group.index,'Model price'] = sabr_price(t,k,f,group['Risk Free'],params,group[label])
    return out

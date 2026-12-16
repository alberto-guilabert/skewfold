"""Hagan et al. (2002), equations 2.17–2.18, lognormal implied volatility."""
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np
from skewfold.utils import black


@dataclass(frozen=True)
class SABRParams:
    alpha: float
    beta: float
    rho: float
    nu: float

    def __post_init__(self):
        self.validate()

    def validate(self):
        if not np.isfinite([self.alpha,self.beta,self.rho,self.nu]).all():
            raise ValueError('SABR parameters must be finite')
        if self.alpha <= 0 or self.nu < 0 or not 0 <= self.beta <= 1 or abs(self.rho) >= 1:
            raise ValueError('require alpha>0, nu>=0, 0<=beta<=1, |rho|<1')


def sabr_iv(T, K, F, params, atm_eps=1e-12):
    """Broadcast T,K,F. Use a dimensionless small-z expansion, including ATM."""
    if isinstance(params, Mapping):
        params = SABRParams(**params)
    if not isinstance(params, SABRParams):
        raise TypeError('expected SABRParams or mapping')
    if not np.isfinite(atm_eps) or not 0 <= atm_eps <= 1e-3:
        raise ValueError("invalid small-z threshold")
    alpha,beta,rho,nu = params.alpha,params.beta,params.rho,params.nu
    T,K,F = np.broadcast_arrays(*[np.asarray(x,float) for x in (T,K,F)])
    if not np.isfinite([T,K,F]).all() or np.any(T<0) or np.any(K<=0) or np.any(F<=0):
        raise ValueError('require finite T>=0, K,F>0')
    with np.errstate(invalid='raise',divide='raise',over='raise'):
        log_fk = np.log(F)-np.log(K)
        power = 1-beta
        v = alpha*np.exp(-.5*power*(np.log(F)+np.log(K)))
        z = nu*log_fk/v
        # x(z) = integral_0^z ds / sqrt((s-rho)^2 + 1-rho^2).
        s = np.sqrt((1-rho)*(1+rho))
        x = np.arcsinh((z-rho)/s)+np.arcsinh(rho/s)
        expansion = 1-.5*rho*z+(2-3*rho**2)*z*z/12
        ratio = np.divide(z,x,out=np.array(expansion),where=abs(z)>max(atm_eps,1e-5))
        m2 = (power*log_fk)**2
        correction = (power*v)**2/24 + rho*beta*nu*v/4 + (2-3*rho**2)*nu**2/24
        vol = v*ratio*(1+T*correction)/(1+m2/24+m2**2/1920)
    if not np.isfinite(vol).all() or np.any(vol<=0):
        raise FloatingPointError('Hagan expansion produced invalid implied volatility')
    return vol


def sabr_price(T,K,F,r,params,option_type='call'):
    return black.price(sabr_iv(T,K,F,params),T,K,F=F,r=r,option_type=option_type)


class SABRPricer:
    def vanilla_price(self, *, T, K, option_params, sabr_params, option_type='call', F=None):
        s,r,q = option_params
        return sabr_price(T,K,s*np.exp((r-q)*T) if F is None else F,r,sabr_params,option_type)

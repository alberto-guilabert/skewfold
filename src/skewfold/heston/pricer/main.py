from __future__ import annotations

from typing import Literal, Mapping, Any
import numpy as np
from numpy.typing import NDArray

from skewfold.heston.pricer.laguerre.price import vanilla_price as price_laguerre
from skewfold.heston.pricer.sinh.price import vanilla_price as price_sinh

Method = Literal["laguerre", "sinh"]


class HestonPricer:
    def __init__(self, method: Method = "laguerre") -> None:
        self.set_method(method)

        # defaults
        self.N: int = 185          # laguerre
        self.eps: float = 1e-12    # sinh
        self.safety: float = 0.95  # sinh

    def config(self, **kwargs: Any) -> "HestonPricer":
        """
        Configure pricer depending on selected method.
        - laguerre: N (int)
        - sinh: eps (float), safety (float)
        """
        if self.method == "laguerre":
            allowed = {"N"}
            extra = set(kwargs) - allowed
            if extra:
                raise TypeError(f"laguerre config does not accept: {sorted(extra)}")
            if "N" in kwargs:
                from .laguerre.price import laggauss_cached
                laggauss_cached(kwargs["N"])
                self.N = int(kwargs["N"])

        else:  # "sinh"
            allowed = {"eps", "safety"}
            extra = set(kwargs) - allowed
            if extra:
                raise TypeError(f"sinh config does not accept: {sorted(extra)}")
            if "eps" in kwargs:
                self.eps = float(kwargs["eps"])
            if "safety" in kwargs:
                self.safety = float(kwargs["safety"])

        return self

    def set_method(self, method: Method) -> "HestonPricer":
        if method not in ("laguerre", "sinh"):
            raise ValueError("unknown Heston method")
        self.method = method
        self._engine = price_laguerre if method == "laguerre" else price_sinh
        return self

    def vanilla_price(
        self,
        *,
        T: float,
        K: NDArray[np.float64],
        option_params: tuple[float, float, float],   # (S0, r, q)
        heston_params: Mapping[str, float],
        option_type="call",
        F=None,
    ):
        config = dict(N=self.N) if self.method == "laguerre" else dict(eps=self.eps, safety=self.safety)
        return self._engine(T, K, option_params, heston_params, option_type, F=F, **config)

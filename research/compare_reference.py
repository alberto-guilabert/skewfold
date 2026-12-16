"""Optional local source comparison. Only copy Python CF files into a disposable directory."""
import importlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from skewfold.rough_heston import RoughHestonParams, rough_heston_cf_adams
from skewfold.rough_heston.characteristic_function.pade import _checked_coefficients, _evaluate


def compare(source):
    params = dict(H=.2,kappa=1.5,theta=.04,sigma=.4,v0=.04,rho=-.7)
    p = RoughHestonParams(**params)
    t = np.linspace(0,1,51)
    u = np.array([.1,1.,3.,10.,1-.5j,3-.5j])
    with TemporaryDirectory() as tmp:
        for file in (source/'char_fun').rglob('*.py'):
            target = Path(tmp)/file.relative_to(source)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(file,target)
        sys.path.insert(0,tmp)
        try:
            from char_fun.Adams.charfun_fast import AdamsBL
            original = AdamsBL(u,.5,params.copy(),M=400)
            result = {'adams_cf':float(max(abs(original-rough_heston_cf_adams(u,.5,p,time_steps=400))))}
            for n in range(2,7):
                legacy = getattr(importlib.import_module(f'char_fun.Pade.h.h{n}{n}'), f'hp{n}{n}')
                actual = _evaluate(t,u,1.,p,n,*_checked_coefficients(u,1.,p,n)).T
                if n==6:
                    from char_fun.Pade.h import aux_h66 as aux
                    from unittest.mock import patch
                    with patch.object(aux,"aux_den",wraps=aux.aux_den) as wrapped:
                        old = legacy(t,u,params.copy())
                    b,g = wrapped.call_args.args
                    den = aux.aux_den(b,g)
                    old_q = np.vstack([np.ones_like(u)]+[
                        getattr(aux,f"aux_q{j}")(b,g,den).ravel() for j in range(1,7)])
                    _, new_q = _checked_coefficients(u,1.,p,6)
                    for label, q in [("original",old_q),("current",new_q)]:
                        residuals = []
                        for i in range(1,7):
                            terms = [q[j]*b[i-j-1] for j in range(i)]
                            terms += [-q[j]*g[j-i] for j in range(i,7)]
                            residuals.append(float(np.max(abs(sum(terms))/sum(map(abs,terms)))))
                        result[label+"_scaled_matching_errors"] = residuals
                else:
                    old = legacy(t,u,params.copy())
                result[f'pade_path_{n}'] = float(np.max(abs(actual-old)))
        finally:
            sys.path.remove(tmp)
    return result


if __name__ == '__main__':
    print(json.dumps(compare(Path(sys.argv[1])),indent=2,allow_nan=False))

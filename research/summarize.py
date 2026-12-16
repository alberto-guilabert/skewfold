"""Check the full recovery grid and aggregate all seed results without filtering."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from research.recovery import GRID, NOISE, ROOT, SEEDS, TRUTHS
from skewfold.rough_heston import PARAMETER_ORDER


def main():
    data = json.loads((ROOT/'recovery.json').read_text())
    expected = {(h,n,s) for h in TRUTHS for n in NOISE for s in SEEDS}
    if len(data)!=len(expected) or {(r['H'],r['noise_bp'],r['seed']) for r in data}!=expected:
        raise RuntimeError('incomplete recovery run')
    profiles = [r['profile'] for r in data if r['seed']==SEEDS[0]]
    if any([v['params'][0] for v in profile]!=GRID for profile in profiles):
        raise RuntimeError('incomplete fixed-H profile')
    fits = [r['free'] for r in data]+[v for profile in profiles for v in profile]
    print('Endpoints',len(fits),'nonconverged',sum(not f['success'] for f in fits),
          'invalid evaluations',sum(len(f['failures']) for f in fits))
    panels = json.loads((ROOT/'panels.json').read_text())
    rows = []
    for panel in panels:
        truth = panel['truth']
        for noise in NOISE:
            free = [r['free'] for r in data if r['H']==truth[0] and r['noise_bp']==noise]
            x = np.array([f['params'] for f in free])
            errors = np.sqrt(np.mean((x-truth)**2,axis=0))
            rows.append(dict(H=truth[0],noise_bp=noise,H_min=x[:,0].min(),H_max=x[:,0].max(),
                H_mean=x[:,0].mean(),successful=sum(f['success'] for f in free),
                median_adams_iv_rmse_bp=np.median([f['adams_iv_rmse_bp'] for f in free]),
                **{k+'_rmse':v for k,v in zip(PARAMETER_ORDER,errors,strict=True)}))
    result = pd.DataFrame(rows)
    if not np.isfinite(result.to_numpy()).all():
        raise ArithmeticError('nonfinite recovery summary')
    result.to_csv(ROOT/'recovery_summary.csv',index=False)
    print(result.iloc[:,:8].round(6).to_string(index=False))


if __name__=='__main__':
    main()

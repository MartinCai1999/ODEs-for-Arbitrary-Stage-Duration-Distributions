from pathlib import Path
import numpy as np
from scipy.special import gammaln,logsumexp
import json,csv
root=Path(__file__).resolve().parent
rows=[]
for name in ['lognormal','weibull','normal_mixture','normal_lognormal']:
    x=np.loadtxt(root/(name+'.csv'),skiprows=1)
    runs=json.loads((root/(name+'.json')).read_text())
    # exclude any extra iterations awarded to a winning start.
    initial=[a for a in runs if a['stage']=='initial']
    assert len(x)==10000 and len(initial)==36
    grid=[3,5,10,20,50,100]
    scores=np.zeros((6,6))
    for a in initial:
        f=a['fit']
        L=f['L']
        k=np.arange(1,L+1)
        w=np.array(f['weights'])
        r=f['rate']
        # Re-evaluate the observed likelihood independently of the EM routine.
        with np.errstate(divide='ignore'):
            terms=np.log(w)+k*np.log(r)+(k-1)*np.log(x[:,None])-gammaln(k)
        ll=(logsumexp(terms,axis=1)-r*x).sum()
        bic=L*np.log(len(x))-2*ll
        assert abs(ll-f['loglik'])<1e-6 and abs(bic-f['BIC'])<1e-5
        scores[grid.index(L),a['start']-1]=bic
    best=scores.min()
    for j in range(6):
        # Select L with a single start and with that start omitted.
        single=scores[:,j]
        rest=np.delete(scores,j,axis=1)
        rows.append([name,j+1,grid[single.argmin()],single.min()-best,grid[rest.min(axis=1).argmin()],rest.min()-best])
    print(name,grid[scores.min(axis=1).argmin()],np.round(scores.min(axis=0)-best,5),[grid[i] for i in scores.argmin(axis=0)],max(a[-1] for a in rows[-6:]),sum(a['fit']['converged'] for a in initial))
with (root/'comparison.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['sample','start','single_L','single_delta_BIC','omit_L','omit_delta_BIC'])
    writer.writerows(rows)

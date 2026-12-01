"""Validated loading and statistics for independent antithetic pairs."""
from pathlib import Path
import hashlib
import numpy as np


def load_runs(tags, directory=None):
    if directory is None:
        import os
        directory = Path(os.environ.get("HETDIELECTRIC_DATA", Path(__file__).resolve().parents[1] / "data"))
    names=tags.split('+') if isinstance(tags,str) else list(tags)
    if len(set(names))!=len(names):
        raise ValueError('A run cannot be counted more than once')
    records=[]; fingerprints=set()
    for name in names:
        path=directory/f'source_real_{name}.npz'
        with np.load(path,allow_pickle=False) as data:
            rec={k:data[k] for k in data.files}
        n=int(rec['nreal']); ws=rec['ws']
        if n<2: raise ValueError('At least two independent pairs are required')
        keys=[f'X1{ro}_{w}' for ro in ('phi','U') for w in ws]
        for key in keys+[f'X{ro}_{w}' for ro in ('phi','U') for w in ws]:
            if rec[key].shape!=(2*n,) or not np.isfinite(rec[key]).all():
                raise ValueError(f'Invalid sample count or value in {path}: {key}')
        # Repeated input or repeated recorded samples are not independent data.
        for pair in range(n):
            raw=np.array([rec[k][2*pair:2*pair+2] for k in keys],dtype='<f8').tobytes()
            digest=hashlib.sha256(raw).hexdigest()
            if digest in fingerprints: raise ValueError('Duplicate recorded realization pair')
            fingerprints.add(digest)
        if records:
            old=records[0]
            invariant=['N','h','xi','L','sigma','spectrum','Qcut','ws']
            invariant += [k for k in old if k.startswith(('X0phi_','X0U_','X2phi_','X2U_','Var1'))]
            for key in invariant:
                if key not in rec or not np.array_equal(old[key],rec[key]):
                    raise ValueError(f'Incompatible runs: {key}')
        records.append(rec)
    out=dict(records[0]); out['nreal']=sum(int(r['nreal']) for r in records)
    for key in out:
        if key.startswith(('Xphi_','XU_','X1phi_','X1U_')) or key=='cg_iters':
            out[key]=np.concatenate([r[key] for r in records])
    out['cg_nfail']=sum(int(r['cg_nfail']) for r in records)
    return out


def pair_summary(x):
    """Population variance estimator with independence at the pair level.

    For X+=E+O and X-=E-O, Var(X)=Var(E)+E[O^2]. This
    avoids treating the correlated pair members as independent samples.
    Leave-one-pair jackknife errors are centered on their jackknife mean.
    """
    blocks=np.asarray(x,float).reshape(-1,2)
    n=len(blocks)
    if n<3 or not np.isfinite(blocks).all(): raise ValueError('Need >=3 finite pairs')
    even=blocks.mean(axis=1); odd=(blocks[:,0]-blocks[:,1])/2
    se=even.sum(); se2=np.dot(even,even); so2=np.dot(odd,odd)
    mean=se/n; ve=even.var(ddof=1); variance=ve+so2/n
    loo_mean=(se-even)/(n-1)
    loo_ve=((se2-even*even)-(se-even)**2/(n-1))/(n-2)
    loo_v=loo_ve+(so2-odd*odd)/(n-1)
    # Roundoff can make a zero true even variance slightly negative.
    loo_ve=np.maximum(loo_ve,0.)
    ratio=abs(mean)/np.sqrt(variance)
    loo_ratio=abs(loo_mean)/np.sqrt(loo_v)
    def error(values):
        return float(np.sqrt((n-1)/n*np.sum((values-values.mean())**2)))
    return dict(mean=float(mean),mean_SE=error(loo_mean),variance=float(variance),
                variance_SE=error(loo_v),even_variance=float(ve),
                ratio=float(ratio),ratio_SE=error(loo_ratio),pairs=n)


def angular_J(x):
    """Stable angular factor including its removable x=0 and x=1 limits."""
    x=np.asarray(x,float); out=np.empty_like(x)
    small=x<.02; large=x>50; regular=~(small|large)
    y=x[small]; out[small]=.8*y*y+4/35*y**4+4/105*y**6
    y=1/x[large]; out[large]=4-4*y*y+4/5*y**4+4/35*y**6
    y=x[regular]
    with np.errstate(divide='ignore',invalid='ignore'):
        z=(y*y-1)**2/y**3*np.log(abs((1+y)/(1-y)))
        z=np.where(y==1,0.,z)
        out[regular]=.75*(6-2/y**2+z)-2
    return out

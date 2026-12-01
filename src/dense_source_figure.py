"""Figure 1: independent quadrature at 65 widths, with resumable immutable rows.

Lines join quadrature evaluations; they are not random-medium observations.
"""
import argparse, fcntl, hashlib, json
from pathlib import Path
import numpy as np
from general_source_checks import Profile, angular
from quadratic_statistics import atomic

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--outdir',type=Path,required=True)
    args=ap.parse_args();out=args.outdir;out.mkdir(parents=True,exist_ok=True)
    lock=open(out/'runner.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    widths=np.geomspace(2.,64.,65)
    config=dict(widths=widths.tolist(),sigma=.1,shell=[2.9,3.1],
                sources={name:digest(Path(__file__).with_name(name)) for name in
                         ['dense_source_figure.py','general_source_checks.py','source_statistics.py']})
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=config:raise RuntimeError('Configuration changed; preserve this directory.')
    else:atomic(out/'config.json',config)
    if (out/'complete.json').exists():
        info=json.loads((out/'complete.json').read_text())
        assert all(digest(out/name)==sha for name,sha in info['files'].items());return
    sigma=.1;lo,hi=2.9,3.1;C=6*np.pi**2*sigma**2/(hi**3-lo**3)
    Lambda=C*(hi-lo)/(2*np.pi**2);J=C*(1/lo-1/hi)
    limit=np.sqrt(8*np.pi**2*Lambda**2/(25*J))/sigma
    combos=[('Two widths',[1.,2.],[1.,-1.]),('Three widths',[1.,2.,4.],[1.,-2.,1.])]
    def nodes(n):
        x,v=np.polynomial.legendre.leggauss(n)
        return (hi+lo)/2+(hi-lo)/2*x,(hi-lo)/2*v
    qs,qw=nodes(96)
    tx,tv=np.polynomial.legendre.leggauss(700);ts=30*(tx+1);tw=30*tv
    def Q(k,q,weights):return (angular(k[:,None],q[None,:])@(weights*q*q*C))/(24*np.pi**2)
    result=dict(config=config,limit_R_over_sigma=limit,profiles=[])
    for p in (2,4):
        profile=Profile(p);fh=profile.fhat(ts)
        norm=np.sum(tw*fh)/(2*np.pi**2*profile.A)
        core=np.sum(tw*ts**2*fh)/(2*np.pi**2*profile.f0)
        assert abs(norm-1)<2e-6 and abs(core-1)<2e-5
        item=dict(p=p,normalization=float(norm),core_inversion=float(core),combinations=[])
        for ci,(name,scales,weights) in enumerate(combos):
            rows=[]
            for index,w in enumerate(widths):
                path=out/f'p{p}_c{ci}_w{index:03d}.json'
                if path.exists():row=json.loads(path.read_text())
                else:
                    M=sum(c*np.sum(tw*fh*Q(ts/(a*w),qs,qw))/(np.pi**2*profile.A) for a,c in zip(scales,weights))
                    H=sum(c*np.array([profile.H(float(q*a*w)) for q in qs]) for a,c in zip(scales,weights))
                    V=np.sum(qw*qs**2*C*H**2)/(2*np.pi**2)
                    row=dict(w=float(w),mean=float(M),variance=float(V),R_over_sigma=float(abs(M)/np.sqrt(V)/sigma))
                    # Independent refinement at endpoints and every eighth width.
                    if index%8==0:
                        qr,wr=nodes(192)
                        Mr=sum(c*np.sum(tw*fh*Q(ts/(a*w),qr,wr))/(np.pi**2*profile.A) for a,c in zip(scales,weights))
                        Hr=sum(c*np.array([profile.H(float(q*a*w)) for q in qr]) for a,c in zip(scales,weights))
                        Vr=np.sum(wr*qr**2*C*Hr**2)/(2*np.pi**2)
                        row['refined_R_over_sigma']=float(abs(Mr)/np.sqrt(Vr)/sigma)
                        row['relative_refinement']=float(abs(row['refined_R_over_sigma']/row['R_over_sigma']-1))
                        if row['relative_refinement']>2e-4:raise RuntimeError('Shell quadrature refinement failed')
                    atomic(path,row)
                    print(f'p={p}, combination={ci}, width {index+1}/65',flush=True)
                rows.append(row)
            assert abs(rows[-1]['R_over_sigma']/limit-1)<2e-3
            item['combinations'].append(dict(name=name,scales=scales,weights=weights,rows=rows))
        result['profiles'].append(item)
    atomic(out/'general_source_summary.json',result)
    atomic(out/'complete.json',dict(files={p.name:digest(p) for p in out.iterdir() if p.suffix in {'.json','.pdf','.png'} and p.name!='complete.json'}))

if __name__=='__main__':main()

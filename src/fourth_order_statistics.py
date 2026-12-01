"""Complete Gaussian variance through degree four, independently checked.

This is a finite-grid coefficient calculation, not continuum convergence.
Atomic cases, an exclusive writer lock, and source/configuration hashes permit
safe resume. Never replace a completed case. Run under caffeinate -i on macOS.
"""
import argparse
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from quadratic_statistics import atomic


def statistics(first, source_terms, covariance):
    K = sum(sign*c*(B.T@G@B) for c,sign,B,G,R in source_terms)
    K = (K+K.T)/2
    third_kernel = np.zeros_like(first)
    for c,sign,B,G,R in source_terms:
        for Ri in R:
            RG = Ri@covariance
            diagonal_variance = np.einsum('ij,ij->i', RG, Ri)
            diagonal_cross = np.diag(RG)
            third_kernel -= sign*c*(diagonal_variance+2*Ri.T@diagonal_cross)
    KG = K@covariance
    return dict(K=K, third_kernel=third_kernel,
                M2=float(np.trace(KG)), V1=float(first@covariance@first),
                V22=float(2*np.einsum('ij,ji->', KG, KG)),
                V13=float(2*first@covariance@third_kernel))


def cubic(z, terms):
    return -sum(sign*c*np.dot(z, sum((Ri@z)**2 for Ri in R))
                for c,sign,B,G,R in terms)


def case(N):
    L=8.; h=L/N; size=N**3
    q=2*np.pi*np.fft.fftfreq(N,d=h); q[N//2]=0
    qs=np.meshgrid(q,q,q,indexing='ij'); q2=sum(a*a for a in qs)
    coords=np.stack(np.unravel_index(np.arange(size),(N,)*3),axis=1)
    diff=(coords[:,None,:]-coords[None,:,:])%N
    index=tuple(diff[:,:,a] for a in range(3))
    grads=[np.fft.ifftn(1j*a).real[index] for a in qs]
    inv=np.zeros_like(q2); inv[q2>0]=1/q2[q2>0]
    G=np.fft.ifftn(inv).real[index]
    tq=np.meshgrid(2*np.pi*np.fft.fftfreq(N,d=h),
                   2*np.pi*np.fft.fftfreq(N,d=h),
                   2*np.pi*np.fft.fftfreq(N,d=h),indexing='ij')
    tq2=sum(a*a for a in tq)
    C=tq2*np.exp(-tq2/2); C[0,0,0]=0; C*=.01*L**3/C.sum()
    covariance=np.fft.ifftn(C/h**3).real[index]
    mask=(q2>0)&(sum(abs(a-b) for a,b in zip(tq,qs))==0)
    first=np.zeros(size); terms=[]; source_info=[]
    for w,sign in [(1.,1.),(2.,-1.)]:
        rho=np.fft.ifftn(np.exp(-tq2*w*w/2)*mask).real.reshape(-1)/h**3
        phi0=G@rho; g=[D@phi0 for D in grads]
        norm=8*np.pi**1.5*w
        X0=norm*.5*h**3*np.dot(rho,phi0)
        c=norm*.5*h**3/X0
        first-=sign*c*sum(gi*gi for gi in g)
        B=sum(-D*gi[None,:] for D,gi in zip(grads,g))
        R=[D@G@B for D in grads]
        terms.append((c,sign,B,G,R)); source_info.append((rho,norm,X0,sign))
    stats=statistics(first,terms,covariance)
    # Independent low-rank Gaussian quadrature: 3-point Hermite integrates
    # every degree-four Wick contraction exactly, with no Monte Carlo error.
    rng=np.random.default_rng(9100+N)
    Z=[]
    for j in range(3):
        z=np.fft.ifftn(np.fft.fftn(rng.normal(size=(N,)*3))*np.sqrt(C/h**3)).real.reshape(-1)
        Z.append(z)
    Z=np.stack(Z,axis=1)/np.sqrt(3)
    low=statistics(first,terms,Z@Z.T)
    nodes=[-np.sqrt(3),0.,np.sqrt(3)]; weights=[1/6,2/3,1/6]
    accumulated=np.zeros(4)
    for ids in itertools.product(range(3),repeat=3):
        z=Z@np.array([nodes[i] for i in ids]); weight=np.prod([weights[i] for i in ids])
        x1=first@z; x2=z@stats['K']@z; x3=cubic(z,terms)
        accumulated+=weight*np.array([x2,x1*x1,x2*x2,2*x1*x3])
    accumulated[2]-=accumulated[0]**2
    exact=np.array([low['M2'],low['V1'],low['V22'],low['V13']])
    discrepancy=np.max(abs(accumulated-exact)/np.maximum(abs(exact),1e-25))
    if discrepancy>2e-11: raise RuntimeError('Independent Hermite contraction failed')
    # Direct elliptic solves test both parity sectors of the resolvent.
    A0=sum(D.T@D for D in grads); vals,vecs=np.linalg.eigh(A0)
    basis=vecs[:,vals>1e-8]
    delta=Z[:,0]*np.sqrt(3)
    x1=float(first@delta); x2=float(delta@stats['K']@delta); x3=cubic(delta,terms)
    direct=[]
    for scale in [.5,.25,.125]:
        contrast=scale*delta
        if np.max(abs(contrast))>=.5: raise RuntimeError('Contrast outside positive test range')
        responses=[]; residual=0.
        for s in [1.,-1.]:
            A=sum(D.T@((1+s*contrast)[:,None]*D) for D in grads)
            factor=cho_factor(basis.T@A@basis); value=0.
            for rho,norm,X0,sign in source_info:
                phi=basis@cho_solve(factor,basis.T@rho)
                residual=max(residual,float(np.linalg.norm(A@phi-rho)/np.linalg.norm(rho)))
                value+=sign*norm*.5*h**3*np.dot(rho,phi)/X0
            responses.append(value)
        even=(responses[0]+responses[1])/2
        odd=(responses[0]-responses[1])/2
        direct.append(dict(scale=scale,even=even,odd=odd,
                           even_relative_error=abs(even-scale**2*x2)/abs(scale**2*x2),
                           cubic_relative_error=abs(odd-scale*x1-scale**3*x3)/abs(scale**3*x3),
                           max_true_residual=residual))
    if direct[-1]['cubic_relative_error']>=direct[0]['cubic_relative_error']/10:
        raise RuntimeError('Cubic coefficient failed amplitude convergence')
    return dict(N=N,L=L,variance_contrast=.01,
                **{key:val for key,val in stats.items() if key not in {'K','third_kernel'}},
                V4=stats['V22']+stats['V13'],hermite_relative_error=float(discrepancy),
                hermite_exact=exact.tolist(),hermite_quadrature=accumulated.tolist(),
                direct_checks=direct,
                max_abs_contrast_at_largest_scale=float(np.max(abs(.5*delta))),
                scope='Complete finite-grid Gaussian degree-four variance coefficient; not a continuum convergence test')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',type=Path,required=True)
    args=ap.parse_args(); args.outdir.mkdir(parents=True,exist_ok=True)
    lock=open(args.outdir/'runner.lock','a+'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    config=dict(grids=[8,10],source_sha256=digest(Path(__file__)),
                helper_sha256=digest(Path(__file__).with_name('quadratic_statistics.py')))
    cfg=args.outdir/'config.json'
    if cfg.exists():
        if json.loads(cfg.read_text())!=config: raise RuntimeError('Configuration mismatch')
    else: atomic(cfg,config)
    final=args.outdir/'summary.json'
    if not final.exists():
        records=[]
        for N in config['grids']:
            path=args.outdir/f'N{N}.json'
            if not path.exists(): atomic(path,case(N))
            records.append(json.loads(path.read_text())); print('Complete fourth-order case',N,flush=True)
        atomic(final,dict(cases=records))
    marker=args.outdir/'complete.json'
    hashes={p.name:digest(p) for p in args.outdir.glob('*.json') if p!=marker}
    if marker.exists():
        if json.loads(marker.read_text())['files']!=hashes: raise RuntimeError('Completed data hash mismatch')
    else: atomic(marker,dict(files=hashes))
    print(final.read_text(),flush=True)


if __name__=='__main__': main()

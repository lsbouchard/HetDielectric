"""Exact quadratic-response statistics on a small periodic grid.

The matrix calculation is independent of the large-grid Bourret convolution.
It verifies Wick contractions against Gaussian samples and the resolvent's
second derivative against direct uniformly positive Poisson solves. Completed
cases are atomic checkpoints; calculations resume and never replace a result.
Run with one BLAS thread and caffeinate -i on macOS.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import fcntl
import numpy as np
from scipy import integrate, special
from scipy.linalg import cho_factor, cho_solve


def atomic(path, value):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.')
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush(); os.fsync(stream.fileno())
        os.link(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def enclosed(r):
    r = np.asarray(r)
    # Avoid loss of precision from subtracting the small-r terms.
    return np.where(r < .02, np.sqrt(2/np.pi)*r**3*(1/3-r*r/10+r**4/56),
                    special.erf(r/np.sqrt(2))-np.sqrt(2/np.pi)*r*np.exp(-r*r/2))


def hU(r):
    return enclosed(r)**2/(4*np.sqrt(np.pi)*r**4) if r else 0.


def continuum_constants():
    # Parseval in real space independently checks the old Fourier quadratures.
    du = lambda r: hU(r)-hU(r/2)/8
    I = 8*np.pi**3*integrate.quad(lambda r: r*r*du(r)**2, 0, np.inf,
                                epsabs=1e-13, limit=300)[0]
    # HU example Chat=A q^2 exp(-q^2/2), xi=1; no artificial sharp cutoff.
    sigma = .1
    A = sigma*sigma*(2*np.pi)**1.5/3
    Lam = A*np.sqrt(np.pi/2)/(2*np.pi**2)
    IC = A*A*15*np.sqrt(np.pi)/(32*np.pi**2)
    # int t^4 |Delta H|^2 = (2pi)^3 int r^2 |d(Delta h)/dr|^2.
    def hp(r):
        if r < .001:
            return r/(9*np.pi**1.5)  # h_U=r^2/(18 pi^(3/2))+O(r^4)
        F = float(enclosed(r)); Fp = np.sqrt(2/np.pi)*r*r*np.exp(-r*r/2)
        return (2*F*Fp/r**4-4*F*F/r**5)/(4*np.sqrt(np.pi))
    Ibeta = 8*np.pi**3*integrate.quad(lambda r: r*r*(hp(r)-hp(r/2)/16)**2,
                                    0, np.inf, epsabs=1e-13, limit=300)[0]
    crossover = np.sqrt(5*A*Ibeta/(2*IC*I))
    return dict(sigma=sigma, spectral_A=A, Lambda=Lam, I_C=IC,
                I_U=I, I_U_beta2=Ibeta,
                asymptotic_variance2_coefficient=IC*I/(5*np.pi**2),
                equal_asymptotic_terms_width=crossover,
                scope='Leading first and second response coefficients; not an all-orders crossover estimate')


def case(N, samples):
    L = 8.; h = L/N; V=L**3; size=N**3
    q = 2*np.pi*np.fft.fftfreq(N, d=h)
    q[N//2] = 0
    qs = np.meshgrid(q,q,q,indexing='ij'); q2=sum(k*k for k in qs)
    # Derivative matrices: independently construct the full real operators.
    ids = np.arange(size).reshape((N,)*3)
    coords = np.stack(np.unravel_index(np.arange(size), (N,)*3), axis=1)
    diff=(coords[:,None,:]-coords[None,:,:])%N
    index=tuple(diff[:,:,a] for a in range(3))
    grads=[np.fft.ifftn(1j*k).real[index] for k in qs]
    invq=np.zeros_like(q2); invq[q2>0]=1/q2[q2>0]
    inverse=np.fft.ifftn(invq).real[index]
    trueq=2*np.pi*np.fft.fftfreq(N,d=h)
    tq=np.meshgrid(trueq,trueq,trueq,indexing='ij'); tq2=sum(k*k for k in tq)
    # All zero derivative modes are excluded from the source.
    mask=q2>0
    nyq=sum(abs(a-b) for a,b in zip(tq,qs))==0
    C=tq2*np.exp(-tq2/2)
    C[0,0,0]=0
    C*=.1**2*V/C.sum()
    covariance=np.fft.ifftn(C/h**3).real[index]
    K=np.zeros((size,size)); first=np.zeros(size); baselines=[]
    source_info=[]
    for w,sign in [(1.,1.),(2.,-1.)]:
        rho=np.fft.ifftn(np.exp(-tq2*w*w/2)*mask*nyq).real.reshape(-1)/h**3
        phi0=inverse@rho
        g=[D@phi0 for D in grads]
        norm=8*np.pi**1.5*w
        X0=norm*.5*h**3*np.dot(rho,phi0)
        W=sum(v*v for v in g)
        first-=sign*norm*.5*h**3*W/X0
        # A1=-div(delta grad): B maps delta to A1 phi0.
        # Cross component terms are retained through the summed B.
        B=sum(-D*gi[None,:] for D,gi in zip(grads,g))
        Kw=norm*.5*h**3*(B.T@inverse@B)/X0
        K+=sign*Kw
        baselines.append(float(X0)); source_info.append((rho,phi0,norm,X0,sign))
    K=(K+K.T)/2
    KG=K@covariance
    mean=float(np.trace(KG)); var2=float(2*np.einsum('ij,ji->',KG,KG))
    var1=float(first@covariance@first)
    # Gaussian draw normalization matches the prescribed covariance exactly.
    rng=np.random.default_rng(7300+N)
    rows=[]
    for _ in range(samples):
        white=rng.normal(size=(N,)*3)
        delta=np.fft.ifftn(np.fft.fftn(white)*np.sqrt(C/h**3)).real.reshape(-1)
        rows.append((float(first@delta), float(delta@K@delta)))
    rows=np.array(rows)
    mc_mean=float(rows[:,1].mean()); mc_var=float(rows[:,1].var(ddof=1))
    # Independent dense direct solves on the non-null derivative subspace.
    A0=sum(D.T@D for D in grads)
    vals, vecs=np.linalg.eigh(A0)
    basis=vecs[:,vals>1e-8]
    delta=np.fft.ifftn(np.fft.fftn(rng.normal(size=(N,)*3))*np.sqrt(C/h**3)).real.reshape(-1)
    direct=[]
    for scale in [.5,.25,.125]:
        contrast=scale*delta
        assert np.max(abs(contrast))<.5
        value=0.; residual=0.
        for sign_delta in [1.,-1.]:
            A=sum(D.T@((1+sign_delta*contrast)[:,None]*D) for D in grads)
            reduced=basis.T@A@basis
            factor=cho_factor(reduced)
            v=0.
            for rho,phi0,norm,X0,sgn in source_info:
                ph=basis@cho_solve(factor,basis.T@rho)
                residual=max(residual,float(np.linalg.norm(A@ph-rho)/np.linalg.norm(rho)))
                v+=sgn*norm*.5*h**3*np.dot(rho,ph)/X0
            value+=v/2
        predicted=scale*scale*float(delta@K@delta)
        direct.append(dict(scale=scale, even_response=value, quadratic=predicted,
                           relative_error=abs(value-predicted)/abs(predicted), residual=residual))
    if not (direct[-1]['relative_error'] < direct[0]['relative_error']/10):
        raise RuntimeError('Even response does not approach the quadratic coefficient')
    # Mean and variance MC agreement is a diagnostic, not a tight deterministic gate.
    return dict(N=N,L=L,samples=samples,baselines=baselines,
                quadratic_mean=mean, first_variance=var1, quadratic_variance=var2,
                sampled_quadratic_mean=mc_mean,sampled_quadratic_variance=mc_var,
                sampled_mean_SE=float(rows[:,1].std(ddof=1)/np.sqrt(samples)),
                linear_quadratic_sample_covariance=float(np.cov(rows.T)[0,1]),
                exact_gaussian_linear_quadratic_covariance=0.,
                direct_even_checks=direct,
                covariance_min_eigenvalue=float(np.linalg.eigvalsh(covariance).min()),
                covariance_trace_per_site=float(np.trace(covariance)/size))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',type=Path,required=True)
    ap.add_argument('--samples',type=int,default=4096); args=ap.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=True)
    lock=open(args.outdir/'runner.lock','a+'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=dict(samples=args.samples,grids=[8,10],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cfg=args.outdir/'config.json'
    if cfg.exists():
        if json.loads(cfg.read_text())!=config: raise RuntimeError('Configuration mismatch')
    else: atomic(cfg,config)
    final=args.outdir/'summary.json'
    if final.exists(): raise SystemExit('Preserving complete quadratic checks')
    records=[]
    for N in config['grids']:
        path=args.outdir/f'N{N}.json'
        if not path.exists(): atomic(path,case(N,args.samples))
        records.append(json.loads(path.read_text()))
        print('Completed quadratic check grid',N,flush=True)
    result=dict(cases=records,continuum=continuum_constants())
    atomic(final,result)
    atomic(args.outdir/'complete.json',dict(files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.outdir.glob('*.json') if p.name!='complete.json'}))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()

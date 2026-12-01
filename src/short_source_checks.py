"""Matched-field discretization and contrast checks, not new ensemble statistics.

Run under caffeinate -i on macOS. Each completed antithetic pair is an
immutable, atomic checkpoint. A POSIX advisory lock excludes concurrent runs.
SIGINT/sleep can lose at most the currently running pair. Existing completed
cases are verified and skipped. Results contain true recomputed residuals.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import fcntl
import numpy as np
from scipy import fft, special
from checkpoint_utils import verify_complete, seal_record, read_record


def atomic_json(path, value, immutable=False):
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable: os.link(tmp,path)
        else: os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def field(N, draw):
    # The same physical Fourier coefficients on both grids, L=16 xi.
    base = 48
    L = 16.
    q = 2*np.pi*fft.fftfreq(base, d=L/base)
    k2 = sum(v*v for v in np.meshgrid(q,q,q,indexing='ij'))
    spectrum = np.where(np.sqrt(k2) < 3*np.pi-1e-12, 1/(1+k2), 0.)
    spectrum[0,0,0] = 0
    spectrum *= base**3/spectrum.sum()
    white = np.random.default_rng(91200+draw).normal(size=(base,)*3)
    modes = fft.fftn(white)*np.sqrt(spectrum)
    # Nyquist planes are removed to give an unambiguous real interpolation.
    for axis in range(3):
        sl=[slice(None)]*3; sl[axis]=base//2; modes[tuple(sl)]=0
    padded = np.zeros((N,)*3,complex)
    start=(N-base)//2
    padded[start:start+base,start:start+base,start:start+base]=fft.fftshift(modes)
    return fft.ifftn(fft.ifftshift(padded)).real*(N/base)**3


class Problem:
    def __init__(self,N):
        self.N=N; self.L=16.; self.h=self.L/N
        q=2*np.pi*fft.fftfreq(N,d=self.h)
        qr=2*np.pi*fft.rfftfreq(N,d=self.h)
        true=np.meshgrid(q,q,qr,indexing='ij')
        true2=sum(a*a for a in true)
        q[N//2]=0; qr[-1]=0
        self.q=np.meshgrid(q,q,qr,indexing='ij')
        self.q2=sum(a*a for a in self.q)
        self.mask=self.q2>0
        nyqfree=sum(abs(a-b) for a,b in zip(true,self.q))==0
        self.sources={}
        self.gG=self.grad(self.inv(self.density_delta()))
        for w in (1.,2.):
            rho=fft.irfftn(np.exp(-true2*w*w/2)*self.mask*nyqfree,s=(N,)*3)/self.h**3
            phi=self.inv(rho)
            npot=(2*np.pi)**1.5*w; nenergy=8*np.pi**1.5*w
            p0=npot*phi[0,0,0]; u0=nenergy*.5*np.sum(rho*phi)*self.h**3
            grad=self.grad(phi)
            self.sources[w]=(rho,phi,p0,u0,npot,nenergy,npot*np.sum(self.gG*grad,axis=0),nenergy*.5*np.sum(grad*grad,axis=0))

    def density_delta(self):
        out=np.zeros((self.N,)*3); out[0,0,0]=1/self.h**3
        return out-out.mean()

    def grad(self,p):
        ph=fft.rfftn(p)
        return np.array([fft.irfftn(1j*q*ph,s=p.shape) for q in self.q])

    def div(self,v):
        return fft.irfftn(1j*sum(q*fft.rfftn(a) for q,a in zip(self.q,v)),s=v[0].shape)

    def inv(self,r):
        rh=fft.rfftn(r); out=np.zeros_like(rh)
        out[self.mask]=rh[self.mask]/self.q2[self.mask]
        return fft.irfftn(out,s=r.shape)

    def solve(self,eps,rhs):
        A=lambda p:-self.div(eps*self.grad(p))
        x=self.inv(rhs); r=rhs-A(x); z=self.inv(r); p=z.copy()
        rz=np.sum(r*z); norm=np.linalg.norm(rhs)
        for it in range(120):
            if np.linalg.norm(r)/norm<2e-11:
                break
            Ap=A(p); a=rz/np.sum(p*Ap)
            x+=a*p; r-=a*Ap; z=self.inv(r); rz_new=np.sum(r*z)
            p=z+(rz_new/rz)*p; rz=rz_new
        residual=float(np.linalg.norm(rhs-A(x))/norm)
        if residual>1e-10:
            raise RuntimeError(f'True residual failed: {residual}')
        return x,residual,it

    def pair(self,draw,sigma):
        zeta=field(self.N,draw)
        if sigma*np.max(abs(zeta))>=.8:
            raise RuntimeError('Positivity margin would fail; do not clip matched field')
        out={'N':self.N,'L':self.L,'draw':draw,'sigma':sigma,
             'rms_delta':float(sigma*np.std(zeta)),'readouts':{}}
        for w,S in self.sources.items():
            rho,phi0,p0,u0,npot,nenergy,hphi,hU=S
            values=[]
            for sign in (1,-1):
                delta=sign*sigma*zeta
                phi,residual,it=self.solve(1+delta,rho)
                values.append({'phi':float(npot*phi[0,0,0]/p0),
                  'U':float(nenergy*.5*np.sum(rho*phi)*self.h**3/u0),
                  'phi1':float(-np.sum(hphi*delta)*self.h**3/p0),
                  'U1':float(-np.sum(hU*delta)*self.h**3/u0),
                  'residual':residual,'iterations':it})
            out['readouts'][str(w)]=values
        return out


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--outdir',type=Path,required=True)
    parser.add_argument('--draws',type=int,default=4); args=parser.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=True)
    if verify_complete(args.outdir):
        print('Preserving complete, verified refinement calculation'); return
    lock=open(args.outdir/'runner.lock','a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config={'source_sha256':source_hash,'draws':args.draws,'grids':[48,72],
            'sigma':[.025,.05,.1],'widths':[1.,2.],'L':16.}
    cfg=args.outdir/'config.json'
    if cfg.exists():
        if json.loads(cfg.read_text())!=config:
            raise RuntimeError('Existing checkpoint configuration differs')
    else: atomic_json(cfg,config,immutable=True)
    records=[]
    for N in config['grids']:
        problem=None
        for draw in range(args.draws):
            for sigma in config['sigma']:
                path=args.outdir/f'N{N}_draw{draw}_sigma{sigma}.json'
                if path.exists():
                    rec=read_record(path)
                    if rec['N']!=N or rec['draw']!=draw or rec['sigma']!=sigma:
                        raise RuntimeError('Checkpoint metadata mismatch')
                else:
                    if problem is None: problem=Problem(N)
                    rec=problem.pair(draw,sigma)
                    atomic_json(path,seal_record(rec),immutable=True)
                records.append(rec)
                atomic_json(args.outdir/'progress.json',{'completed_pairs':len(records),'total_pairs':2*args.draws*3})
                print(f'Completed pair {len(records)}/{2*args.draws*3}: N={N}, draw={draw}, sigma={sigma}',flush=True)
    summary={'config':config,'solves':len(records)*4,'max_true_residual':max(v['residual'] for r in records for vs in r['readouts'].values() for v in vs),'by_readout':{}}
    for ro in ('phi','U'):
        values={}
        for r in records:
            D=np.array([a[ro]-b[ro] for a,b in zip(r['readouts']['1.0'],r['readouts']['2.0'])])
            D1=np.array([a[ro+'1']-b[ro+'1'] for a,b in zip(r['readouts']['1.0'],r['readouts']['2.0'])])
            values[(r['N'],r['draw'],r['sigma'])]=(D.mean(),.5*(D[0]-D[1]),D1[0])
        by_sigma={}
        for sig in config['sigma']:
            coarse=np.array([values[(48,j,sig)] for j in range(args.draws)])
            fine=np.array([values[(72,j,sig)] for j in range(args.draws)])
            by_sigma[str(sig)]={'max_grid_change_even_relative':float(np.max(abs((fine[:,0]-coarse[:,0])/fine[:,0]))),
              'max_grid_change_D_rms_relative':float(np.linalg.norm(fine[:,:2]-coarse[:,:2])/np.linalg.norm(fine[:,:2])),
              'mean_even_over_sigma2':float(np.mean(fine[:,0])/sig**2),
              'odd_minus_linear_rms_over_sigma3':float(np.sqrt(np.mean((fine[:,1]-fine[:,2])**2))/sig**3)}
        summary['by_readout'][ro]=by_sigma
    atomic_json(args.outdir/'summary.json',summary,immutable=True)
    atomic_json(args.outdir/'complete.json',{'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.outdir.glob('*.json')) if p.name!='complete.json'}},immutable=True)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()

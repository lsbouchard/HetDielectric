"""Broad-source fourth-order design law for smooth Gaussian HU disorder.

The figure is an asymptotic response-coefficient prediction, not a simulated
finite-contrast experiment. Independent quadratures check the mean, linear
variance, and optimum at selected widths. Immutable checkpoints and a writer
lock safeguard the run. Units use the spectral length xi=1.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre
from scipy.optimize import minimize_scalar
from quadratic_statistics import atomic, continuum_constants, hU
from source_statistics import angular_J
from source_quadrature import transform


def constants():
    old=continuum_constants()
    a=(2*np.pi)**1.5/3
    i_s=a*a*15*np.sqrt(np.pi)/(32*np.pi**2)
    A=a*old['I_U_beta2']/(2*np.pi**2)
    B=i_s*old['I_U']/(5*np.pi**2)
    mu=1/60  # Lambda=sigma^2 xi^2/3; b=2.
    y=np.sqrt(A/B); pref=mu/(np.sqrt(2)*(A*B)**.25)
    return dict(A=A,B=B,mu=mu,y_star=y,R_star_prefactor=pref,
                point_R_over_sigma=2/(5*np.sqrt(3)),
                I_U=old['I_U'],I_U_beta2=old['I_U_beta2'])


def full_mean(x,sigma):
    a=sigma*sigma*(2*np.pi)**1.5/3
    def Q(k):
        if k==0:return 0.
        integrand=lambda q:q*q*a*q*q*np.exp(-q*q/2)*float(angular_J(np.array([k/q]))[0])/(24*np.pi**2)
        return quad(integrand,0,14,points=[k] if k<14 else None,
                    epsabs=2e-14,epsrel=2e-9,limit=200)[0]
    return 4/np.sqrt(np.pi)*quad(lambda t:np.exp(-t*t)*(Q(t/x)-Q(t/(2*x))),
                               0,8,epsabs=1e-14,epsrel=1e-8)[0]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--outdir',type=Path,required=True)
    args=ap.parse_args();args.outdir.mkdir(parents=True,exist_ok=True)
    lock=open(args.outdir/'runner.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    config=dict(source_sha256=digest(Path(__file__)),
                helpers={name:digest(Path(__file__).with_name(name)) for name in
                         ['quadratic_statistics.py','source_quadrature.py','source_statistics.py']},
                sigmas=[.025,.05,.1],gauss_orders=[128,256])
    path=args.outdir/'config.json'
    if path.exists():
        if json.loads(path.read_text())!=config:raise RuntimeError('Configuration mismatch')
    else:atomic(path,config)
    resultpath=args.outdir/'summary.json'
    if not resultpath.exists():
        c=constants();rows=[];integrals=[]
        for order in config['gauss_orders']:
            table=args.outdir/f'transforms_{order}.json'
            if not table.exists():
                nodes,weights=roots_legendre(order); t=6*(nodes+1); weights=6*weights
                diff=np.array([transform(float(v),hU)-transform(float(2*v),hU) for v in t])
                atomic(table,dict(t=t.tolist(),weights=weights.tolist(),difference=diff.tolist()))
            values=json.loads(table.read_text());t=np.array(values['t']);wt=np.array(values['weights']);d=np.array(values['difference'])
            I=float(np.dot(wt,t**4*d*d)); integrals.append(I)
            print('Completed transform quadrature',order,'I_beta2',I,flush=True)
            if order==config['gauss_orders'][-1]:
                for sigma in config['sigmas']:
                    x=c['y_star']/sigma
                    linear=sigma*sigma*(2*np.pi)**1.5/3/(2*np.pi**2*x**5)*np.dot(wt,t**4*np.exp(-t*t/(2*x*x))*d*d)
                    quadratic=c['B']*sigma**4/x**3
                    mu=full_mean(x,sigma)
                    broad_mu=c['mu']*sigma*sigma/x**2
                    predicted=c['R_star_prefactor']*np.sqrt(sigma)
                    # The cubic term below is its independently derived broad-source
                    # limit. Quadratic and cubic finite-width corrections remain
                    # distinct from these exact linear/mean quadratures.
                    approx=mu/np.sqrt((1+2*sigma*sigma)*linear+quadratic)
                    opt=minimize_scalar(lambda y:-c['mu']*np.sqrt(y)/np.sqrt(c['A']+c['B']*y*y),
                                        bounds=(.1,10),method='bounded')
                    if abs(opt.x/c['y_star']-1)>1e-6:raise RuntimeError('Optimum verification failed')
                    rows.append(dict(sigma=sigma,width_over_xi=x,mean_second_order=mu,
                                     broad_mean=broad_mu,mean_relative_discrepancy=float(abs(mu/broad_mu-1)),
                                     exact_linear_variance=float(linear),broad_linear_variance=c['A']*sigma*sigma/x**5,
                                     broad_quadratic_variance=quadratic,broad_linear_cubic_covariance_twice=2*sigma*sigma*float(linear),
                                     leading_R_star=predicted,partially_refined_R=float(approx),
                                     leading_observations_for_unit_standard_error=float(1/predicted**2),
                                     point_broad_R=c['point_R_over_sigma']*sigma))
        if abs(integrals[-1]/c['I_U_beta2']-1)>2e-6:raise RuntimeError('Fourier/Parseval discrepancy')
        atomic(resultpath,dict(constants=c,rows=rows,Fourier_I_beta2_by_order=integrals,
                              scope='Fourth-order coefficient asymptotics and exact second-order mean/linear-variance checks; not all-orders or laboratory feasibility'))
    marker=args.outdir/'complete.json'
    hashes={p.name:digest(p) for p in args.outdir.iterdir() if p.is_file() and p.suffix in {'.json','.pdf','.png'} and p!=marker}
    if marker.exists():
        if json.loads(marker.read_text())['files']!=hashes:raise RuntimeError('Completed output hash mismatch')
    else:atomic(marker,dict(files=hashes))
    print(resultpath.read_text(),flush=True)


if __name__=='__main__':main()

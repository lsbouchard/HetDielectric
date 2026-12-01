"""
TM guided modes of a gradient-truncated spatially dispersive slab (0<z<d) in vacuum.
Evans determinant built explicitly from the admissible roots.

Slab fields (TM, e^{i kx x}):
  transverse up/down:   E = A± (±kzT, 0, -kx)/kTm e^{±i kzT z},  Ht_y = A± kTm/(omega mu0 mu_e)
  longitudinal up/down: E = C± (kx, 0, ±q)/kLm e^{±i q z},        Ht_y = 0,  div E = i kLm C± e^{±iqz}
Vacuum: z<0 :  E = B1 (-kzv,0,-kx)/k0 e^{-i kzv z} (kzv = i*alpha, decaying for z-> -inf), Ht_y = B1 k0/(omega mu0)
        z>d :  E = B2 ( kzv,0,-kx)/k0 e^{ i kzv (z-d)},                                Ht_y = B2 k0/(omega mu0)
Conditions at z=0 and z=d: [E_x]=0, [Ht_y]=0, and ABC:
   natural: div E = 0 on the slab side of each face      (-> longitudinal amplitudes vanish; 4x4 system)
   'family': kL div E = -s E_n on the slab side of each face, n outward (surface-energy family, s=0 -> natural; 6x6)
   'C'    : E_z continuous  (diagnostic only; not a consistent lossless termination)
"""
import numpy as np
from scipy.optimize import brentq
mu0 = 4e-7*np.pi; eps0 = 8.854e-12; c = 1/np.sqrt(mu0*eps0)

def evans_matrix(kx, k0, d, eps1, kT, kL, abc='natural', s=0.0):
    if abc not in ('natural','family','C') or kL==0 or 1-kT*k0**2<=0:
        raise ValueError('Invalid branch or surface prescription')
    omega = k0*c
    mu_e = 1/(1 - kT*k0**2)
    kTm = k0*np.sqrt(eps1*mu_e + 0j)
    kzT = np.sqrt(kTm**2 - kx**2 + 0j)
    kzv = np.sqrt(k0**2 - kx**2 + 0j);  kzv = kzv if kzv.imag > 0 else -kzv   # i*alpha
    kLm = np.sqrt(-eps1/kL + 0j); q = np.sqrt(-eps1/kL - kx**2 + 0j)
    if q.imag < 0: q = -q
    eT = np.exp(1j*kzT*d); eL = np.exp(1j*q*d)
    HT = kTm/(omega*mu0*mu_e); Hv = k0/(omega*mu0)
    if abc == 'natural':
        # unknowns [B1, A+, A-, B2]
        M = np.zeros((4,4), complex)
        # z=0: E_x: -B1 kzv/k0 = A+ kzT/kTm - A- kzT/kTm ; Ht: B1 Hv = (A+ + A-) HT
        M[0] = [-kzv/k0, -kzT/kTm,  kzT/kTm, 0]
        M[1] = [ Hv,     -HT,      -HT,      0]
        # z=d: E_x: A+ eT kzT/kTm - A- /eT kzT/kTm = B2 kzv/k0 ; Ht: (A+ eT + A- /eT) HT = B2 Hv
        M[2] = [0, eT*kzT/kTm, -kzT/(kTm*eT), -kzv/k0]
        M[3] = [0, eT*HT,       HT/eT,        -Hv]
    else:
        # unknowns [B1, A+, A-, C+, C-, B2]
        M = np.zeros((6,6), complex)
        # z=0
        M[0] = [-kzv/k0, -kzT/kTm, kzT/kTm, -kx/kLm, -kx/kLm, 0]            # E_x
        M[1] = [ Hv, -HT, -HT, 0, 0, 0]                                       # Ht_y
        # z=d
        M[3] = [0, eT*kzT/kTm, -kzT/(kTm*eT), kx*eL/kLm, kx/(kLm*eL), -kzv/k0]
        M[4] = [0, eT*HT, HT/eT, 0, 0, -Hv]
        if abc == 'C':
            M[2] = [-kx/k0, kx/kTm, kx/kTm, -q/kLm, q/kLm, 0]                 # E_z continuous at z=0
            M[5] = [0, -kx*eT/kTm, -kx/(kTm*eT), q*eL/kLm, -q/(kLm*eL), kx/k0] # E_z continuous at z=d
        else:  # 'family': kL*divE = -s*E_n (n outward from slab). z=0: n=-z -> kL u = s E_z ; z=d: n=+z -> kL u = -s E_z
            # slab-side E_z at z=0: -kx/kTm (A+ + A-) + q/kLm (C+ - C-);  u = i kLm (C+ + C-)
            M[2] = [0, s*kx/kTm, s*kx/kTm, 1j*kL*kLm - s*q/kLm, 1j*kL*kLm + s*q/kLm, 0]
            # z=d: E_z = -kx/kTm (A+ eT + A-/eT) + q/kLm (C+ eL - C-/eL); u = i kLm (C+ eL + C-/eL); kL u + s E_z = 0
            M[5] = [0, -s*kx*eT/kTm, -s*kx/(kTm*eT), (1j*kL*kLm + s*q/kLm)*eL, (1j*kL*kLm - s*q/kLm)/eL, 0]
    return M

def evans_det(kx, k0, d, eps1, kT, kL, abc='natural', s=0.0):
    return np.linalg.det(evans_matrix(kx,k0,d,eps1,kT,kL,abc,s))

def root_residual(kx,k0,d,eps1,kT,kL,abc,s=0.):
    M=evans_matrix(kx,k0,d,eps1,kT,kL,abc,s)
    # Scale physical field and flux units before measuring near singularity.
    M=M/np.linalg.norm(M,axis=1)[:,None]
    M=M/np.linalg.norm(M,axis=0)[None,:]
    sv=np.linalg.svd(M,compute_uv=False)
    return float(sv[-1]/sv[0])

def find_modes(k0, d, eps1, kT, kL, abc, n=4000, s=0.0):
    mu_e = 1/(1 - kT*k0**2); nmax = np.sqrt(eps1*mu_e)
    kxs = np.linspace(k0*1.0001, k0*nmax*0.9999, n)
    f = np.array([evans_det(kx, k0, d, eps1, kT, kL, abc, s) for kx in kxs])
    # determinant is real up to a common phase for lossless bound modes; use real part after phase normalisation
    ph = np.exp(-1j*np.angle(f[0])); g = np.real(f*ph)
    roots = []
    for i in range(len(kxs)-1):
        if g[i]*g[i+1] < 0 and abs(g[i]) < 50*np.median(abs(g)):
            try:
                r = brentq(lambda x: np.real(evans_det(x, k0, d, eps1, kT, kL, abc, s)*ph), kxs[i], kxs[i+1], xtol=1e-14*k0)
                if root_residual(r,k0,d,eps1,kT,kL,abc,s)>1e-9:
                    raise RuntimeError('Projected determinant root is not a complex-matrix root')
                roots.append(r/k0)
            except ValueError: pass
    return roots

if __name__ == '__main__':
    lam = 1.5e-6; k0 = 2*np.pi/lam; xi = 50e-9; eps1 = 2.25; d = 1.0e-6
    print("== stipulated gradient-model parameters (sigma^2=0.25, xi=50nm), slab d = 1 um; transverse roots listed by increasing n_eff ==")
    ebar = eps1/(1-0.25/3); kT = ebar*0.25*xi**2/15; kL = -2*kT
    print(f"mu_e-1 = {kT*k0**2:.3e};  fundamental TM mode = highest n_eff")
    loc = find_modes(k0, d, eps1, 0.0, -1e-30, 'natural')
    nat = find_modes(k0, d, eps1, kT, kL, 'natural')
    fam = find_modes(k0, d, eps1, kT, abs(kL), 'family', s=3*xi)     # NOTE: uses +|kL| (illustrative positive-kL medium, evanescent root); the natural branch is independent of kL
    # NOTE: for kL<0 the truncated slab also has decoupled longitudinal standing modes sin(q d)=0, kx^2 = kL^2-(m pi/d)^2, not searched here
    print("n_eff local        :", [f"{x:.7f}" for x in loc])
    print("n_eff natural      :", [f"{x:.7f}" for x in nat], " shifts:", [f"{b-a:+.2e}" for a,b in zip(loc,nat)])
    print("n_eff family s=3xi :", [f"{x:.7f}" for x in fam], " shifts:", [f"{b-a:+.2e}" for a,b in zip(loc,fam)])
    print("\n== exaggerated: kT k0^2 = kL k0^2 = 0.1 (kL>0, evanescent root q ~ 4.7 k0) ==")
    kT2 = 0.1/k0**2; kL2 = 0.1/k0**2
    loc = find_modes(k0, d, eps1, 0.0, -1e-30, 'natural')
    nat = find_modes(k0, d, eps1, kT2, kL2, 'natural')
    fam = find_modes(k0, d, eps1, kT2, kL2, 'family', s=0.5/k0)
    print("n_eff local        :", [f"{x:.6f}" for x in loc])
    print("n_eff natural      :", [f"{x:.6f}" for x in nat], "  (= slab with eps1, mu_e = %.4f)" % (1/(1-0.1)))
    print("n_eff family s=0.5/k0:", [f"{x:.6f}" for x in fam])
    mu_e = 1/(1-0.1); n2 = eps1*mu_e
    def tm_slab(kx):
        kz = np.sqrt(n2*k0**2 - kx**2); al = np.sqrt(kx**2 - k0**2)
        # Pole-free form; tangent-pole sign changes are not guided modes.
        return (kz**2-eps1**2*al**2)*np.sin(kz*d)-2*eps1*kz*al*np.cos(kz*d)
    kxs = np.linspace(k0*1.001, k0*np.sqrt(n2)*0.999, 20000); g = tm_slab(kxs)
    rts = [brentq(tm_slab, kxs[i], kxs[i+1])/k0 for i in range(len(kxs)-1) if g[i]*g[i+1] < 0]
    print("textbook (eps1,mu_e):", [f"{x:.6f}" for x in rts])

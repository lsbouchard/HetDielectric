"""
TM reflection at a planar interface between vacuum (z<0) and a gradient-truncated
spatially dispersive dielectric (z>0):

   D = eps0 [ eps1 E + kT curl curl E - kL grad div E ]     (eps1, kT, kL real, lossless)

Plane-wave roots in the dispersive medium (fixed omega, k0 = omega/c):
   transverse:  k_T^2 = k0^2 eps1 mu_e ,  mu_e = 1/(1 - kT k0^2)     (ONE root per polarization)
   longitudinal: k_L^2 = -eps1/kL                                     (ONE extra root, TM only)

Interface conditions (from the variational principle, see notes):
   [E_x] = 0 ,  [Ht_y] = 0 with Ht = curl E /(i omega mu0 mu_e)  (= B/mu_e),
   ABC family on the dispersive side:  kL (div E)|0+ = s * E_z|0+   (s = 0 : natural condition)
   variant 'C' :  E_z continuous (constrained space, surface-charge multiplier).

Energy flux of the gradient-truncated medium (conserved, div S = 0 in a lossless homogeneous region):
   S = 1/2 Re(E x Ht*) + (omega eps0 kL / 2) Im[ E (div E)* ]
The second (gradient) term is carried only by the longitudinal wave and by its interference with the
transverse wave; omitting it is an error that shows up as R+T != 1 whenever the longitudinal wave is excited.
The 'C' variant (E_n continuity imposed by hand) is retained only as a diagnostic: it is NOT a consistent
lossless termination and violates conservation of the full flux for kL<0.
"""
import numpy as np

mu0 = 4e-7*np.pi; eps0 = 8.854e-12; c = 1/np.sqrt(mu0*eps0)

def tm_interface(theta, k0, eps1, kT, kL, abc='natural', s=0.0, jump_field='Ht'):
    if abc not in ('natural','C') or jump_field not in ('Ht','B/mu0'):
        raise ValueError('Unknown surface or jump prescription')
    if not 0<=theta<np.pi/2 or k0<=0 or eps1<=0 or kL==0 or 1-kT*k0**2<=0:
        raise ValueError('Require the positive transverse branch and nonzero kappa_L')
    omega = k0*c
    kx = k0*np.sin(theta); kzv = k0*np.cos(theta)
    mu_e = 1/(1 - kT*k0**2)
    kTm = k0*np.sqrt(eps1*mu_e + 0j)
    kzT = np.sqrt(kTm**2 - kx**2 + 0j);  kzT = kzT if kzT.imag >= 0 else -kzT
    kL2 = -eps1/kL
    kLm = np.sqrt(kL2 + 0j)
    q = np.sqrt(kL2 - kx**2 + 0j)
    if abs(q.imag) < 1e-12: q = abs(q.real)          # propagating: outgoing (+z)
    elif q.imag < 0: q = -q                           # evanescent: decaying
    # unknowns x = [r, tT, tL]
    # E_x:  (kzv/k0)(1 - r) = tT kzT/kTm + tL kx/kLm
    # Ht_y: (1 + r) k0/(omega mu0) = tT kTm/(omega mu0 mu_e)     [if jump_field=='B/mu0': mu_e -> 1 on rhs]
    mfac = mu_e if jump_field == 'Ht' else 1.0
    A = np.zeros((3,3), complex); b = np.zeros(3, complex)
    A[0] = [ kzv/k0,  kzT/kTm,  kx/kLm ];              b[0] = kzv/k0
    A[1] = [-k0,      kTm/mfac, 0.0    ];              b[1] = k0
    if abc == 'natural':   # kL * i kLm tL = s * E_z+ ,  E_z+ = -tT kx/kTm + tL q/kLm
        A[2] = [0.0, s*kx/kTm, 1j*kL*kLm - s*q/kLm ];  b[2] = 0.0
    elif abc == 'C':       # E_z continuous: -(kx/k0)(1 + r) = -tT kx/kTm + tL q/kLm
        A[2] = [kx/k0, -kx/kTm, q/kLm ];               b[2] = -kx/k0
    r, tT, tL = np.linalg.solve(A, b)
    # fluxes, incident amplitude 1
    Sinc = 0.5*(kzv/k0)*(k0/(omega*mu0))
    Sref = 0.5*abs(r)**2*(kzv/k0)*(k0/(omega*mu0))
    def flux_z(z):
        eT = np.exp(1j*kzT*z); eL = np.exp(1j*q*z)
        Ex_p = tT*kzT/kTm*eT + tL*kx/kLm*eL
        Ez_p = -tT*kx/kTm*eT + tL*q/kLm*eL
        Ht_p = tT*kTm/(omega*mu0*mu_e)*eT
        u = 1j*kLm*tL*eL                          # div E (longitudinal wave only)
        S0 = 0.5*np.real(Ex_p*np.conj(Ht_p))
        Sg = 0.5*omega*eps0*kL*np.imag(Ez_p*np.conj(u))
        return S0, Sg
    S0, Sg = flux_z(0.0)
    return dict(r=r, tT=tT, tL=tL, R=Sref/Sinc, T0=S0/Sinc, Tgrad=Sg/Sinc, T=(S0+Sg)/Sinc,
                mu_e=mu_e, kzT=kzT, q=q, kLm=kLm, flux_z=lambda z: tuple(x/Sinc for x in flux_z(z)))

if __name__ == '__main__':
    xi = 50e-9; lam = 1.5e-6; k0 = 2*np.pi/lam
    eps1 = 2.25
    sig2 = 0.25; ebar = eps1/(1 - sig2/3)
    kT = ebar*sig2*xi**2/15
    kL = -2*kT                                     # weak-fluctuation sign
    print(f"k0 xi = {k0*xi:.3f}, mu_e - 1 = {1/(1-kT*k0**2)-1:.3e}, kappa_L k0^2 = {kL*k0**2:.3e}, k_L xi = {np.sqrt(-eps1/kL)*xi:.2f}")
    print("\ncolumns: |r|^2, T0 = Poynting part, Tgrad = gradient part, R+T (full flux); all at z=0+")
    for sgn, lab in [(1,'kappa_L < 0 (propagating longitudinal root)'), (-1,'kappa_L > 0 (evanescent longitudinal root)')]:
        print(f"\n-- {lab} --")
        for th in [0.5, 1.2]:
            for abc, s_ in [('natural',0.0), ('natural', 0.3*xi), ('natural', 3*xi), ('C',0.0)]:
                o = tm_interface(th, k0, eps1, kT, sgn*kL, abc=abc, s=s_)
                tag = 'natural' if (abc=='natural' and s_==0) else (f's={s_/xi:.1f}xi' if abc=='natural' else 'C (diagnostic)')
                print(f"theta={th:.1f} {tag:16s} |r|^2={o['R']:.6f} T0={o['T0']:.6f} Tgrad={o['Tgrad']:+.6f}  R+T={o['R']+o['T']:.8f}  |tL/tT|={abs(o['tL']/o['tT']):.3f}")
    print("\n-- z-dependence of the two flux parts inside the medium (s = 3 xi, kappa_L > 0, theta = 1.2) --")
    o = tm_interface(1.2, k0, eps1, kT, -kL, abc='natural', s=3*xi)
    for z in [0, 2e-9, 5e-9, 10e-9, 30e-9]:
        S0, Sg = o['flux_z'](z); print(f"z={z*1e9:5.1f} nm: T0={S0:.6f} Tgrad={Sg:+.6f} sum={S0+Sg:.8f}")
    print("\n-- natural conditions reproduce Fresnel TM for (eps1, mu_e) [exaggerated kT] --")
    kT_big = 0.3/k0**2; th = 0.7; o = tm_interface(th, k0, eps1, kT_big, -kL)
    mu_e = o['mu_e']; n2 = eps1*mu_e; kzv = k0*np.cos(th); kz2 = np.sqrt(n2*k0**2 - (k0*np.sin(th))**2)
    r_fresnel = (eps1*kzv - kz2)/(eps1*kzv + kz2)
    print(f"Fresnel r={r_fresnel:.6f} ; variational r={o['r'].real:.6f}")
    print("-- with the SAME bulk functional, imposing continuity of B/mu0 instead of Ht gives (jump_field='B/mu0'):")
    o2 = tm_interface(th, k0, eps1, kT_big, -kL, jump_field='B/mu0'); print(f"   R+T = {o2['R']+o2['T']:.6f}  (mu_e = {mu_e:.3f})")

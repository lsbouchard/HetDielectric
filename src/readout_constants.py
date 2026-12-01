"""Quadrature for the frozen and time-averaged broad-source constants (b=2)."""
import numpy as np
from scipy import integrate, special
from source_quadrature import enclosed_gaussian

def F(y):
    return enclosed_gaussian(y)

def h_phi(y):   # w=1
    return F(y)/(4*np.sqrt(2*np.pi)*y**4)
def h_U(y):
    return F(y)**2/(4*np.sqrt(np.pi)*y**4)

# normalisation
for name, h in (("phi", h_phi), ("U", h_U)):
    val = integrate.quad(lambda y: 4*np.pi*y**2*h(y), 0, np.inf, limit=200)[0]
    print(f"int h_{name} d^3r = {val:.8f}")

# Fourier transforms H(t) = int h(r) e^{-i q.r} d^3r = 4 pi int r^2 h(r) sin(tr)/(tr) dr  (w = 1)
def H(t, h):
    if t == 0: return 1.0
    f = lambda y: 4*np.pi*y**2*h(y)*np.sin(t*y)/(t*y)
    # split at oscillation scale
    val = integrate.quad(f, 0, 30, limit=400)[0]
    # tail: for y>30 F->1 (phi) so h_phi ~ 1/(4 sqrt(2pi) y^4); integrate tail analytically-ish by quad with oscillatory weight
    tail = integrate.quad(lambda y: 4*np.pi*y**2*h(y)/(t*y), 30, np.inf, weight='sin', wvar=t, limit=400)[0]
    return val + tail

ts = np.array([0.5, 1, 2, 5, 10, 20, 40])
print("\n t     H_phi(t)     1/(3t^2)      H_U(t)")
for t in ts:
    print(f"{t:5.1f}  {H(t,h_phi):.6e}  {1/(3*t**2):.6e}  {H(t,h_U):.6e}")

# tabulate H on a grid for the variance integrals
tgrid = np.concatenate([np.linspace(1e-3, 8, 800), np.linspace(8.02, 60, 1300)])
Hphi = np.array([H(t, h_phi) for t in tgrid]); HU = np.array([H(t, h_U) for t in tgrid])
def Hi(t, tab):
    # interpolation with asymptotic tails
    out = np.interp(t, tgrid, tab)
    big = t > tgrid[-1]
    if tab is Hphi: out[big] = 1/(3*t[big]**2)
    else: out[big] = 0.0
    out[t < tgrid[0]] = 1.0
    return out

# constants of the broad-source asymptotes for b = 2: I_b = int t^2 [H(t)-H(bt)]^2 dt  (finite Chat(0): Var D -> Chat(0) I_b/(2 pi^2 w^3))
#                                                      K_b = int [H(t)-H(bt)]^2 dt      (time-averaged: Var D_T -> Chat(0) K_b/(pi^2 D T w))
print("\nconstants (b=2):")
t = np.linspace(1e-4, 4000, 4000000)
for tab, lab in ((Hphi, "point"), (HU, "self-energy")):
    dH = Hi(t, tab) - Hi(2*t, tab)
    I2 = np.trapezoid(t**2*dH**2, t); K2 = np.trapezoid(dH**2, t)
    print(f"  {lab:12s}: I_2 = {I2:.5f}, K_2 = {K2:.5f}")

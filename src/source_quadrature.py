"""Infinite-space perturbative source quadratures; importing does no work.

These coefficients are not finite-contrast or finite-box simulation results.
The regularized spectra have q xi <= 3 pi and variance sigma**2.
"""
import numpy as np
from scipy import integrate, special
from source_statistics import angular_J


def enclosed_gaussian(y):
    y = np.asarray(y)
    exact = special.erf(y/np.sqrt(2))-np.sqrt(2/np.pi)*y*np.exp(-y*y/2)
    series = np.sqrt(2/np.pi)*y**3*(1/3-y*y/10+y**4/56-y**6/432)
    return np.where(abs(y)<.01, series, exact)


def h_phi(y):
    return enclosed_gaussian(y)/(4*np.sqrt(2*np.pi)*y**4)


def h_U(y):
    return enclosed_gaussian(y)**2/(4*np.sqrt(np.pi)*y**4)


def transform(t, h):
    if t == 0:
        return 1.0
    val = integrate.quad(lambda y: 4*np.pi*y*y*h(y)*np.sinc(t*y/np.pi),
                         0, 30, limit=400)[0]
    val += integrate.quad(lambda y: 4*np.pi*y*h(y)/t, 30, np.inf,
                          weight='sin', wvar=t, limit=400)[0]
    return val


class SourceQuadrature:
    def __init__(self, sigma=.1, b=2.):
        if not 0 < sigma < 1 or not b > 1:
            raise ValueError('Require weak positive contrast and b > 1')
        self.sigma, self.b = sigma, b
        self.q = np.linspace(1e-5, 3*np.pi, 8001)
        self.tgrid = np.concatenate([np.linspace(1e-3, 8, 400),
                                     np.linspace(8.02, 80, 800)])
        self.tables = {'phi': np.array([transform(t,h_phi) for t in self.tgrid]),
                       'U': np.array([transform(t,h_U) for t in self.tgrid])}
        q = self.q
        self.spectra = {}
        for name, shape in (('OZ',1/(1+q*q)),('HU',q*q*np.exp(-q*q/2))):
            norm = np.trapezoid(q*q*shape,q)/(2*np.pi**2)
            self.spectra[name] = sigma*sigma*shape/norm
        self.ks = np.logspace(-4,np.log10(60),500)
        self.Qtab = {n: np.array([np.trapezoid(q*q*C*angular_J(k/q),q)/(24*np.pi**2)
                                 for k in self.ks]) for n,C in self.spectra.items()}
        self.t = np.linspace(1e-6,12,24001)

    def H(self, t, readout):
        t = np.asarray(t)
        out = np.interp(t,self.tgrid,self.tables[readout])
        tail = 1/(3*np.maximum(t,1e-100)**2) if readout == 'phi' else np.zeros_like(t)
        out = np.where(t>self.tgrid[-1],tail,out)
        return np.where(t<self.tgrid[0],1.,out)

    def Q(self, k, name):
        k = np.asarray(k)
        out = np.interp(np.log(k),np.log(self.ks),self.Qtab[name])
        return np.where(k<self.ks[0],self.Qtab[name][0]*(k/self.ks[0])**2,out)

    def mean(self, w, name, readout):
        t = self.t
        if readout == 'phi':
            prefactor,weight = 2*np.sqrt(2/np.pi),np.exp(-t*t/2)
        else:
            prefactor,weight = 4/np.sqrt(np.pi),np.exp(-t*t)
        def at_width(ww):
            return prefactor*np.trapezoid(weight*self.Q(t/ww,name),t)
        return at_width(w)-at_width(self.b*w)

    def variance(self, w, name, readout):
        q = self.q
        B = self.H(q*w,readout)-self.H(q*self.b*w,readout)
        return np.trapezoid(q*q*self.spectra[name]*B*B,q)/(2*np.pi**2)

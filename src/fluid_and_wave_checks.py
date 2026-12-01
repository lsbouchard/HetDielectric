"""Cutoff OZ fluid example, radiative normalization, and slab standing roots."""
import numpy as np
from scipy.integrate import quad


def main():
    # Quasistatic example. With length in metres, C0 = g^2 S(0)/n and
    # S(0) = (xi/xi0)^2. Infer Qc from the stipulated value of f_Q.
    g, density, xi0, xi, fq = .22, 5e27, .3e-9, 10e-9, .94
    C0 = g**2 * (xi/xi0)**2 / density
    cutoff = np.tan(np.pi*fq/2)
    integrated_lambda = (C0/xi)/(2*np.pi**2)*quad(lambda u: 1/(1+u*u),0.,cutoff)[0]
    np.testing.assert_allclose(integrated_lambda, C0*fq/(4*np.pi*xi), rtol=1e-12, atol=0.)
    for w in [1e-6,1e-7]:
        ratio = .112*fq*np.sqrt(C0/(xi**2*w))
        print(f"Regularized OZ: w={w:.3g} m; point ratio={ratio:.8g}")

    # Radiation-shell radial delta produces k_m/2. The xx polarization
    # projector is 1 - sin(theta)^2 cos(phi)^2 for a fixed x axis.
    angular = quad(lambda u: quad(lambda phi: 1-(1-u*u)*np.cos(phi)**2,
                                  0.,2*np.pi)[0],-1.,1.)[0]
    shell = np.pi*.5*angular/(2*np.pi)**3
    np.testing.assert_allclose(shell, 1/(6*np.pi), rtol=1e-13)
    print(f"Rayleigh shell prefactor after dividing by k_m: {shell:.12g}")

    # Negative longitudinal coefficient in the Appendix G example.
    lam, depth = 1.5e-6, 1e-6
    m = np.arange(1,7)
    roots = np.sqrt(2.25/.1-(m*lam/(2*depth))**2)
    print("Longitudinal standing roots kx/k0:", *[f"{x:.2f}" for x in roots])
    print("Upper transverse cutoff kT/k0:", np.sqrt(2.25/(1-.1)))


if __name__ == '__main__':
    main()

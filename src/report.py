"""Print the numerical design and grid checks and produce Table II in percent."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad


def read(name):
    return json.loads((out / name / "summary.json").read_text())


out = Path(sys.argv[1])
c = read("optimum")["constants"]
a0 = (2*np.pi)**1.5
A0 = a0 * c["I_U"] / (2*np.pi**2)
for eta in (0., .0001, .01, .3, 1.):
    spectrum = lambda p: a0*((1-eta)*p*p/3+eta)*np.exp(-p*p/2)
    norm = quad(lambda p: p*p*spectrum(p), 0., np.inf)[0] / (2*np.pi**2)
    square = quad(lambda p: p*p*spectrum(p)**2, 0., np.inf)[0] / (2*np.pi**2)
    np.testing.assert_allclose(norm, 1., atol=2e-12)
    np.testing.assert_allclose(square, np.pi**1.5*(5/12+eta/6+5*eta**2/12), atol=2e-12)
sigma = .1
width = c["y_star"]/sigma
r_opt = c["R_star_prefactor"]*np.sqrt(sigma)
r_point = c["point_R_over_sigma"]*sigma
print("w*/xi, optimal ratio, eta_c/sigma^2:", width, r_opt, c["B"]/A0)
print("Optimal normalized mean:", c["mu"]*sigma**2/width**2)
print("Independent observations for one SE (optimal, point):", 1/r_opt**2, 1/r_point**2)
coarse, fine = read("matched"), read("fine")
print("Matched solves:", coarse["solves"] + fine["new_solves"])
print("Maximum recomputed relative residual:", max(coarse["max_true_residual"],fine["max_true_residual"]))
with (out/"table_II.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["grid_low","grid_high","point_pct","point_even_pct","energy_pct","energy_even_pct"])
    for a,b in zip(fine["readouts"]["phi"]["refinements"], fine["readouts"]["U"]["refinements"]):
        assert a["grids"] == b["grids"]
        writer.writerow([*a["grids"],*(100*r[k] for r in (a,b) for k in ("relative_RMS_change","relative_even_RMS_change"))])

# Nonlocal electromagnetic response from microstructural fluctuations

In a heterogeneous dielectric, the same fluctuations that produce a nonlocal mean response also make individual measurements vary. The paper asks when that mean signal can be distinguished from the variation between samples. It compares two ways of probing the same material with charge distributions of different widths: measuring the potential at the center and measuring the charging energy of the whole distribution. For broad sources, the point measurement approaches a signal-to-fluctuation ratio independent of the source profile under the paper’s assumptions. For the charging measurement, the model with quadratically suppressed long-wavelength disorder instead predicts an optimal source width.

## Reproduce the calculations

From the repository root on macOS or Linux, run:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh reproduce.sh
```

The default run reanalyzes the five deposited sets of paired random-medium observations in `data/`. It also runs the continuum quadratures, matched-grid electrostatic solves, fluctuation-coefficient checks, and interface and slab calculations. The four manuscript figures are written to `output/figures/`; the two numerical tables are `output/table_I.csv` and `output/table_II.csv`.

To regenerate the archived observations from their original seeds and compare them with the deposited data, run the optional, longer calculation (710 pairs; 3,740 source solves):

```sh
sh reproduce.sh regenerate-ensembles
```

## Cite the paper

Louis-S. Bouchard, “Nonlocal electromagnetic response from microstructural fluctuations,” accepted for publication in *Waves in Random and Complex Media*.

```bibtex
@article{BouchardNonlocalResponse,
  author  = {Bouchard, Louis-S.},
  title   = {Nonlocal electromagnetic response from microstructural fluctuations},
  journal = {Waves in Random and Complex Media},
  note    = {Accepted for publication}
}
```

"""Tabulate Table I, finite-box checks, and Figure 3 from paired observations.

CSV means are in units of 1e-5 and variances in units of 1e-6, as in
Table I. Keep complete precision in the CSV; round only for publication.
"""
import argparse
import csv
from pathlib import Path

from make_fig_resolve import render
from source_quadrature import SourceQuadrature
from source_statistics import load_runs, pair_summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--outdir', required=True, type=Path)
    out = cli.parse_args().outdir
    out.mkdir(parents=True, exist_ok=True)
    theory = SourceQuadrature()
    rows = []
    for tags, spec in [('OZ96+OZ96b','OZ'), ('HU96','HU'), ('OZ64','OZ'), ('OZ128','OZ')]:
        run = load_runs(tags)
        for w in run['ws']:
            if 2*w not in run['ws']:
                continue
            for readout in ('phi','U'):
                xa, xb = (run[f'X0{readout}_{v}'] for v in (w,2*w))
                diff = run[f'X{readout}_{w}']/xa - run[f'X{readout}_{2*w}']/xb
                stats = pair_summary(diff)
                m2 = run[f'X2{readout}_{w}']/xa - run[f'X2{readout}_{2*w}']/xb
                v1 = float(run[f'Var1{readout}_{w}_{2*w}'])
                rows.append(dict(
                    spectrum=spec, grid=int(run['N']), pairs=run['nreal'], w_over_xi=w, readout=readout,
                    mean=1e5*stats['mean'], mean_se=1e5*stats['mean_SE'], mean_lattice=1e5*m2,
                    mean_infinite=1e5*theory.mean(w,spec,readout),
                    variance=1e6*stats['variance'], variance_se=1e6*stats['variance_SE'],
                    variance_lattice=1e6*v1, variance_infinite=1e6*theory.variance(w,spec,readout),
                    even_over_first=stats['even_variance']/v1,
                ))
    for filename, subset in [('table_I.csv',rows[:8]), ('finite_boxes.csv',rows)]:
        with (out/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(subset)
    render(theory, out/'fig4_resolve.pdf')


if __name__ == '__main__':
    main()

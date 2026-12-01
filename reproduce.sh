#!/bin/sh
# Default: reproduce the paper from its five deposited sets of raw paired
# readouts. regenerate-ensembles: rerun all 710 pairs (3,740 source
# solves including the two signs and widths) and compare with those readouts.
# The latter is optional, substantially slower, and resumes after interruption.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=${HET_OUTPUT:-"$root/output"}
mkdir -p "$out"
out=$(CDPATH= cd -- "$out" && pwd)
src="$root/src"
p=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$out/.matplotlib"
case "${1:-paper}" in
  regenerate-ensembles)
    mkdir -p "$out/ensembles"
    cd "$out/ensembles"
    "$p" "$src/source_realizations.py" 96 3 150 .1 OZ OZ96 1,2,4 7
    "$p" "$src/source_realizations.py" 96 3 150 .1 OZ OZ96b 1,2,4 11
    "$p" "$src/source_realizations.py" 96 3 150 .1 HU2 HU96 1,2,4 7
    "$p" "$src/source_realizations.py" 64 3 200 .1 OZ OZ64 1,2 21
    "$p" "$src/source_realizations.py" 128 3 60 .1 OZ OZ128 2,4 31
    "$p" "$src/compare_ensembles.py" "$root/data" "$out/ensembles"
    exit ;;
  paper) ;;
  *) echo "Usage: sh reproduce.sh [paper|regenerate-ensembles]" >&2; exit 2 ;;
esac
cd "$src"
mkdir -p "$out/figures"
"$p" dense_source_figure.py --outdir "$out/dense"
"$p" optimal_charging.py --outdir "$out/optimum"
"$p" publication_figures.py --quadrature "$out/dense" --optimum "$out/optimum/summary.json" --outdir "$out/design_figures"
"$p" periodic_sources.py --outdir "$out/periodic"
"$p" quadratic_statistics.py --outdir "$out/quadratic" --samples 4096
"$p" fourth_order_statistics.py --outdir "$out/fourth"
"$p" short_source_checks.py --outdir "$out/matched"
"$p" refined_source_checks.py --outdir "$out/fine" --reference "$out/matched"
"$p" readout_constants.py > "$out/readout_constants.txt"
"$p" fluid_and_wave_checks.py > "$out/fluid_and_wave_checks.txt"
"$p" interface_tm.py > "$out/interface.txt"
"$p" slab_tm.py > "$out/slab.txt"
"$p" make_slab_figure.py --outdir "$out/slab"
"$p" report.py "$out" > "$out/design_and_grid.txt"
cp "$out/design_figures/fig_general_sources.pdf" "$out/design_figures/fig_optimal_charging.pdf" "$out/periodic/fig4_resolve.pdf" "$out/slab/fig2_slab.pdf" "$out/figures/"
cp "$out/periodic/table_I.csv" "$out/table_I.csv"
echo "Four figures: $out/figures; tables: $out/table_I.csv, $out/table_II.csv"

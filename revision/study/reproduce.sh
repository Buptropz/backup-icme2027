#!/usr/bin/env bash
# Run from any directory. "summary" reads archived records. "full" recomputes them.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-3}"
PYTHON="${PYTHON:-python3}"
mkdir -p results paper cache
run_study() {
    printf '\n[%s] %s\n' "$(date -u '+%F %T UTC')" "$*"
    "$PYTHON" -u "study/$1.py" "${@:2}"
}
case "${1:-summary}" in
  full)
    run_study test_checks -v
    run_study test_revision -v
    run_study fetch
    run_study check_data
    run_study experiment
    run_study experiment --groups feats --nets ViT-B-16 --ks 2 4 --heads gda
    run_study measure
    run_study measure --raw --name raw
    run_study frontier --histograms
    run_study path
    run_study order
    run_study recheck
    run_study similarity
    run_study contrasts
    run_study camera
    run_study dated_images clear camera --device "${IMAGE_DEVICE:-cpu}"
    run_study dated
    run_study case_pair
    run_study repeat
    run_study fixed_threshold --fit
    ;;
  cpu)
    run_study fetch
    run_study experiment --device cpu --groups feats --heads blend ridge --nets ViT-B-16 ViT-L-14 SigLIP2-B-16 --out cache/independent
    run_study measure --src cache/independent --name ../cache/repeated
    run_study devices
    exit 0
    ;;
  summary) ;;
  *) echo 'Use summary, full or cpu' >&2; exit 2 ;;
esac
run_study report
run_study frontier
run_study analysis
run_study figures
if [ "${1:-summary}" != full ]; then run_study fixed_threshold; fi
if [ "${1:-summary}" = full ]; then run_study verify_lp; fi

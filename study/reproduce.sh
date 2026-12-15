#!/usr/bin/env bash
# Run from the artifact root. Set PYTHON if python3 is not the desired interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PYTHON="${PYTHON:-python3}"
mkdir -p results paper cache
case "${1:-summary}" in
  full)
    "$PYTHON" study/test_checks.py -v
    "$PYTHON" study/fetch.py
    "$PYTHON" study/check_data.py
    "$PYTHON" study/experiment.py
    "$PYTHON" study/experiment.py --groups feats --nets ViT-B-16 --ks 2 4 --heads gda
    "$PYTHON" study/experiment.py --groups feats --nets ViT-B-16 --histories 64 --draws 32 --heads blend ridge --out cache/more
    "$PYTHON" study/measure.py
    "$PYTHON" study/measure.py --raw --name raw
    "$PYTHON" study/measure.py --src cache/more --name more
    "$PYTHON" study/path.py
    "$PYTHON" study/order.py
    "$PYTHON" study/recheck.py
    ;;
  summary) ;;
  *) echo "Use summary or full" >&2; exit 2 ;;
esac
"$PYTHON" study/report.py
"$PYTHON" study/figures.py

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
if [[ -z ${VIRTUAL_ENV:-} && -x .venv/bin/python ]]; then source .venv/bin/activate; fi
exec "${PYTHON:-python}" -m src.repro.run search "$@"

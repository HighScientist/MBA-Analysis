#!/usr/bin/env bash
# Cria o ambiente conda e instala o pacote em modo editável.
set -euo pipefail
conda env create -f environment.yml
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate egfr-qsar
pip install -e .
pre-commit install
python -c "import egfr_qsar; print('egfr_qsar', egfr_qsar.__version__, 'OK')"

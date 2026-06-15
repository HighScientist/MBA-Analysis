#!/usr/bin/env bash
# Executa o pipeline Snakemake completo com ambientes conda isolados por regra.
set -euo pipefail
CORES="${1:-all}"
snakemake --use-conda --cores "$CORES" --printshellcmds
echo "Pipeline concluído. Veja reports/ e models/."

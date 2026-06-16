#!/usr/bin/env bash
# Pipeline completo, resiliente e observável (sem `conda run` para evitar buffer).
# Ordem: modelagem (40 combos, --resume) -> SHAP -> notebooks 01-08 -> docx.
set -uo pipefail

PROJ="/mnt/c/Users/AryelBezerra/Documents/MBA"
cd "$PROJ"
PY="/home/aryelbezerra/miniconda3/envs/egfr-qsar/bin/python"
JUP="/home/aryelbezerra/miniconda3/envs/egfr-qsar/bin/jupyter"
TIMEOUT=7200

log(){ echo "=== $* | $(date +%T) ==="; }

log "PIPELINE START"

log "STAGE 1: MODELING (nested CV, 40 combos, resume)"
"$PY" -u scripts/run_partial_modeling.py --resume
log "STAGE 1 DONE (cv jsons: $(ls reports/tables/*_cv.json 2>/dev/null | wc -l))"

log "STAGE 2: SHAP"
"$PY" -u scripts/run_shap.py || log "SHAP WARN (continuo)"
log "STAGE 2 DONE"

log "STAGE 3: NOTEBOOKS 01-08"
for nb in 01_data_acquisition_chembl 02_data_curation_standardization \
          03_exploratory_data_analysis 04_molecular_descriptors_fingerprints \
          05_classification_modeling 06_regression_modeling \
          07_model_comparison_statistics 08_shap_interpretability; do
  log "NB $nb START"
  if "$JUP" nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=$TIMEOUT "notebooks/${nb}.ipynb"; then
    log "NB $nb OK"
  else
    log "NB $nb FAIL"
  fi
done
log "STAGE 3 DONE"

log "STAGE 4: DOCX"
"$PY" -u scripts/generate_results_doc.py
log "STAGE 4 DONE"

log "PIPELINE DONE"

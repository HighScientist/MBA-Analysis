"""Script Snakemake: treino + nested CV de um (tarefa × representação × algoritmo).

Salva o modelo final (ajustado em todo o conjunto via melhores hiperparâmetros
do GridSearch sobre os dados completos) e os escores por fold externo (JSON).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from egfr_qsar.modeling import (  # noqa: E402
    build_classifier,
    build_regressor,
    get_param_grid,
    nested_cross_validate,
)
from egfr_qsar.utils.io import ensure_dir, save_model  # noqa: E402
from egfr_qsar.utils.seeds import set_global_seed  # noqa: E402

snakemake = snakemake  # type: ignore  # noqa: F821

seed = snakemake.config["seed"]
set_global_seed(seed)

task = snakemake.wildcards.task
rep = snakemake.wildcards.rep
model_name = snakemake.wildcards.model
mcfg = snakemake.config["modeling"]

data = pd.read_parquet(str(snakemake.input.descriptors))
meta_cols = ["inchikey", "smiles", "pIC50", "active"]
X = data.drop(columns=meta_cols)

# Fingerprints binários não exigem escalonamento.
scale = rep not in {"ecfp4", "maccs"}

if task == "classification":
    y = data["active"].to_numpy()
    estimator = build_classifier(model_name, scale=scale, seed=seed)
    scoring = mcfg["scoring"]["classification"]
else:
    y = data["pIC50"].to_numpy()
    estimator = build_regressor(model_name, scale=scale, seed=seed)
    scoring = mcfg["scoring"]["regression"]

result = nested_cross_validate(
    estimator,
    get_param_grid(model_name),
    X,
    y,
    task=task,
    outer_folds=mcfg["nested_cv"]["outer_folds"],
    inner_folds=mcfg["nested_cv"]["inner_folds"],
    scoring=scoring,
    seed=seed,
)

# Ajuste final do estimador em todo o conjunto (para SHAP/uso futuro).
estimator.fit(X, y)
ensure_dir(snakemake.output.model)
save_model(estimator, str(snakemake.output.model))

payload = {
    "task": task,
    "representation": rep,
    "model": model_name,
    "n_samples": int(len(X)),
    "n_features": int(X.shape[1]),
    **result,
}
ensure_dir(snakemake.output.cv)
with open(str(snakemake.output.cv), "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, default=float)

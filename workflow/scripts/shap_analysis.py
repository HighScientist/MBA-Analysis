"""Script Snakemake: interpretabilidade SHAP dos melhores modelos por tarefa.

Seleciona, a partir da tabela de comparação, o melhor modelo de cada tarefa
(maior AUC-ROC / maior R²), recarrega o modelo e o conjunto de descritores
correspondente, calcula valores SHAP e salva summary plot + ranking de
descritores. Produz um flag-file para sinalizar conclusão ao Snakemake.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from egfr_qsar.interpretability import compute_shap_values, top_features  # noqa: E402
from egfr_qsar.utils.io import load_model  # noqa: E402
from egfr_qsar.utils.seeds import set_global_seed  # noqa: E402

snakemake = snakemake  # type: ignore  # noqa: F821

seed = snakemake.config["seed"]
set_global_seed(seed)
icfg = snakemake.config["interpretability"]
figures_dir = Path(icfg["figures_dir"])
figures_dir.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(str(snakemake.input.comparison))
primary = {"classification": "mean_roc_auc", "regression": "mean_r2"}
meta_cols = ["inchikey", "smiles", "pIC50", "active"]

for task, metric in primary.items():
    subset = summary[summary["task"] == task]
    if subset.empty:
        continue
    best = subset.loc[subset[metric].idxmax()]
    rep, model_name = best["representation"], best["model"]

    model = load_model(f"models/{task}/{rep}__{model_name}.joblib")
    data = pd.read_parquet(f"data/processed/{rep}.parquet")
    X = data.drop(columns=meta_cols)

    shap_values = compute_shap_values(
        model, X, model_name,
        background_size=icfg["kernel_background_size"], seed=seed,
    )
    ranking = top_features(shap_values, list(X.columns), top_n=icfg["top_n_features"])
    ranking.to_csv(figures_dir.parent / "tables" / f"shap_top_{task}.csv", index=False)

    ax = ranking.plot.barh(x="feature", y="mean_abs_shap", legend=False, figsize=(8, 6))
    ax.invert_yaxis()
    ax.set_xlabel("|SHAP| médio")
    ax.set_title(f"Top descritores — {task} ({rep} / {model_name})")
    plt.tight_layout()
    plt.savefig(figures_dir / f"shap_top_{task}.png", dpi=200)
    plt.close()

Path(str(snakemake.output.flag)).write_text("ok\n", encoding="utf-8")

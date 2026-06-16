"""Interpretabilidade SHAP standalone para os melhores modelos de árvore.

Versão sem dependência do objeto ``snakemake`` (espelha
``workflow/scripts/shap_analysis.py``). Para manter o custo tratável e o
explainer exato, seleciona o melhor modelo *baseado em árvore* (Random Forest
ou XGBoost) por tarefa — TreeExplainer é exato e rápido, ao contrário do
KernelExplainer (custoso em n ~ 10k). Salva ranking (CSV) e summary/bar plot.

Uso:
    python scripts/run_shap.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egfr_qsar.interpretability import compute_shap_values, top_features  # noqa: E402
from egfr_qsar.utils import load_config, get_logger  # noqa: E402
from egfr_qsar.utils.io import load_model  # noqa: E402
from egfr_qsar.utils.seeds import set_global_seed  # noqa: E402

logger = get_logger("run_shap")

TREE_MODELS = {"random_forest", "xgboost"}
META_COLS = ["inchikey", "smiles", "pIC50", "active"]


def main() -> None:
    cfg = load_config(str(ROOT / "config" / "config.yaml"))
    set_global_seed(cfg.seed)
    icfg = cfg.interpretability
    figures_dir = ROOT / "reports" / "figures"
    tables_dir = ROOT / "reports" / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(tables_dir / "model_comparison.csv")
    primary = {"classification": "mean_roc_auc", "regression": "mean_r2"}

    for task, metric in primary.items():
        subset = summary[(summary["task"] == task) & (summary["model"].isin(TREE_MODELS))]
        if subset.empty:
            logger.warning("Sem modelo de árvore para %s; SHAP omitido.", task)
            continue
        best = subset.loc[subset[metric].idxmax()]
        rep, model_name = best["representation"], best["model"]
        logger.info("SHAP %s: melhor árvore = %s / %s (%s=%.4f)",
                    task, rep, model_name, metric, best[metric])

        model = load_model(str(ROOT / "models" / task / f"{rep}__{model_name}.joblib"))
        data = pd.read_parquet(ROOT / "data" / "processed" / f"{rep}.parquet")
        X = data.drop(columns=[c for c in META_COLS if c in data.columns])

        shap_values = compute_shap_values(
            model, X, model_name,
            background_size=icfg.kernel_background_size, seed=cfg.seed,
        )
        ranking = top_features(shap_values, list(X.columns), top_n=icfg.top_n_features)
        ranking.to_csv(tables_dir / f"shap_top_{task}.csv", index=False)

        ax = ranking.plot.barh(x="feature", y="mean_abs_shap", legend=False, figsize=(8, 6))
        ax.invert_yaxis()
        ax.set_xlabel("|SHAP| médio")
        ax.set_title(f"Top descritores — {task} ({rep} / {model_name})")
        plt.tight_layout()
        plt.savefig(figures_dir / f"shap_top_{task}.png", dpi=200)
        plt.close()
        print(f"DONE shap {task}: {rep}/{model_name} -> shap_top_{task}.csv/.png", flush=True)

    (figures_dir / "shap_done.flag").write_text("ok\n", encoding="utf-8")
    print("ALL SHAP DONE", flush=True)


if __name__ == "__main__":
    main()

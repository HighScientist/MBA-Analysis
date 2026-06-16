"""Executa a modelagem parcial (nested CV) para o subconjunto tratável de algoritmos.

Para os Resultados Parciais do TCC, roda todas as representações moleculares
cruzadas com os algoritmos computacionalmente tratáveis no dataset completo
(SVM/SVR são excluídos por inviabilidade de tempo em n ~ 10k; ficam pendentes
para a versão final). Gera os mesmos artefatos que ``workflow/scripts/train_model.py``:
um JSON de nested CV por combinação, o modelo final serializado, a tabela de
comparação consolidada e os testes de Wilcoxon/Bonferroni por tarefa.

Uso:
    python scripts/run_partial_modeling.py [--config config/config.yaml] [--resume]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egfr_qsar.modeling import (  # noqa: E402
    build_classifier,
    build_regressor,
    get_param_grid,
    nested_cross_validate,
    wilcoxon_bonferroni,
)
from egfr_qsar.utils import load_config, set_global_seed, get_logger  # noqa: E402
from egfr_qsar.utils.io import ensure_dir, save_model  # noqa: E402

logger = get_logger("partial_modeling")

# Algoritmos tratáveis no dataset completo (SVM/SVR omitidos por custo).
CLASSIFIERS = ["random_forest", "xgboost", "knn", "naive_bayes"]
REGRESSORS = ["random_forest", "xgboost", "ridge", "lasso"]

META_COLS = ["inchikey", "smiles", "pIC50", "active"]


def _run_one(task: str, rep: str, model_name: str, cfg, *, resume: bool) -> dict | None:
    cv_path = ROOT / "reports" / "tables" / f"{task}__{rep}__{model_name}_cv.json"
    model_path = ROOT / "models" / task / f"{rep}__{model_name}.joblib"
    if resume and cv_path.exists():
        logger.info("[skip] %s já existe", cv_path.name)
        with open(cv_path, encoding="utf-8") as fh:
            return json.load(fh)

    data = pd.read_parquet(ROOT / "data" / "processed" / f"{rep}.parquet")
    X = data.drop(columns=[c for c in META_COLS if c in data.columns])
    scale = rep not in {"ecfp4", "maccs"}
    seed = cfg.seed
    mcfg = cfg.modeling

    if task == "classification":
        y = data["active"].to_numpy()
        estimator = build_classifier(model_name, scale=scale, seed=seed)
        scoring = mcfg.scoring.classification
    else:
        y = data["pIC50"].to_numpy()
        estimator = build_regressor(model_name, scale=scale, seed=seed)
        scoring = mcfg.scoring.regression

    t0 = time.time()
    result = nested_cross_validate(
        estimator,
        get_param_grid(model_name),
        X,
        y,
        task=task,
        outer_folds=mcfg.nested_cv.outer_folds,
        inner_folds=mcfg.nested_cv.inner_folds,
        scoring=scoring,
        seed=seed,
    )
    estimator.fit(X, y)
    ensure_dir(str(model_path))
    save_model(estimator, str(model_path))

    payload = {
        "task": task,
        "representation": rep,
        "model": model_name,
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        **result,
    }
    ensure_dir(str(cv_path))
    with open(cv_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=float)

    elapsed = time.time() - t0
    primary = result["mean"].get("roc_auc" if task == "classification" else "r2")
    print(
        f"DONE {task} {rep} {model_name} {elapsed:.0f}s "
        f"primary={primary:.4f}",
        flush=True,
    )
    return payload


def _consolidate() -> None:
    """Replica a lógica de compare_models.py sobre todos os JSON disponíveis."""
    primary = {"classification": "roc_auc", "regression": "r2"}
    summary_rows: list[dict] = []
    fold_scores: dict[str, dict[str, np.ndarray]] = {
        "classification": {},
        "regression": {},
    }
    for path in sorted((ROOT / "reports" / "tables").glob("*_cv.json")):
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        task = payload["task"]
        key = f"{payload['representation']}__{payload['model']}"
        metric = primary[task]
        row = {
            "task": task,
            "representation": payload["representation"],
            "model": payload["model"],
            "n_samples": payload["n_samples"],
            "n_features": payload["n_features"],
        }
        row.update({f"mean_{k}": v for k, v in payload["mean"].items()})
        row.update({f"std_{k}": v for k, v in payload["std"].items()})
        summary_rows.append(row)
        fold_scores[task][key] = np.array(
            [fm[metric] for fm in payload["fold_metrics"]]
        )

    out_dir = ROOT / "reports" / "tables"
    summary = pd.DataFrame(summary_rows).sort_values(
        ["task", "representation", "model"]
    )
    summary.to_csv(out_dir / "model_comparison.csv", index=False)
    print(f"DONE model_comparison.csv ({len(summary)} linhas)", flush=True)

    for task, scores in fold_scores.items():
        if len(scores) >= 2:
            comp = wilcoxon_bonferroni(scores, alpha=0.05)
            comp.insert(0, "task", task)
            comp.to_csv(out_dir / f"wilcoxon_{task}.csv", index=False)
            print(f"DONE wilcoxon_{task}.csv ({len(comp)} pares)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Modelagem parcial (nested CV)")
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Pula combinações cujo JSON de CV já existe.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg.seed)

    reps = list(cfg.descriptors.representations)
    combos = [("classification", r, m) for r in reps for m in CLASSIFIERS]
    combos += [("regression", r, m) for r in reps for m in REGRESSORS]
    print(f"Total de combinações: {len(combos)} (SVM/SVR excluídos)", flush=True)

    for i, (task, rep, model_name) in enumerate(combos, start=1):
        print(f"[{i}/{len(combos)}] {task} {rep} {model_name}", flush=True)
        try:
            _run_one(task, rep, model_name, cfg, resume=args.resume)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR {task} {rep} {model_name}: {exc}", flush=True)
            logger.exception("Falha em %s %s %s", task, rep, model_name)

    _consolidate()
    print("ALL MODELING DONE", flush=True)


if __name__ == "__main__":
    main()

"""Validação cruzada aninhada (nested CV) para QSAR.

A nested CV separa a seleção de hiperparâmetros (loop interno) da estimativa de
desempenho (loop externo), evitando vazamento de informação e fornecendo uma
estimativa quase não-enviesada do erro de generalização (Subramanian et al.,
2016; Ji et al., 2022). Retorna os escores por fold externo, usados depois na
comparação estatística entre modelos.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

from egfr_qsar.modeling.metrics import classification_metrics, regression_metrics
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def nested_cross_validate(
    estimator: Any,  # noqa: ANN401
    param_grid: dict[str, list[Any]],
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    task: str = "classification",
    outer_folds: int = 5,
    inner_folds: int = 5,
    scoring: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Executa nested CV e retorna escores por fold externo.

    Parameters
    ----------
    estimator : sklearn estimator/Pipeline
        Estimador base (será clonado a cada fold).
    param_grid : dict
        Grade de hiperparâmetros para o ``GridSearchCV`` interno.
    X : pandas.DataFrame
        Matriz de atributos.
    y : numpy.ndarray
        Vetor-alvo.
    task : str, optional
        ``classification`` ou ``regression``.
    outer_folds, inner_folds : int, optional
        Número de folds externos e internos.
    scoring : str | None, optional
        Métrica de seleção interna (ex.: ``roc_auc``, ``r2``).
    seed : int, optional
        Semente dos splits.

    Returns
    -------
    dict
        ``fold_metrics`` (lista de dicts), ``mean``, ``std`` e
        ``best_params`` por fold.

    Raises
    ------
    ValueError
        Se ``task`` for inválido.
    """
    if task not in {"classification", "regression"}:
        raise ValueError("task deve ser 'classification' ou 'regression'.")

    if task == "classification":
        outer = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
        inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
        scoring = scoring or "roc_auc"
    else:
        outer = KFold(n_splits=outer_folds, shuffle=True, random_state=seed)
        inner = KFold(n_splits=inner_folds, shuffle=True, random_state=seed)
        scoring = scoring or "r2"

    fold_metrics: list[dict[str, float]] = []
    best_params: list[dict[str, Any]] = []
    X_values = X.reset_index(drop=True)
    y = np.asarray(y)

    for k, (tr_idx, te_idx) in enumerate(outer.split(X_values, y), start=1):
        X_tr, X_te = X_values.iloc[tr_idx], X_values.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        search = GridSearchCV(
            clone(estimator),
            param_grid=param_grid,
            scoring=scoring,
            cv=inner,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        best_params.append(search.best_params_)

        if task == "classification":
            y_hat = best.predict(X_te)
            proba = (
                best.predict_proba(X_te)[:, 1]
                if hasattr(best, "predict_proba")
                else None
            )
            fold_metrics.append(classification_metrics(y_te, y_hat, proba))
        else:
            y_hat = best.predict(X_te)
            fold_metrics.append(regression_metrics(y_te, y_hat))

        logger.info("Fold externo %d/%d concluído.", k, outer_folds)

    metrics_df = pd.DataFrame(fold_metrics)
    return {
        "fold_metrics": fold_metrics,
        "mean": metrics_df.mean().to_dict(),
        "std": metrics_df.std().to_dict(),
        "best_params": best_params,
    }

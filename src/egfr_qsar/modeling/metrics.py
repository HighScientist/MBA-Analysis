"""Métricas de avaliação para classificação e regressão QSAR.

Classificação: AUC-ROC, F1 ponderado, MCC, acurácia balanceada
(Li et al., 2020; Ji et al., 2022; Atasever, 2025).
Regressão: R², RMSE, MAE (Subramanian et al., 2016).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Calcula métricas de classificação binária.

    Parameters
    ----------
    y_true : numpy.ndarray
        Rótulos verdadeiros (0/1).
    y_pred : numpy.ndarray
        Rótulos previstos (0/1).
    y_proba : numpy.ndarray | None, optional
        Probabilidades da classe positiva (para AUC-ROC). Se ``None``,
        ``roc_auc`` retorna NaN.

    Returns
    -------
    dict[str, float]
        ``roc_auc``, ``f1_weighted``, ``mcc``, ``balanced_accuracy``.
    """
    roc = float(roc_auc_score(y_true, y_proba)) if y_proba is not None else float("nan")
    return {
        "roc_auc": roc,
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula métricas de regressão.

    Parameters
    ----------
    y_true : numpy.ndarray
        Valores verdadeiros de pIC50.
    y_pred : numpy.ndarray
        Valores previstos.

    Returns
    -------
    dict[str, float]
        ``r2``, ``rmse``, ``mae``.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }

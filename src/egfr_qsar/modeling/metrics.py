"""Métricas de avaliação para classificação e regressão QSAR.

A escolha de métrica não é neutra em um conjunto desbalanceado. Com 73% de ativos, a
acurácia de um classificador que responde "ativo" para tudo já é 0,73, e a AUC-ROC
também é otimista porque a taxa de falso-positivo tem um denominador grande. Por isso o
conjunto reportado inclui, obrigatoriamente:

- **MCC** (coeficiente de correlação de Matthews), que só é alta quando as quatro
  células da matriz de confusão estão bem, e é a métrica recomendada para
  desbalanceamento em bioatividade (Chicco e Jurman, 2020).
- **AUC-PR** (precisão média), sensível ao desempenho na classe minoritária de um jeito
  que a AUC-ROC não é (Saito e Rehmsmeier, 2015).
- **Acurácia balanceada**, que é a média das sensibilidades por classe.

Em regressão, além de R² e erros absolutos, entra a **correlação de Spearman**: para
priorizar compostos em uma triagem, o que importa é a ordem, não o valor absoluto de
pIC50. Um modelo pode ter R² modesto e ordenar muito bem.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

__all__ = [
    "classification_metrics",
    "regression_metrics",
    "CLASSIFICATION_METRICS",
    "REGRESSION_METRICS",
    "HIGHER_IS_BETTER",
]

CLASSIFICATION_METRICS: tuple[str, ...] = (
    "roc_auc",
    "average_precision",
    "mcc",
    "f1_weighted",
    "balanced_accuracy",
)

REGRESSION_METRICS: tuple[str, ...] = ("r2", "rmse", "mae", "spearman")

#: Direção de cada métrica, usada pelos testes estatísticos e pelos rankings.
HIGHER_IS_BETTER: dict[str, bool] = {
    "roc_auc": True,
    "average_precision": True,
    "mcc": True,
    "f1_weighted": True,
    "balanced_accuracy": True,
    "r2": True,
    "spearman": True,
    "rmse": False,
    "mae": False,
}


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Calcula as métricas de classificação binária do projeto.

    Parameters
    ----------
    y_true : numpy.ndarray
        Rótulos verdadeiros (0/1).
    y_pred : numpy.ndarray
        Rótulos previstos (0/1).
    y_proba : numpy.ndarray | None, optional
        Probabilidade da classe positiva. Sem ela, ``roc_auc`` e
        ``average_precision`` retornam NaN em vez de um valor inventado a partir do
        rótulo duro.

    Returns
    -------
    dict[str, float]
        Uma entrada por métrica de :data:`CLASSIFICATION_METRICS`.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_proba is None or len(np.unique(y_true)) < 2:
        roc = float("nan")
        ap = float("nan")
    else:
        roc = float(roc_auc_score(y_true, y_proba))
        ap = float(average_precision_score(y_true, y_proba))

    return {
        "roc_auc": roc,
        "average_precision": ap,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula as métricas de regressão do projeto.

    Parameters
    ----------
    y_true : numpy.ndarray
        Valores verdadeiros (pIC50 ou ΔG de docking).
    y_pred : numpy.ndarray
        Valores previstos.

    Returns
    -------
    dict[str, float]
        ``r2``, ``rmse``, ``mae`` e ``spearman``.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    rho = spearmanr(y_true, y_pred).statistic if len(y_true) > 2 else float("nan")
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "spearman": float(rho) if np.isfinite(rho) else float("nan"),
    }

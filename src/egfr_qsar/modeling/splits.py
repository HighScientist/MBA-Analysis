"""Particionamento de dados em treino/teste."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    test_size: float = 0.20,
    stratify_labels: pd.Series | np.ndarray | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Divide X, y em treino/teste de forma (opcionalmente) estratificada.

    Para regressão, passe ``stratify_labels`` com a versão binarizada do alvo
    (ativo/inativo) para manter a proporção de classes nas duas partições.

    Parameters
    ----------
    X : pandas.DataFrame
        Matriz de atributos.
    y : pandas.Series | numpy.ndarray
        Vetor-alvo (contínuo ou binário).
    test_size : float, optional
        Proporção do conjunto de teste.
    stratify_labels : array-like | None, optional
        Rótulos para estratificação. Se ``None``, não estratifica.
    seed : int, optional
        Semente do split.

    Returns
    -------
    tuple
        ``(X_train, X_test, y_train, y_test)``.
    """
    y_arr = np.asarray(y)
    return train_test_split(
        X,
        y_arr,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_labels,
    )

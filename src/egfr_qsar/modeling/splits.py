"""Esquemas de particionamento de dados para validação QSAR.

Dois esquemas convivem no projeto, e a diferença entre eles é um resultado, não um
detalhe de implementação:

**Aleatório estratificado.** Compostos são distribuídos ao acaso, mantendo a proporção
de ativos. É o esquema usado pela maior parte da literatura de QSAR e o que produz as
métricas mais altas.

**Por esqueleto de Murcko.** Todo composto que compartilha o mesmo esqueleto vai para a
mesma partição. Como séries de análogos vêm do mesmo programa de química medicinal e
diferem por poucos substituintes, o esquema aleatório coloca análogos próximos nos dois
lados da partição e mede, na prática, interpolação dentro de série. O esquema por
esqueleto mede o que um modelo de triagem precisa fazer: generalizar para quimiotipos
que não estavam no treino. A queda de desempenho entre um e outro é a estimativa honesta
do custo dessa generalização.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

__all__ = [
    "stratified_split",
    "scaffold_split",
    "make_cv_splitter",
    "SPLIT_SCHEMES",
]

SPLIT_SCHEMES: tuple[str, ...] = ("random", "scaffold")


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
    return train_test_split(  # type: ignore[no-any-return]
        X,
        y_arr,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_labels,
    )


def scaffold_split(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
    *,
    test_size: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Divide em treino/teste sem que um esqueleto apareça nas duas partições.

    A implementação usa :class:`~sklearn.model_selection.GroupShuffleSplit`, que embaralha
    os grupos com a semente dada e corta na proporção pedida. Ao contrário da variante
    determinística "maiores grupos primeiro", esta é reprodutível **e** permite variar a
    partição pela semente, o que é necessário para reportar dispersão entre repetições.

    Parameters
    ----------
    X : pandas.DataFrame
        Matriz de atributos.
    y : pandas.Series | numpy.ndarray
        Vetor-alvo.
    groups : pandas.Series | numpy.ndarray
        Identificador de grupo por composto — o SMILES do esqueleto de Murcko.
    test_size : float, optional
        Proporção alvo do conjunto de teste. A proporção obtida é aproximada, porque a
        unidade indivisível é o grupo, não o composto.
    seed : int, optional
        Semente do embaralhamento dos grupos.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Índices posicionais de treino e de teste.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, np.asarray(y), groups=np.asarray(groups)))
    return train_idx, test_idx


def make_cv_splitter(
    *,
    scheme: str,
    task: str,
    n_splits: int = 5,
    seed: int = 42,
) -> KFold | StratifiedKFold | GroupKFold | StratifiedGroupKFold:
    """Constrói o objeto de validação cruzada para um esquema e uma tarefa.

    Parameters
    ----------
    scheme : str
        ``random`` (partição aleatória) ou ``scaffold`` (partição por esqueleto).
    task : str
        ``classification`` ou ``regression``. Define se há estratificação.
    n_splits : int, optional
        Número de partições.
    seed : int, optional
        Semente. Ignorada pelo ``GroupKFold``, que é determinístico por construção.

    Returns
    -------
    sklearn splitter
        Objeto com o método ``split(X, y, groups)``.

    Raises
    ------
    ValueError
        Se ``scheme`` ou ``task`` for desconhecido.
    """
    if scheme not in SPLIT_SCHEMES:
        raise ValueError(
            f"Esquema de partição desconhecido: '{scheme}'. Use um de {SPLIT_SCHEMES}."
        )
    if task not in {"classification", "regression"}:
        raise ValueError("task deve ser 'classification' ou 'regression'.")

    if scheme == "random":
        if task == "classification":
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # Esquema por esqueleto: os grupos são passados em tempo de split.
    if task == "classification":
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return GroupKFold(n_splits=n_splits)

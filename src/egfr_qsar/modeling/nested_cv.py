"""Validação cruzada aninhada para comparação de modelos QSAR.

A nested CV separa a seleção de hiperparâmetros (laço interno) da estimativa de
desempenho (laço externo). Sem essa separação, a métrica reportada é a do melhor
hiperparâmetro *medido no mesmo conjunto em que ele foi escolhido* — um viés otimista
que cresce com o tamanho do espaço de busca e que, em comparações entre algoritmos,
favorece justamente aquele com mais hiperparâmetros a ajustar (Cawley e Talbot, 2010;
Varma e Simon, 2006).

Duas propriedades deste módulo merecem atenção porque não são padrão:

**Grupos atravessam os dois laços.** No esquema por esqueleto de Murcko, o grupo é
respeitado tanto no laço externo quanto no interno. Respeitar só o externo deixaria a
seleção de hiperparâmetros ser feita com análogos vazando entre treino e validação
interna, o que reintroduz pela porta dos fundos o viés que o esquema quer eliminar.

**A busca é orçada, e o orçamento é igual para todos.** Cada algoritmo recebe o mesmo
número de avaliações de hiperparâmetro, amostradas de distribuições. Comparar um
algoritmo que teve 200 avaliações com outro que teve 6 não mede qual é melhor — mede
qual foi mais procurado.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.experimental import enable_halving_search_cv  # noqa: F401  (ativa o import abaixo)
from sklearn.model_selection import GridSearchCV, HalvingRandomSearchCV, RandomizedSearchCV

from egfr_qsar.modeling.metrics import classification_metrics, regression_metrics
from egfr_qsar.modeling.splits import make_cv_splitter
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["nested_cross_validate"]


def _predict(estimator: Any, X: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray | None]:  # noqa: ANN401
    """Prevê rótulos e, quando disponível, probabilidades da classe positiva."""
    y_pred = np.asarray(estimator.predict(X), dtype=float).ravel()
    if task == "regression":
        return y_pred, None
    y_pred = y_pred.astype(int)
    proba = None
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X))[:, 1]
    elif hasattr(estimator, "decision_function"):
        proba = np.asarray(estimator.decision_function(X)).ravel()
    return y_pred, proba


def _jsonable(params: dict[str, Any]) -> dict[str, Any]:
    """Converte os hiperparâmetros escolhidos para tipos nativos de JSON.

    Serializar tudo como texto tornava o arquivo legível e o resultado inutilizável: quem
    quisesse reajustar o modelo com esses hiperparâmetros receberia ``max_depth="5"``, uma
    string onde o estimador espera um inteiro. Escalares do NumPy viram escalares do
    Python; o que não for representável em JSON cai para texto, com a perda declarada.

    Parameters
    ----------
    params : dict
        ``best_params_`` do buscador.

    Returns
    -------
    dict
        O mesmo mapa, com valores serializáveis e tipados.
    """
    converted: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, np.generic):
            converted[key] = value.item()
        elif isinstance(value, (bool, int, float, str)) or value is None:
            converted[key] = value
        else:
            converted[key] = str(value)
    return converted


def nested_cross_validate(
    estimator: Any,  # noqa: ANN401
    param_distributions: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    task: str = "classification",
    scheme: str = "random",
    groups: np.ndarray | pd.Series | None = None,
    outer_folds: int = 5,
    inner_folds: int = 3,
    search: str = "random",
    n_iter: int = 20,
    scoring: str | None = None,
    seed: int = 42,
    search_jobs: int = 1,
) -> dict[str, Any]:
    """Executa nested CV e devolve os escores por fold externo.

    Parameters
    ----------
    estimator : sklearn estimator | Pipeline
        Estimador base. É clonado a cada fold, então o objeto passado não é mutado.
    param_distributions : dict
        Espaço de busca do laço interno. Vazio significa que o algoritmo não tem
        hiperparâmetro a ajustar e o laço interno é dispensado.
    X : pandas.DataFrame
        Matriz de atributos.
    y : numpy.ndarray
        Vetor-alvo.
    task : str, optional
        ``classification`` ou ``regression``.
    scheme : str, optional
        ``random`` ou ``scaffold``. Em ``scaffold``, ``groups`` é obrigatório.
    groups : array-like | None, optional
        Identificador de grupo por composto (esqueleto de Murcko).
    outer_folds, inner_folds : int, optional
        Número de partições em cada laço.
    search : str, optional
        ``random`` (amostragem do espaço) ou ``grid`` (enumeração).
    n_iter : int, optional
        Orçamento de avaliações do laço interno, quando ``search='random'``.
    scoring : str | None, optional
        Métrica de seleção interna. Padrão: ``roc_auc`` ou ``r2``.
    seed : int, optional
        Semente das partições e da amostragem do espaço de busca.
    search_jobs : int, optional
        Paralelismo do laço de busca.

    Returns
    -------
    dict
        ``fold_metrics`` (uma entrada por fold externo), ``mean``, ``std``,
        ``best_params`` por fold, ``oof_predictions`` (previsões fora da amostra,
        alinhadas a ``X``) e metadados de execução.

    Raises
    ------
    ValueError
        Se ``task`` ou ``scheme`` for inválido, ou se ``scheme='scaffold'`` sem grupos.
    """
    # Passo 1: validar a tarefa e o esquema antes de qualquer custo computacional.
    if task not in {"classification", "regression"}:
        raise ValueError("task deve ser 'classification' ou 'regression'.")
    if scheme == "scaffold" and groups is None:
        raise ValueError("O esquema 'scaffold' exige o argumento 'groups'.")

    # Passo 2: criar os dois particionadores, o externo (estimativa de erro) e o interno
    # (seleção de hiperparâmetros), ambos respeitando o agrupamento quando há esqueleto.
    scoring = scoring or ("roc_auc" if task == "classification" else "r2")
    outer = make_cv_splitter(scheme=scheme, task=task, n_splits=outer_folds, seed=seed)
    inner = make_cv_splitter(scheme=scheme, task=task, n_splits=inner_folds, seed=seed)

    X_values = X.reset_index(drop=True)
    y = np.asarray(y)
    # Os particionadores aleatórios ignoram `groups` mas avisam a cada chamada; em uma
    # varredura de centenas de combinações isso enche o log de ruído sem informação.
    groups_arr = np.asarray(groups) if (groups is not None and scheme == "scaffold") else None

    fold_metrics: list[dict[str, float]] = []
    best_params: list[dict[str, Any]] = []
    oof = np.full(len(X_values), np.nan, dtype=float)
    oof_proba = np.full(len(X_values), np.nan, dtype=float)
    started = time.perf_counter()

    # Passo 3: para cada partição externa, separar treino e teste. O teste não é visto pela
    # busca de hiperparâmetros.
    for k, (tr_idx, te_idx) in enumerate(outer.split(X_values, y, groups=groups_arr), start=1):
        X_tr, X_te = X_values.iloc[tr_idx], X_values.iloc[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        groups_tr = groups_arr[tr_idx] if groups_arr is not None else None

        # Passo 4: escolher o hiperparâmetro só com validação cruzada interna sobre o treino.
        if param_distributions:
            if search == "grid":
                searcher: Any = GridSearchCV(
                    clone(estimator),
                    param_grid=param_distributions,
                    scoring=scoring,
                    cv=inner,
                    n_jobs=search_jobs,
                    refit=True,
                )
            elif search == "halving":
                # Halving sucessivo: muitos candidatos avaliados em uma fração dos
                # dados, e só os melhores promovidos para a amostra completa
                # (Jamieson e Talwalkar, 2016; Li et al., 2018). Para um estimador de
                # custo quadrático em n (o SVM de kernel), a primeira rodada custa
                # 1/81 de um ajuste completo, o que é a diferença entre horas e
                # minutos por combinação. O orçamento continua igual para todos os
                # algoritmos, que é o que a comparação exige.
                searcher = HalvingRandomSearchCV(
                    clone(estimator),
                    param_distributions=param_distributions,
                    n_candidates=n_iter,
                    factor=3,
                    scoring=scoring,
                    cv=inner,
                    n_jobs=search_jobs,
                    refit=True,
                    random_state=seed,
                )
            else:
                searcher = RandomizedSearchCV(
                    clone(estimator),
                    param_distributions=param_distributions,
                    n_iter=n_iter,
                    scoring=scoring,
                    cv=inner,
                    n_jobs=search_jobs,
                    refit=True,
                    random_state=seed,
                )
            searcher.fit(X_tr, y_tr, groups=groups_tr)
            best = searcher.best_estimator_
            best_params.append(_jsonable(searcher.best_params_))
        else:
            best = clone(estimator).fit(X_tr, y_tr)
            best_params.append({})

        # Passo 5: reajustar o melhor modelo no treino externo e predizer o teste externo.
        y_hat, proba = _predict(best, X_te, task)
        oof[te_idx] = y_hat
        if proba is not None:
            oof_proba[te_idx] = proba

        # Passo 6: registrar as métricas do fold; a média e o desvio entre folds é o
        # desempenho reportado.
        fold_metrics.append(
            classification_metrics(y_te, y_hat, proba)
            if task == "classification"
            else regression_metrics(y_te, y_hat)
        )
        logger.info(
            "  fold %d/%d concluído: %s",
            k,
            outer_folds,
            ", ".join(f"{m}={v:.4f}" for m, v in fold_metrics[-1].items()),
        )

    metrics_df = pd.DataFrame(fold_metrics)
    elapsed = time.perf_counter() - started
    logger.info("Nested CV (%s/%s) concluída em %.1f s.", scheme, task, elapsed)

    return {
        "task": task,
        "scheme": scheme,
        "n_samples": int(len(X_values)),
        "n_features": int(X_values.shape[1]),
        "outer_folds": outer_folds,
        "inner_folds": inner_folds,
        "search": search,
        "n_iter": n_iter if param_distributions else 0,
        "scoring": scoring,
        "seed": seed,
        "fold_metrics": fold_metrics,
        "mean": metrics_df.mean().to_dict(),
        "std": metrics_df.std(ddof=1).to_dict(),
        "best_params": best_params,
        "oof_predictions": oof.tolist(),
        "oof_proba": oof_proba.tolist() if task == "classification" else None,
        "elapsed_seconds": round(elapsed, 1),
    }

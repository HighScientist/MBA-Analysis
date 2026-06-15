"""Fábrica de estimadores e grades de hiperparâmetros para QSAR.

Cada modelo é encapsulado em um :class:`~sklearn.pipeline.Pipeline` com
padronização (``StandardScaler``) quando apropriado. Descritores contínuos
exigem escalonamento; fingerprints binários não — controlado por ``scale``.

Algoritmos (Tabela 2 da proposta):
    Classificação: RandomForest, XGBoost, SVM, KNN, GaussianNB.
    Regressão:     RandomForest, XGBoost, SVR, Ridge, Lasso.
"""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _wrap(estimator: Any, scale: bool) -> Pipeline:  # noqa: ANN401
    """Embrulha um estimador em pipeline, com escalonamento opcional."""
    steps: list[tuple[str, Any]] = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def build_classifier(name: str, *, scale: bool = True, seed: int = 42) -> Pipeline:
    """Constrói um pipeline de classificação pelo nome.

    Parameters
    ----------
    name : str
        Um de ``random_forest``, ``xgboost``, ``svm``, ``knn``, ``naive_bayes``.
    scale : bool, optional
        Se ``True``, aplica ``StandardScaler`` (use ``False`` para fingerprints).
    seed : int, optional
        Semente dos estimadores estocásticos.

    Returns
    -------
    sklearn.pipeline.Pipeline

    Raises
    ------
    ValueError
        Se ``name`` for desconhecido.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    name = name.lower()
    if name == "random_forest":
        return _wrap(RandomForestClassifier(random_state=seed, n_jobs=-1), scale=False)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return _wrap(
            XGBClassifier(
                random_state=seed,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
            ),
            scale=False,
        )
    if name == "svm":
        return _wrap(SVC(probability=True, random_state=seed), scale=scale)
    if name == "knn":
        return _wrap(KNeighborsClassifier(n_jobs=-1), scale=scale)
    if name == "naive_bayes":
        return _wrap(GaussianNB(), scale=scale)
    raise ValueError(f"Classificador desconhecido: '{name}'")


def build_regressor(name: str, *, scale: bool = True, seed: int = 42) -> Pipeline:
    """Constrói um pipeline de regressão pelo nome.

    Parameters
    ----------
    name : str
        Um de ``random_forest``, ``xgboost``, ``svm``, ``ridge``, ``lasso``.
    scale : bool, optional
        Se ``True``, aplica ``StandardScaler``.
    seed : int, optional
        Semente dos estimadores estocásticos.

    Returns
    -------
    sklearn.pipeline.Pipeline

    Raises
    ------
    ValueError
        Se ``name`` for desconhecido.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Lasso, Ridge
    from sklearn.svm import SVR

    name = name.lower()
    if name == "random_forest":
        return _wrap(RandomForestRegressor(random_state=seed, n_jobs=-1), scale=False)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return _wrap(
            XGBRegressor(random_state=seed, tree_method="hist", n_jobs=-1),
            scale=False,
        )
    if name == "svm":
        return _wrap(SVR(), scale=scale)
    if name == "ridge":
        return _wrap(Ridge(random_state=seed), scale=scale)
    if name == "lasso":
        return _wrap(Lasso(random_state=seed, max_iter=10000), scale=scale)
    raise ValueError(f"Regressor desconhecido: '{name}'")


# Grades de hiperparâmetros para a busca interna (nested CV).
# Chaves usam o prefixo 'model__' por causa do Pipeline.
_PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "random_forest": {
        "model__n_estimators": [200, 500],
        "model__max_depth": [None, 10, 30],
        "model__min_samples_leaf": [1, 5],
    },
    "xgboost": {
        "model__n_estimators": [200, 500],
        "model__max_depth": [3, 6, 9],
        "model__learning_rate": [0.05, 0.1],
        "model__subsample": [0.8, 1.0],
    },
    "svm": {
        "model__C": [0.1, 1, 10],
        "model__gamma": ["scale", "auto"],
    },
    "knn": {
        "model__n_neighbors": [3, 5, 11],
        "model__weights": ["uniform", "distance"],
    },
    "naive_bayes": {
        "model__var_smoothing": [1e-9, 1e-7, 1e-5],
    },
    "ridge": {
        "model__alpha": [0.1, 1.0, 10.0, 100.0],
    },
    "lasso": {
        "model__alpha": [0.001, 0.01, 0.1, 1.0],
    },
}


def get_param_grid(name: str) -> dict[str, list[Any]]:
    """Retorna a grade de hiperparâmetros de um algoritmo.

    Parameters
    ----------
    name : str
        Nome do algoritmo.

    Returns
    -------
    dict
        Grade compatível com ``GridSearchCV`` (vazia se não houver).
    """
    return _PARAM_GRIDS.get(name.lower(), {})

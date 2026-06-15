"""Análise de interpretabilidade com SHAP (SHapley Additive exPlanations).

Para modelos baseados em árvores (RF, XGBoost) usa-se ``TreeExplainer`` (exato e
eficiente); para SVM e KNN, ``KernelExplainer`` (agnóstico, porém custoso, daí o
uso de um subconjunto de background). Os valores SHAP permitem identificar os
descritores mais relevantes e gerar hipóteses farmacológicas (Talevi, 2024).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

_TREE_MODELS = {"random_forest", "xgboost"}


def _extract_final_estimator(model: Any) -> Any:  # noqa: ANN401
    """Extrai o estimador final de um Pipeline (ou retorna o próprio modelo)."""
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        return model.named_steps["model"]
    return model


def compute_shap_values(
    model: Any,  # noqa: ANN401
    X: pd.DataFrame,
    model_name: str,
    *,
    background_size: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Calcula valores SHAP escolhendo o explainer conforme o algoritmo.

    Parameters
    ----------
    model : sklearn estimator/Pipeline
        Modelo treinado.
    X : pandas.DataFrame
        Matriz de atributos para explicar (já transformada como no treino).
    model_name : str
        Nome do algoritmo (define Tree vs Kernel explainer).
    background_size : int, optional
        Tamanho da amostra de background para ``KernelExplainer``.
    seed : int, optional
        Semente da amostragem de background.

    Returns
    -------
    numpy.ndarray
        Matriz de valores SHAP (n_amostras × n_features). Para classificação
        binária, retorna os valores da classe positiva.

    Raises
    ------
    ImportError
        Se o pacote ``shap`` não estiver instalado.
    """
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Pacote 'shap' não instalado. Use o ambiente conda.") from exc

    estimator = _extract_final_estimator(model)

    if model_name.lower() in _TREE_MODELS:
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(X)
    else:
        background = shap.sample(X, min(background_size, len(X)), random_state=seed)
        predict = model.predict_proba if hasattr(model, "predict_proba") else model.predict
        explainer = shap.KernelExplainer(predict, background)
        values = explainer.shap_values(X, nsamples="auto")

    # Normaliza a saída (algumas versões retornam lista por classe).
    if isinstance(values, list):
        values = values[-1]  # classe positiva
    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes)
        values = values[:, :, -1]
    logger.info("SHAP calculado para '%s': shape=%s.", model_name, values.shape)
    return values


def top_features(
    shap_values: np.ndarray,
    feature_names: list[str],
    *,
    top_n: int = 20,
) -> pd.DataFrame:
    """Ranqueia os descritores por importância SHAP média absoluta.

    Parameters
    ----------
    shap_values : numpy.ndarray
        Matriz de valores SHAP (n_amostras × n_features).
    feature_names : list[str]
        Nomes das features (mesma ordem das colunas).
    top_n : int, optional
        Número de descritores a retornar.

    Returns
    -------
    pandas.DataFrame
        Colunas ``feature`` e ``mean_abs_shap``, ordenadas decrescentemente.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return ranking.sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)

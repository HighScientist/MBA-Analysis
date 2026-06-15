"""Testes de métricas, modelos e comparação estatística."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from egfr_qsar.modeling import (
    build_classifier,
    classification_metrics,
    get_param_grid,
    regression_metrics,
    wilcoxon_bonferroni,
)


def test_classification_metrics_perfect() -> None:
    y = np.array([0, 1, 0, 1])
    m = classification_metrics(y, y, y.astype(float))
    assert np.isclose(m["mcc"], 1.0)
    assert np.isclose(m["roc_auc"], 1.0)
    assert np.isclose(m["balanced_accuracy"], 1.0)


def test_regression_metrics_perfect() -> None:
    y = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y, y)
    assert np.isclose(m["r2"], 1.0)
    assert np.isclose(m["rmse"], 0.0)
    assert np.isclose(m["mae"], 0.0)


def test_build_classifier_known_and_unknown() -> None:
    pipe = build_classifier("random_forest", scale=False, seed=42)
    assert hasattr(pipe, "fit")
    with pytest.raises(ValueError):
        build_classifier("inexistente")


def test_param_grid_keys_have_model_prefix() -> None:
    grid = get_param_grid("random_forest")
    assert grid and all(k.startswith("model__") for k in grid)


def test_classifier_fits_toy_data(toy_classification_data) -> None:  # noqa: ANN001
    X, y = toy_classification_data
    pipe = build_classifier("naive_bayes", scale=True, seed=42)
    pipe.fit(X, y)
    acc = (pipe.predict(X) == y).mean()
    assert acc > 0.7  # dados linearmente separáveis


def test_wilcoxon_bonferroni_structure() -> None:
    scores = {
        "a": np.array([0.80, 0.82, 0.79, 0.81, 0.83]),
        "b": np.array([0.70, 0.72, 0.69, 0.71, 0.73]),
        "c": np.array([0.85, 0.86, 0.84, 0.87, 0.88]),
    }
    out = wilcoxon_bonferroni(scores, alpha=0.05)
    assert len(out) == 3  # C(3,2) pares
    assert {"p_value", "p_value_bonferroni", "significant"}.issubset(out.columns)
    assert (out["p_value_bonferroni"] >= out["p_value"]).all()


def test_wilcoxon_requires_two_models() -> None:
    with pytest.raises(ValueError):
        wilcoxon_bonferroni({"only": np.array([1.0, 2.0])})

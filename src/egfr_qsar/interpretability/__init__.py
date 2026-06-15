"""Interpretabilidade de modelos via SHAP."""

from egfr_qsar.interpretability.shap_analysis import compute_shap_values, top_features

__all__ = ["compute_shap_values", "top_features"]

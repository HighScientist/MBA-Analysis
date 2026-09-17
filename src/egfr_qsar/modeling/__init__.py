"""Modelagem supervisionada QSAR: partições, estimadores, validação e comparação."""

from egfr_qsar.modeling.compare import (
    average_ranks,
    bootstrap_ci,
    critical_difference,
    friedman_test,
    nemenyi_posthoc,
    pairwise_wilcoxon,
)
from egfr_qsar.modeling.metrics import classification_metrics, regression_metrics
from egfr_qsar.modeling.models import (
    CLASSIFIERS,
    REGRESSORS,
    build_estimator,
    get_param_distributions,
    suggested_search_jobs,
)
from egfr_qsar.modeling.nested_cv import nested_cross_validate
from egfr_qsar.modeling.splits import make_cv_splitter, scaffold_split, stratified_split
from egfr_qsar.modeling.targets import build_targets

__all__ = [
    "CLASSIFIERS",
    "REGRESSORS",
    "average_ranks",
    "bootstrap_ci",
    "build_estimator",
    "build_targets",
    "classification_metrics",
    "critical_difference",
    "friedman_test",
    "get_param_distributions",
    "make_cv_splitter",
    "nemenyi_posthoc",
    "nested_cross_validate",
    "pairwise_wilcoxon",
    "regression_metrics",
    "scaffold_split",
    "stratified_split",
    "suggested_search_jobs",
]

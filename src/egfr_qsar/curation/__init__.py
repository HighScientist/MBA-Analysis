"""Curadoria e padronização molecular das bioatividades de EGFR."""

from egfr_qsar.curation.funnel import (
    CurationReport,
    CurationStep,
    curate_bioactivities,
    murcko_scaffold,
    standardize_structure,
)

__all__ = [
    "CurationReport",
    "CurationStep",
    "curate_bioactivities",
    "murcko_scaffold",
    "standardize_structure",
]

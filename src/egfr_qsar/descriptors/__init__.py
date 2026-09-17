"""Cálculo de representações moleculares: 1D, 2D, 3D e fingerprints.

O ponto de entrada é o registro em :mod:`egfr_qsar.descriptors.featurizers`, que
concentra as quinze representações do projeto com os seus metadados. Não há funções
soltas por representação: acrescentar uma nova é registrar uma entrada ali.
"""

from egfr_qsar.descriptors.admet import compute_admet_descriptors
from egfr_qsar.descriptors.cleaning import DescriptorCleaner, clean_descriptor_matrix
from egfr_qsar.descriptors.conformers import generate_conformer, generate_conformers
from egfr_qsar.descriptors.featurizers import (
    REGISTRY,
    RepresentationSpec,
    featurize,
    list_representations,
)

__all__ = [
    "REGISTRY",
    "DescriptorCleaner",
    "RepresentationSpec",
    "clean_descriptor_matrix",
    "compute_admet_descriptors",
    "featurize",
    "generate_conformer",
    "generate_conformers",
    "list_representations",
]

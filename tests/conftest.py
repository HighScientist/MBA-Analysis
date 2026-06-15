"""Fixtures compartilhadas dos testes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_smiles() -> pd.Series:
    """Pequeno conjunto de SMILES válidos (incluindo um inibidor de EGFR)."""
    return pd.Series(
        [
            "CC(=O)Oc1ccccc1C(=O)O",  # aspirina
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # cafeína
            # Gefitinibe (EGFR-TKI de 1a geração)
            "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
            "c1ccccc1",  # benzeno
        ]
    )


@pytest.fixture
def raw_bioactivity_df() -> pd.DataFrame:
    """DataFrame mínimo simulando a saída bruta do ChEMBL."""
    return pd.DataFrame(
        {
            "molecule_chembl_id": ["CHEMBL1", "CHEMBL2", "CHEMBL2", "CHEMBL3"],
            "canonical_smiles": [
                "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",  # gefitinibe
                "CC(=O)Oc1ccccc1C(=O)O",  # aspirina (duplicada)
                "CC(=O)Oc1ccccc1C(=O)O",
                "[Na+].[Cl-]",  # sal inorgânico (deve ser removido)
            ],
            "standard_value": [10.0, 5000.0, 7000.0, 1.0],
            "standard_units": ["nM"] * 4,
        }
    )


@pytest.fixture
def toy_classification_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Matriz contínua sintética e rótulos binários separáveis."""
    rng = np.random.default_rng(42)
    n = 80
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    y = (X["f0"] + X["f1"] > 0).astype(int).to_numpy()
    return X, y

"""Testes do cálculo e limpeza de descritores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

rdkit = pytest.importorskip("rdkit")

from egfr_qsar.descriptors import (
    clean_descriptor_matrix,
    compute_admet_descriptors,
    compute_ecfp4,
    compute_maccs,
)


def test_ecfp4_shape_and_binary(sample_smiles: pd.Series) -> None:
    fp = compute_ecfp4(sample_smiles, radius=2, n_bits=2048)
    assert fp.shape == (len(sample_smiles), 2048)
    assert set(np.unique(fp.to_numpy())).issubset({0, 1})


def test_maccs_shape(sample_smiles: pd.Series) -> None:
    fp = compute_maccs(sample_smiles)
    assert fp.shape == (len(sample_smiles), 167)


def test_admet_has_expected_columns(sample_smiles: pd.Series) -> None:
    admet = compute_admet_descriptors(sample_smiles)
    for col in ["ADMET_MW", "ADMET_LogP", "ADMET_TPSA", "ADMET_QED", "ADMET_Lipinski_pass"]:
        assert col in admet.columns


def test_clean_removes_constant_and_correlated() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [2.0, 4.0, 6.0, 8.0],  # perfeitamente correlacionada com 'a'
            "const": [5.0, 5.0, 5.0, 5.0],  # variância zero
        }
    )
    cleaned = clean_descriptor_matrix(df, correlation_threshold=0.95, variance_threshold=0.0)
    assert "const" not in cleaned.columns
    assert cleaned.shape[1] == 1  # mantém apenas uma do par correlacionado

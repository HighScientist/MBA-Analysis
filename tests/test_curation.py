"""Testes da curadoria e padronização molecular."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

rdkit = pytest.importorskip("rdkit")

from egfr_qsar.curation import add_pic50, curate_dataset, label_active, standardize_smiles


def test_standardize_valid_smiles() -> None:
    out = standardize_smiles("CC(=O)Oc1ccccc1C(=O)O")
    assert isinstance(out, str) and len(out) > 0


def test_standardize_invalid_returns_none() -> None:
    assert standardize_smiles("não-é-smiles") is None
    assert standardize_smiles("") is None


def test_add_pic50_conversion() -> None:
    # IC50 = 1 nM => pIC50 = 9.0
    df = pd.DataFrame({"standard_value": [1.0, 1000.0]})
    out = add_pic50(df)
    assert np.isclose(out.loc[0, "pIC50"], 9.0)
    assert np.isclose(out.loc[1, "pIC50"], 6.0)


def test_label_active_threshold() -> None:
    df = pd.DataFrame({"pIC50": [5.9, 6.0, 7.5]})
    out = label_active(df, threshold=6.0)
    assert out["active"].tolist() == [0, 1, 1]


def test_curate_dataset_dedup_and_filters(raw_bioactivity_df: pd.DataFrame) -> None:
    curated = curate_dataset(raw_bioactivity_df)
    # Aspirina duplicada deve colapsar; sal inorgânico (NaCl) deve sair.
    assert curated["inchikey"].is_unique
    assert "active" in curated.columns and "pIC50" in curated.columns
    assert len(curated) <= 2  # gefitinibe + aspirina (NaCl removido)

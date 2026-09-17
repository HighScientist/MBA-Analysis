"""Testes do registro de representações moleculares e da limpeza de descritores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from egfr_qsar.descriptors import (
    REGISTRY,
    DescriptorCleaner,
    compute_admet_descriptors,
    featurize,
    generate_conformer,
    list_representations,
)


@pytest.fixture
def mols(sample_smiles: pd.Series) -> list:
    """Moléculas RDKit 2D a partir dos SMILES de exemplo."""
    from rdkit import Chem

    return [Chem.MolFromSmiles(s) for s in sample_smiles]


@pytest.fixture
def mols_3d(mols: list) -> list:
    """As mesmas moléculas com um confôrmero embutido."""
    from rdkit import Chem

    out = []
    for i, mol in enumerate(mols):
        result = generate_conformer(Chem.MolToSmiles(mol), i, n_confs=2, max_iters=100)
        out.append(
            Chem.MolFromMolBlock(result.molblock, removeHs=False) if result.molblock else None
        )
    return out


def test_registry_covers_all_dimensionalities() -> None:
    """As quatro dimensionalidades do delineamento estão representadas."""
    dimensions = {spec.dimensionality for spec in REGISTRY.values()}
    assert dimensions == {"1D", "2D", "3D", "FP"}
    for dimension in dimensions:
        assert list_representations(dimension), f"Nenhuma representação em {dimension}."


@pytest.mark.parametrize("name", ["constitutional", "rdkit", "admet"])
def test_2d_representations_shape(mols: list, name: str) -> None:
    """Representações que não exigem 3D produzem uma linha por molécula."""
    frame = featurize(name, mols)
    assert frame.shape[0] == len(mols)
    assert frame.shape[1] > 0


@pytest.mark.parametrize("name", ["ecfp4", "maccs", "avalon", "atompair", "torsion"])
def test_fingerprints_are_binary(mols: list, name: str) -> None:
    """Fingerprints declaradas como binárias contêm apenas 0 e 1."""
    frame = featurize(name, mols)
    assert REGISTRY[name].binary
    assert set(np.unique(frame.to_numpy())).issubset({0, 1})


def test_maccs_has_167_keys(mols: list) -> None:
    """O MACCS do RDKit tem 167 posições (a 0 não é usada)."""
    assert featurize("maccs", mols).shape[1] == 167


def test_featurize_rejects_unknown_representation(mols: list) -> None:
    """Uma representação não registrada falha alto, não devolve matriz vazia."""
    with pytest.raises(KeyError, match="Representação desconhecida"):
        featurize("inexistente", mols)


def test_3d_representation_requires_conformers(mols: list) -> None:
    """Pedir descritor 3D sobre moléculas sem confôrmero é erro explícito."""
    with pytest.raises(ValueError, match="exige confôrmeros"):
        featurize("shape3d", mols)


@pytest.mark.slow
def test_shape3d_on_conformers(mols_3d: list) -> None:
    """Descritores de forma 3D são calculáveis sobre confôrmeros gerados."""
    valid = [m for m in mols_3d if m is not None]
    assert valid, "Nenhum confôrmero foi gerado no fixture."
    frame = featurize("shape3d", valid)
    assert frame.shape[0] == len(valid)
    for column in ("npr1", "npr2", "radius_of_gyration"):
        assert column in frame.columns


def test_conformer_generation_reports_failure_instead_of_raising() -> None:
    """SMILES inválido devolve status de falha, sem exceção."""
    result = generate_conformer("não é um SMILES", 0)
    assert result.status == "invalid_smiles"
    assert result.molblock is None


def test_admet_has_expected_columns(sample_smiles: pd.Series) -> None:
    """Os proxies ADMET expõem as colunas usadas nas regras de druglikeness."""
    admet = compute_admet_descriptors(sample_smiles)
    for column in ("ADMET_MW", "ADMET_LogP", "ADMET_TPSA", "ADMET_QED"):
        assert column in admet.columns


def test_cleaner_removes_constant_and_correlated() -> None:
    """A limpeza remove variância nula e uma coluna de cada par redundante."""
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [2.0, 4.0, 6.0, 8.0],  # perfeitamente correlacionada com 'a'
            "constante": [5.0, 5.0, 5.0, 5.0],
            "independente": [1.0, 5.0, 2.0, 9.0],
        }
    )
    cleaned = DescriptorCleaner(correlation_threshold=0.95).fit_transform(frame)
    assert "constante" not in cleaned.columns
    assert not {"a", "b"}.issubset(cleaned.columns)
    assert "independente" in cleaned.columns


def test_cleaner_learns_only_from_training_fold() -> None:
    """As medianas de imputação vêm do treino, nunca do conjunto transformado.

    Este é o teste que protege contra vazamento: se o transformador reaprendesse a
    mediana no ``transform``, o valor imputado no teste mudaria conforme o teste — e a
    métrica reportada passaria a depender do que deveria ser desconhecido.
    """
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [10.0, 20.0, 30.0]})
    test = pd.DataFrame({"x": [np.nan, np.nan], "y": [1000.0, 2000.0]})

    cleaner = DescriptorCleaner(correlation_threshold=None).fit(train)
    transformed = cleaner.transform(test)

    assert np.allclose(transformed["x"].to_numpy(), 2.0)  # mediana do TREINO


def test_cleaner_handles_missing_columns_in_new_data() -> None:
    """Uma matriz nova sem alguma coluna do treino é completada, não rejeitada."""
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [4.0, 8.0, 1.0]})
    cleaner = DescriptorCleaner(correlation_threshold=None).fit(train)
    transformed = cleaner.transform(pd.DataFrame({"x": [5.0]}))
    assert list(transformed.columns) == cleaner.columns_
    assert transformed.notna().all().all()


def test_cleaner_rejects_invalid_strategy() -> None:
    """Estratégia de imputação inválida falha no ajuste."""
    with pytest.raises(ValueError, match="impute_strategy"):
        DescriptorCleaner(impute_strategy="moda").fit(pd.DataFrame({"a": [1.0, 2.0]}))

"""Fingerprints moleculares: ECFP4 (Morgan) e MACCS Keys (RDKit).

ECFP4 codifica subestruturas circulares de raio 2 em um vetor de bits (2048 por
padrão). MACCS Keys é um conjunto fixo de 166 chaves estruturais. Ambos são
amplamente usados em QSAR de classificação (Ji et al., 2022; Li et al., 2020).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def _mols_from_smiles(smiles: pd.Series) -> list:
    """Converte uma série de SMILES em objetos Mol (None para inválidos)."""
    from rdkit import Chem

    return [Chem.MolFromSmiles(s) for s in smiles]


def compute_ecfp4(
    smiles: pd.Series,
    *,
    radius: int = 2,
    n_bits: int = 2048,
) -> pd.DataFrame:
    """Calcula fingerprints ECFP4 (Morgan) como matriz de bits.

    Parameters
    ----------
    smiles : pandas.Series
        SMILES padronizados (índice preservado na saída).
    radius : int, optional
        Raio de Morgan (2 => ECFP4).
    n_bits : int, optional
        Tamanho do vetor de bits.

    Returns
    -------
    pandas.DataFrame
        Colunas ``ECFP4_0 ... ECFP4_{n_bits-1}`` (inteiros 0/1).
    """
    from rdkit.Chem import rdMolDescriptors

    mols = _mols_from_smiles(smiles)
    matrix = np.zeros((len(mols), n_bits), dtype=np.int8)
    n_failed = 0
    for i, mol in enumerate(mols):
        if mol is None:
            n_failed += 1
            continue
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        matrix[i] = np.frombuffer(fp.ToBitString().encode(), "u1") - ord("0")
    if n_failed:
        logger.warning("ECFP4: %d moléculas inválidas (linhas zeradas).", n_failed)
    cols = [f"ECFP4_{i}" for i in range(n_bits)]
    return pd.DataFrame(matrix, columns=cols, index=smiles.index)


def compute_maccs(smiles: pd.Series) -> pd.DataFrame:
    """Calcula MACCS Keys (167 bits; o bit 0 é sempre 0 por convenção RDKit).

    Parameters
    ----------
    smiles : pandas.Series
        SMILES padronizados.

    Returns
    -------
    pandas.DataFrame
        Colunas ``MACCS_0 ... MACCS_166``.
    """
    from rdkit.Chem import MACCSkeys

    mols = _mols_from_smiles(smiles)
    n_bits = 167
    matrix = np.zeros((len(mols), n_bits), dtype=np.int8)
    n_failed = 0
    for i, mol in enumerate(mols):
        if mol is None:
            n_failed += 1
            continue
        fp = MACCSkeys.GenMACCSKeys(mol)
        matrix[i] = np.frombuffer(fp.ToBitString().encode(), "u1") - ord("0")
    if n_failed:
        logger.warning("MACCS: %d moléculas inválidas (linhas zeradas).", n_failed)
    cols = [f"MACCS_{i}" for i in range(n_bits)]
    return pd.DataFrame(matrix, columns=cols, index=smiles.index)

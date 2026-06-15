"""Padronização e curadoria de estruturas moleculares com RDKit.

Etapas (alinhadas a Li et al., 2020 e Atasever, 2025):
    1. Parse e validação do SMILES.
    2. Remoção de sais/fragmentos (maior fragmento orgânico).
    3. Neutralização de cargas e normalização tautomérica/funcional.
    4. Filtro de peso molecular.
    5. Cálculo de InChIKey canônico para deduplicação.
    6. Transformação IC50 (nM) -> pIC50 e rotulagem binária por limiar.

Duplicatas (mesmo InChIKey) são agregadas pela mediana do IC50.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def standardize_smiles(
    smiles: str,
    *,
    remove_salts: bool = True,
    neutralize: bool = True,
) -> str | None:
    """Padroniza um SMILES e retorna a forma canônica, ou ``None`` se inválido.

    Parameters
    ----------
    smiles : str
        SMILES de entrada.
    remove_salts : bool, optional
        Se ``True``, mantém apenas o maior fragmento orgânico.
    neutralize : bool, optional
        Se ``True``, normaliza e neutraliza cargas via ``MolStandardize``.

    Returns
    -------
    str | None
        SMILES canônico padronizado ou ``None`` em caso de falha.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except ImportError as exc:  # pragma: no cover
        raise ImportError("RDKit não instalado. Use o ambiente conda.") from exc

    if not isinstance(smiles, str) or not smiles.strip():
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    try:
        if remove_salts:
            mol = rdMolStandardize.FragmentParent(mol)
        if neutralize:
            mol = rdMolStandardize.Normalize(mol)
            mol = rdMolStandardize.Uncharger().uncharge(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception as exc:  # noqa: BLE001 - RDKit lança exceções variadas
        logger.debug("Falha ao padronizar '%s': %s", smiles, exc)
        return None


def _inchikey(smiles: str) -> str | None:
    """Calcula o InChIKey canônico de um SMILES (ou ``None``)."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001
        return None


def add_pic50(df: pd.DataFrame, value_col: str = "standard_value") -> pd.DataFrame:
    """Adiciona a coluna ``pIC50`` a partir de IC50 em nM.

    ``pIC50 = -log10(IC50 em molar) = 9 - log10(IC50 em nM)``.

    Parameters
    ----------
    df : pandas.DataFrame
        Tabela com a coluna de IC50 em nM.
    value_col : str, optional
        Nome da coluna de IC50 (padrão ``standard_value``).

    Returns
    -------
    pandas.DataFrame
        Cópia com a coluna ``pIC50``.
    """
    out = df.copy()
    ic50_molar = out[value_col].astype(float) * 1e-9
    out["pIC50"] = -np.log10(ic50_molar)
    return out


def label_active(df: pd.DataFrame, threshold: float = 6.0) -> pd.DataFrame:
    """Rotula compostos como ativos (1) / inativos (0) pelo limiar de pIC50.

    Parameters
    ----------
    df : pandas.DataFrame
        Tabela com a coluna ``pIC50``.
    threshold : float, optional
        Limiar de pIC50 (padrão ``6.0`` => IC50 <= 1 µM).

    Returns
    -------
    pandas.DataFrame
        Cópia com a coluna inteira ``active``.
    """
    out = df.copy()
    out["active"] = (out["pIC50"] >= threshold).astype(int)
    return out


def curate_dataset(
    df: pd.DataFrame,
    *,
    smiles_col: str = "canonical_smiles",
    value_col: str = "standard_value",
    mw_min: float = 100.0,
    mw_max: float = 900.0,
    remove_salts: bool = True,
    neutralize: bool = True,
    remove_inorganic: bool = True,
    duplicate_aggregation: str = "median",
    pic50_active_threshold: float = 6.0,
) -> pd.DataFrame:
    """Executa o pipeline completo de curadoria molecular.

    Parameters
    ----------
    df : pandas.DataFrame
        Bioatividades brutas (saída de :func:`fetch_egfr_bioactivities`).
    smiles_col : str, optional
        Coluna de SMILES de entrada.
    value_col : str, optional
        Coluna de IC50 (nM).
    mw_min, mw_max : float, optional
        Faixa de peso molecular aceita (Da).
    remove_salts, neutralize, remove_inorganic : bool, optional
        Opções de padronização.
    duplicate_aggregation : str, optional
        Função de agregação de IC50 para duplicatas (``median`` | ``mean``).
    pic50_active_threshold : float, optional
        Limiar de classificação binária sobre pIC50.

    Returns
    -------
    pandas.DataFrame
        Conjunto curado, com colunas ``smiles``, ``inchikey``, ``pIC50``, ``active``.

    Raises
    ------
    KeyError
        Se colunas obrigatórias estiverem ausentes.
    ValueError
        Se ``duplicate_aggregation`` for inválido.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    for col in (smiles_col, value_col):
        if col not in df.columns:
            raise KeyError(f"Coluna obrigatória ausente: '{col}'")
    if duplicate_aggregation not in {"median", "mean"}:
        raise ValueError("duplicate_aggregation deve ser 'median' ou 'mean'.")

    work = df.copy()
    n0 = len(work)

    # 1-3. Padronização das estruturas.
    work["smiles"] = work[smiles_col].apply(
        lambda s: standardize_smiles(s, remove_salts=remove_salts, neutralize=neutralize)
    )
    work = work.dropna(subset=["smiles"])
    logger.info("Padronização: %d -> %d (removidos %d inválidos).",
                n0, len(work), n0 - len(work))

    # 4. Filtro de peso molecular e (opcional) remoção de inorgânicos.
    def _mw(s: str) -> float:
        mol = Chem.MolFromSmiles(s)
        return float(Descriptors.MolWt(mol)) if mol is not None else float("nan")

    def _has_carbon(s: str) -> bool:
        mol = Chem.MolFromSmiles(s)
        return mol is not None and any(a.GetSymbol() == "C" for a in mol.GetAtoms())

    work["mw"] = work["smiles"].apply(_mw)
    work = work[(work["mw"] >= mw_min) & (work["mw"] <= mw_max)]
    if remove_inorganic:
        work = work[work["smiles"].apply(_has_carbon)]
    logger.info("Após filtro de MW [%.0f, %.0f] e inorgânicos: %d.", mw_min, mw_max, len(work))

    # 5. InChIKey canônico + deduplicação por mediana do IC50.
    work["inchikey"] = work["smiles"].apply(_inchikey)
    work = work.dropna(subset=["inchikey"])

    agg = work.groupby("inchikey").agg(
        smiles=("smiles", "first"),
        standard_value=(value_col, duplicate_aggregation),
        molecule_chembl_id=("molecule_chembl_id", "first")
        if "molecule_chembl_id" in work.columns
        else ("smiles", "first"),
    ).reset_index()
    logger.info("Após deduplicação por InChIKey: %d compostos únicos.", len(agg))

    # 6. pIC50 e rótulo binário.
    agg = add_pic50(agg, value_col="standard_value")
    agg = label_active(agg, threshold=pic50_active_threshold)

    logger.info(
        "Curadoria concluída: %d compostos | ativos=%d | inativos=%d.",
        len(agg), int(agg["active"].sum()), int((agg["active"] == 0).sum()),
    )
    return agg.reset_index(drop=True)

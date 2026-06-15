"""Limpeza de matrizes de descritores contínuos antes da modelagem.

Etapas (Subramanian et al., 2016; Ji et al., 2022):
    1. Remoção de colunas com excesso de valores ausentes.
    2. Imputação dos NaN restantes (mediana).
    3. Remoção de descritores de variância (quase) zero.
    4. Remoção de descritores altamente correlacionados (|r| > limiar).

Aplica-se apenas a descritores contínuos (RDKit, Mordred, ADMET); fingerprints
binários (ECFP4, MACCS) não passam por esta etapa.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def clean_descriptor_matrix(
    df: pd.DataFrame,
    *,
    missing_threshold: float = 0.30,
    impute_strategy: str = "median",
    variance_threshold: float = 0.0,
    correlation_threshold: float = 0.95,
) -> pd.DataFrame:
    """Limpa uma matriz de descritores contínuos.

    Parameters
    ----------
    df : pandas.DataFrame
        Matriz de descritores (apenas colunas numéricas).
    missing_threshold : float, optional
        Fração máxima de NaN tolerada por coluna (acima disso, remove).
    impute_strategy : str, optional
        Estratégia de imputação (``median`` | ``mean``).
    variance_threshold : float, optional
        Remove colunas com variância <= este valor.
    correlation_threshold : float, optional
        Remove uma de cada par com |correlação| acima deste valor.

    Returns
    -------
    pandas.DataFrame
        Matriz limpa.

    Raises
    ------
    ValueError
        Se ``impute_strategy`` for inválido.
    """
    if impute_strategy not in {"median", "mean"}:
        raise ValueError("impute_strategy deve ser 'median' ou 'mean'.")

    work = df.select_dtypes(include=[np.number]).copy()
    n_start = work.shape[1]

    # 1. Remoção por excesso de ausentes.
    keep = work.columns[work.isna().mean() <= missing_threshold]
    work = work[keep]

    # 2. Imputação.
    fill = work.median() if impute_strategy == "median" else work.mean()
    work = work.fillna(fill)

    # 3. Variância (quase) zero.
    variances = work.var(axis=0)
    work = work.loc[:, variances > variance_threshold]

    # 4. Correlação alta (mantém a primeira de cada par).
    corr = work.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    to_drop = [c for c in upper.columns if (upper[c] > correlation_threshold).any()]
    work = work.drop(columns=to_drop)

    logger.info(
        "Limpeza de descritores: %d -> %d colunas (ausentes/variância/correlação).",
        n_start, work.shape[1],
    )
    return work

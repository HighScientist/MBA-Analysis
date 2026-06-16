"""Descritores físico-químicos: RDKit (~200, 2D) e Mordred (~1800, 2D/3D).

Estes descritores capturam propriedades termodinâmicas, topológicas e
constitucionais relevantes para a bioatividade (Subramanian et al., 2016).
"""

from __future__ import annotations

import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def compute_rdkit_descriptors(smiles: pd.Series) -> pd.DataFrame:
    """Calcula o conjunto completo de descritores 2D do RDKit.

    Parameters
    ----------
    smiles : pandas.Series
        SMILES padronizados.

    Returns
    -------
    pandas.DataFrame
        ~200 descritores físico-químicos; moléculas inválidas viram NaN.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.ML.Descriptors import MoleculeDescriptors

    names = [name for name, _ in Descriptors.descList]
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(names)

    rows: list[list[float]] = []
    n_failed = 0
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            rows.append([float("nan")] * len(names))
            n_failed += 1
            continue
        try:
            rows.append(list(calc.CalcDescriptors(mol)))
        except Exception:  # noqa: BLE001
            rows.append([float("nan")] * len(names))
            n_failed += 1
    if n_failed:
        logger.warning("RDKit descriptors: %d moléculas com falha.", n_failed)
    cols = [f"RDKit_{n}" for n in names]
    return pd.DataFrame(rows, columns=cols, index=smiles.index)


def compute_mordred(smiles: pd.Series, *, ignore_3d: bool = True) -> pd.DataFrame:
    """Calcula descritores Mordred (2D, opcionalmente 3D).

    Parameters
    ----------
    smiles : pandas.Series
        SMILES padronizados.
    ignore_3d : bool, optional
        Se ``True``, ignora descritores 3D (evita necessidade de conformeros e
        mantém a reprodutibilidade).

    Returns
    -------
    pandas.DataFrame
        ~1800 descritores (com prefixo ``Mordred_``). Valores não-numéricos
        (erros do Mordred) são convertidos para NaN.

    Raises
    ------
    ImportError
        Se o pacote ``mordred`` não estiver instalado.
    """
    try:
        import numpy as _np
        if not hasattr(_np, "product"):
            _np.product = _np.prod  # mordred compat with NumPy >= 2.0
        from mordred import Calculator, descriptors
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Pacote 'mordred' não instalado. Use o ambiente conda."
        ) from exc
    from rdkit import Chem

    calc = Calculator(descriptors, ignore_3D=ignore_3d)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    df = calc.pandas(mols, nproc=1)
    # Mordred retorna objetos de erro; coage tudo para numérico.
    df = df.apply(pd.to_numeric, errors="coerce")
    df.columns = [f"Mordred_{c}" for c in df.columns]
    df.index = smiles.index
    logger.info("Mordred: %d descritores calculados.", df.shape[1])
    return df

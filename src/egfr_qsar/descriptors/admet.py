"""Proxies ADMET reprodutíveis calculados localmente com RDKit.

Diferentemente de pkCSM/SwissADME (submissão web, sem API pública estável), aqui
calculamos descritores e regras farmacocinéticas/druglikeness de forma totalmente
offline e versionável — preservando a reprodutibilidade do pipeline. As regras
seguem heurísticas consagradas (Lipinski, Veber, Ghose, Egan) e o escore QED.

Se desejado, saídas manuais de pkCSM/SwissADME podem ser unidas posteriormente
via :func:`merge_external_admet` (slot opcional descrito na metodologia).
"""

from __future__ import annotations

import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def compute_admet_descriptors(smiles: pd.Series) -> pd.DataFrame:
    """Calcula proxies ADMET/druglikeness por molécula.

    Inclui propriedades físico-químicas-chave (MW, LogP, TPSA, HBD, HBA, rotáveis,
    anéis aromáticos, frações sp3), o escore QED e flags de regras de
    druglikeness (Lipinski, Veber, Ghose, Egan).

    Parameters
    ----------
    smiles : pandas.Series
        SMILES padronizados.

    Returns
    -------
    pandas.DataFrame
        ~20 colunas com prefixo ``ADMET_``.
    """
    from rdkit import Chem
    from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, rdMolDescriptors

    records: list[dict[str, float]] = []
    n_failed = 0
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            records.append({})
            n_failed += 1
            continue
        try:
            mw = Descriptors.MolWt(mol)  # type: ignore[attr-defined]
            logp = Crippen.MolLogP(mol)  # type: ignore[attr-defined]
            tpsa = rdMolDescriptors.CalcTPSA(mol)
            hbd = Lipinski.NumHDonors(mol)  # type: ignore[attr-defined]
            hba = Lipinski.NumHAcceptors(mol)  # type: ignore[attr-defined]
            rotb = Descriptors.NumRotatableBonds(mol)  # type: ignore[attr-defined]
            mr = Crippen.MolMR(mol)  # type: ignore[attr-defined]
            n_atoms = mol.GetNumHeavyAtoms()

            # Regras de druglikeness (1 = passa).
            lipinski = int(mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10)
            veber = int(rotb <= 10 and tpsa <= 140)
            ghose = int(
                160 <= mw <= 480 and -0.4 <= logp <= 5.6 and 40 <= mr <= 130 and 20 <= n_atoms <= 70
            )
            egan = int(tpsa <= 131.6 and -1.0 <= logp <= 5.88)

            records.append(
                {
                    "MW": mw,
                    "LogP": logp,
                    "TPSA": tpsa,
                    "HBD": hbd,
                    "HBA": hba,
                    "RotatableBonds": rotb,
                    "MolMR": mr,
                    "HeavyAtoms": n_atoms,
                    "AromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
                    "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
                    "QED": QED.qed(mol),
                    "Lipinski_pass": lipinski,
                    "Veber_pass": veber,
                    "Ghose_pass": ghose,
                    "Egan_pass": egan,
                }
            )
        except Exception:  # noqa: BLE001
            records.append({})
            n_failed += 1
    if n_failed:
        logger.warning("ADMET: %d moléculas com falha.", n_failed)

    df = pd.DataFrame.from_records(records, index=smiles.index)
    df.columns = [f"ADMET_{c}" for c in df.columns]
    return df


def merge_external_admet(
    descriptors: pd.DataFrame,
    external_csv: str,
    *,
    key: str = "smiles",
) -> pd.DataFrame:
    """Une (opcionalmente) descritores ADMET exportados de pkCSM/SwissADME.

    Slot manual: o usuário submete os SMILES à ferramenta web, exporta o CSV e
    o une por chave. Mantém o pipeline principal offline e reprodutível.

    Parameters
    ----------
    descriptors : pandas.DataFrame
        Matriz de descritores local (deve conter a coluna-chave).
    external_csv : str
        Caminho do CSV exportado externamente.
    key : str, optional
        Coluna de junção (padrão ``smiles``).

    Returns
    -------
    pandas.DataFrame
        Descritores enriquecidos (prefixo ``EXT_`` nas colunas externas).

    Raises
    ------
    KeyError
        Se a coluna-chave não existir em ambos os DataFrames.
    """
    ext = pd.read_csv(external_csv)
    if key not in descriptors.columns or key not in ext.columns:
        raise KeyError(f"Coluna-chave '{key}' ausente em um dos DataFrames.")
    ext = ext.rename(columns={c: f"EXT_{c}" for c in ext.columns if c != key})
    return descriptors.merge(ext, on=key, how="left")

"""Cliente para extração de bioatividades de EGFR a partir do ChEMBL.

Usa o ``chembl_webresource_client`` oficial (EMBL-EBI). A consulta filtra
atividades de IC50 (nM) medidas em ensaios bioquímicos diretos para o alvo
``CHEMBL203`` (EGFR humano), conforme a metodologia do TCC.

Referências de protocolo: Chen et al. (2020); Concu & Cordeiro (2018); Li et al. (2020).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

# Campos retornados pela API que interessam à modelagem.
_ACTIVITY_FIELDS: list[str] = [
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "assay_chembl_id",
    "assay_type",
    "target_chembl_id",
    "target_organism",
    "document_chembl_id",
]


def fetch_egfr_bioactivities(
    target_chembl_id: str = "CHEMBL203",
    standard_type: str = "IC50",
    standard_units: str = "nM",
    target_organism: str = "Homo sapiens",
    standard_relation: str = "=",
    assay_type: str = "B",
    pchembl_only: bool = False,
) -> pd.DataFrame:
    """Extrai bioatividades de EGFR do ChEMBL.

    Parameters
    ----------
    target_chembl_id : str, optional
        Identificador do alvo (padrão ``CHEMBL203`` = EGFR).
    standard_type : str, optional
        Tipo de atividade (padrão ``IC50``).
    standard_units : str, optional
        Unidade padrão exigida (padrão ``nM``).
    target_organism : str, optional
        Organismo-alvo (padrão ``Homo sapiens``).
    standard_relation : str, optional
        Relação da medida; ``=`` mantém apenas valores exatos.
    assay_type : str, optional
        Tipo de ensaio; ``B`` = binding/bioquímico.
    pchembl_only : bool, optional
        Se ``True``, retém apenas registros com ``pchembl_value`` preenchido.

    Returns
    -------
    pandas.DataFrame
        Bioatividades brutas (uma linha por medida).

    Raises
    ------
    ImportError
        Se ``chembl_webresource_client`` não estiver instalado.
    RuntimeError
        Se a consulta à API falhar.
    """
    try:
        from chembl_webresource_client.new_client import new_client
    except ImportError as exc:  # pragma: no cover - depende do ambiente
        raise ImportError(
            "chembl_webresource_client não instalado. "
            "Use 'conda env create -f environment.yml'."
        ) from exc

    logger.info("Consultando ChEMBL para alvo %s (%s, %s)...",
                target_chembl_id, standard_type, standard_units)

    filters: dict[str, Any] = {
        "target_chembl_id": target_chembl_id,
        "standard_type": standard_type,
        "standard_units": standard_units,
        "standard_relation": standard_relation,
        "assay_type": assay_type,
        "target_organism": target_organism,
    }

    try:
        activity = new_client.activity  # type: ignore[attr-defined]
        query = activity.filter(**filters).only(_ACTIVITY_FIELDS)
        records = list(query)
    except Exception as exc:  # noqa: BLE001 - rede/API são imprevisíveis
        raise RuntimeError(f"Falha ao consultar a API ChEMBL: {exc}") from exc

    df = pd.DataFrame.from_records(records)
    logger.info("Recebidos %d registros brutos.", len(df))

    if df.empty:
        logger.warning("Nenhum registro retornado para os filtros informados.")
        return df

    # Coerção numérica e remoção de valores ausentes essenciais.
    df["standard_value"] = pd.to_numeric(df.get("standard_value"), errors="coerce")
    df = df.dropna(subset=["canonical_smiles", "standard_value"])
    df = df[df["standard_value"] > 0]

    if pchembl_only and "pchembl_value" in df.columns:
        df = df.dropna(subset=["pchembl_value"])

    logger.info("Após limpeza mínima: %d registros válidos.", len(df))
    return df.reset_index(drop=True)

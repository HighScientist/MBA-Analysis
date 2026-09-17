"""Cliente para extração de bioatividades de EGFR a partir do ChEMBL.

Usa a REST API JSON do ChEMBL (EMBL-EBI) diretamente via ``requests``, sem
depender do ``chembl_webresource_client`` (cujo endpoint /spore apresenta
instabilidade intermitente). A consulta filtra atividades de IC50 (nM) medidas
em ensaios bioquímicos diretos para o alvo ``CHEMBL203`` (EGFR humano).

Referências de protocolo: Chen et al. (2020); Concu & Cordeiro (2018); Li et al. (2020).
"""

from typing import Any

import pandas as pd
import requests

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
_PAGE_SIZE = 1000

_ACTIVITY_FIELDS = [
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
    """Extrai bioatividades de EGFR do ChEMBL via REST API.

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
    RuntimeError
        Se a consulta à API falhar.
    """
    logger.info(
        "Consultando ChEMBL REST API para alvo %s (%s, %s)...",
        target_chembl_id,
        standard_type,
        standard_units,
    )

    params: dict[str, Any] = {
        "target_chembl_id": target_chembl_id,
        "standard_type": standard_type,
        "standard_units": standard_units,
        "standard_relation": standard_relation,
        "assay_type": assay_type,
        "target_organism": target_organism,
        "limit": _PAGE_SIZE,
        "offset": 0,
    }

    records: list[dict] = []
    session = requests.Session()

    try:
        while True:
            resp = session.get(_BASE_URL, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            page = data.get("activities", [])
            records.extend(page)
            total = data.get("page_meta", {}).get("total_count", 0)
            offset = params["offset"] + _PAGE_SIZE  # type: ignore[operator]
            logger.info("Recebidos %d / %d registros...", len(records), total)
            if offset >= total or not page:
                break
            params["offset"] = offset
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Falha ao consultar a API ChEMBL: {exc}") from exc

    df = (
        pd.DataFrame.from_records(records, columns=_ACTIVITY_FIELDS)
        if records
        else pd.DataFrame(columns=_ACTIVITY_FIELDS)
    )
    logger.info("Recebidos %d registros brutos.", len(df))

    if df.empty:
        logger.warning("Nenhum registro retornado para os filtros informados.")
        return df

    df["standard_value"] = pd.to_numeric(df.get("standard_value"), errors="coerce")  # type: ignore[call-overload]
    df = df.dropna(subset=["canonical_smiles", "standard_value"])
    df = df[df["standard_value"] > 0]

    if pchembl_only and "pchembl_value" in df.columns:
        df = df.dropna(subset=["pchembl_value"])

    logger.info("Após limpeza mínima: %d registros válidos.", len(df))
    return df.reset_index(drop=True)

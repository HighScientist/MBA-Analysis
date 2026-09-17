"""Filtros de druglikeness e de alerta estrutural para triagem prospectiva.

Os filtros aqui não são um juízo sobre a molécula — são um juízo sobre o **custo de
errar**. Uma triagem virtual entrega uma lista para alguém comprar ou sintetizar, e cada
composto que chega ao ensaio por um motivo espúrio consome orçamento real.

Três famílias, com propósitos diferentes:

**Druglikeness** (Lipinski, Veber, QED). Descrevem a região do espaço químico de onde
vieram os fármacos orais conhecidos. São descritivas, não prescritivas: violá-las não
impede atividade, e vários inibidores de quinase aprovados violam Lipinski. Por isso o
critério é "no máximo uma violação", e não "zero".

**Alertas estruturais** (PAINS, Brenk). PAINS marca subestruturas que produzem
falso-positivo em ensaio por interferência com a leitura — agregação, redox,
fluorescência — e não por ligação ao alvo. Brenk marca grupos reativos ou tóxicos. Aqui o
filtro é duro: o custo de um falso-positivo em ensaio é alto.

**Sintetizabilidade** (SAscore). Um composto impossível de sintetizar não é candidato,
por melhor que seja a predição.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "FilterCriteria",
    "apply_filters",
    "brenk_alert_names",
    "compute_filter_properties",
]


@dataclass(frozen=True)
class FilterCriteria:
    """Critérios de aprovação da triagem.

    Os valores padrão são os **genéricos** da literatura. Os valores efetivamente
    usados vêm de ``config.yaml`` e foram calibrados de modo que os seis inibidores de
    EGFR aprovados sobrevivam ao funil — ver a nota no bloco ``screening.filters``.
    """

    lipinski_max_violations: int = 1
    exclude_pains: bool = True
    exclude_brenk: bool = True
    qed_min: float = 0.4
    sascore_max: float = 6.0
    mw_max: float = 700.0
    rotatable_max: int = 10
    tpsa_max: float = 140.0


def _catalog(kind: str) -> Any:  # noqa: ANN401
    """Devolve o catálogo de filtros do RDKit para PAINS ou Brenk."""
    from rdkit.Chem import FilterCatalog

    params = FilterCatalog.FilterCatalogParams()
    mapping = {
        "pains": FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS,
        "brenk": FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK,
    }
    params.AddCatalog(mapping[kind])
    return FilterCatalog.FilterCatalog(params)


def compute_filter_properties(smiles: list[str], *, n_jobs: int = -1) -> pd.DataFrame:
    """Calcula as propriedades usadas pelos filtros de triagem.

    Parameters
    ----------
    smiles : list[str]
        SMILES padronizados.
    n_jobs : int, optional
        Paralelismo (``-1`` usa todos os núcleos).

    Returns
    -------
    pandas.DataFrame
        Uma linha por composto com MW, LogP, TPSA, HBD, HBA, ligações rotáveis, QED,
        SAscore, número de violações de Lipinski, aprovação em Veber e as flags de
        PAINS e Brenk.
    """
    from joblib import Parallel, delayed
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    def _one(smi: str) -> dict[str, Any]:
        import os
        import sys

        from rdkit import Chem
        from rdkit.Chem import QED, Crippen, Descriptors, Lipinski, RDConfig, rdMolDescriptors

        # O SAscore vive nos contribs do RDKit e não é importável por padrão.
        sascore_path = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if sascore_path not in sys.path:
            sys.path.append(sascore_path)
        import sascorer  # type: ignore[import-not-found]

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return {"valido": False}

        mw = float(Descriptors.MolWt(mol))
        logp = float(Crippen.MolLogP(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        rotatable = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])

        return {
            "valido": True,
            "mw": mw,
            "logp": logp,
            "tpsa": tpsa,
            "hbd": hbd,
            "hba": hba,
            "rotatable_bonds": rotatable,
            "qed": float(QED.qed(mol)),
            "sascore": float(sascorer.calculateScore(mol)),
            "lipinski_violations": violations,
        }

    logger.info("Calculando propriedades de filtro para %d compostos...", len(smiles))
    records = Parallel(n_jobs=n_jobs, batch_size=256)(delayed(_one)(s) for s in smiles)
    frame = pd.DataFrame(records)

    # Os catálogos de filtro são caros de construir; um por processo, não um por molécula.
    def _alerts(chunk: list[str]) -> list[tuple[bool, bool]]:
        from rdkit import Chem

        pains, brenk = _catalog("pains"), _catalog("brenk")
        out: list[tuple[bool, bool]] = []
        for smi in chunk:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                out.append((False, False))
                continue
            out.append((pains.HasMatch(mol), brenk.HasMatch(mol)))
        return out

    size = max(1, len(smiles) // 32)
    chunks = [smiles[i : i + size] for i in range(0, len(smiles), size)]
    alert_results = Parallel(n_jobs=n_jobs)(delayed(_alerts)(c) for c in chunks)
    flat = [item for chunk in alert_results for item in chunk]
    frame["pains_hit"] = [a for a, _ in flat]
    frame["brenk_hit"] = [b for _, b in flat]
    return frame


def brenk_alert_names(smiles: list[str]) -> list[list[str]]:
    """Nomes dos alertas de Brenk que disparam em cada molécula.

    O booleano ``brenk_hit`` diz *que* houve alerta; não diz **qual**. O manuscrito
    afirmava que os inibidores aprovados são sinalizados por um alerta de cadeia
    alifática, casando com as suas cadeias solubilizantes — afirmação sobre o mecanismo
    do filtro que o booleano não sustenta nem desmente. Esta função produz o artefato que
    a sustenta, ou que a refuta.

    Parameters
    ----------
    smiles : list[str]
        SMILES das moléculas a inspecionar.

    Returns
    -------
    list[list[str]]
        Uma lista de descrições por molécula, vazia quando nenhum alerta dispara.
    """
    from rdkit import Chem

    catalogo = _catalog("brenk")
    saida: list[list[str]] = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            saida.append([])
            continue
        saida.append(sorted({str(m.GetDescription()) for m in catalogo.GetMatches(mol)}))
    return saida


def apply_filters(properties: pd.DataFrame, criteria: FilterCriteria) -> pd.DataFrame:
    """Aplica os critérios e devolve as máscaras, uma coluna por critério.

    Devolver as máscaras separadamente — em vez de só o booleano final — é o que
    permite montar o funil de triagem com o ``n`` em cada etapa, do mesmo jeito que o
    funil de curadoria.

    Parameters
    ----------
    properties : pandas.DataFrame
        Saída de :func:`compute_filter_properties`.
    criteria : FilterCriteria
        Critérios de aprovação.

    Returns
    -------
    pandas.DataFrame
        Uma coluna booleana por critério mais ``aprovado``, o "e" lógico de todas.
    """
    masks = pd.DataFrame(index=properties.index)
    masks["estrutura_valida"] = properties.get(
        "valido", pd.Series(False, index=properties.index)
    ).fillna(False)
    masks["lipinski"] = properties["lipinski_violations"].le(criteria.lipinski_max_violations)
    # Veber é avaliado aqui, e não no cálculo das propriedades, para que os limites
    # fiquem sob controle da configuração em vez de embutidos no descritor.
    masks["veber"] = properties["rotatable_bonds"].le(criteria.rotatable_max) & properties[
        "tpsa"
    ].le(criteria.tpsa_max)
    masks["qed"] = properties["qed"].ge(criteria.qed_min)
    masks["sascore"] = properties["sascore"].le(criteria.sascore_max)
    masks["peso_molecular"] = properties["mw"].le(criteria.mw_max)
    if criteria.exclude_pains:
        masks["sem_pains"] = ~properties["pains_hit"].fillna(False)
    if criteria.exclude_brenk:
        masks["sem_brenk"] = ~properties["brenk_hit"].fillna(False)

    masks = masks.fillna(False).astype(bool)
    masks["aprovado"] = masks.all(axis=1)
    logger.info(
        "Filtros de triagem: %d de %d compostos aprovados (%.1f%%).",
        int(masks["aprovado"].sum()),
        len(masks),
        100.0 * float(masks["aprovado"].mean()),
    )
    return masks

"""Funil de curadoria auditável para bioatividades de EGFR.

Este módulo substitui a curadoria monolítica de :mod:`egfr_qsar.curation.standardize`
por um funil em que **cada etapa registra quantos registros entraram, quantos saíram e
por quê**. O registro é o artefato que vira a figura de fluxo de curadoria do TCC — sem
ele, o número final de compostos é uma afirmação sem evidência.

As etapas seguem as boas práticas consolidadas de curadoria de dados QSAR
(Fourches et al., 2010; Fourches et al., 2016): padronização estrutural antes de
qualquer deduplicação, remoção de registros fora da faixa de medida plausível,
verificação de concordância entre réplicas e deduplicação por identificador estrutural
canônico.

Três decisões deste funil não existiam na versão anterior e mudam o conjunto final:

1. **Padronização via ``chembl_structure_pipeline``** — a mesma rotina que o ChEMBL
   aplica internamente, em vez de uma sequência ad hoc de chamadas ao ``MolStandardize``.
2. **Faixa de atividade plausível** — registros fora de ``pIC50 ∈ [3, 12]`` (IC50 entre
   1 mM e 1 pM) são erro de unidade ou de anotação na fonte, não potência real.
3. **Concordância entre réplicas** — compostos cujas medidas repetidas divergem mais que
   um limiar em unidades de log são descartados por serem irreconciliáveis, em vez de
   mascarados por uma mediana.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "CurationReport",
    "CurationStep",
    "curate_bioactivities",
    "murcko_scaffold",
    "standardize_structure",
]


@dataclass(frozen=True)
class CurationStep:
    """Registro de uma etapa do funil de curadoria.

    Parameters
    ----------
    name : str
        Nome da etapa, como aparecerá na figura de fluxo.
    unit : str
        Unidade contada (``registros`` ou ``compostos``).
    n_in : int
        Quantidade que entrou na etapa.
    n_out : int
        Quantidade que saiu da etapa.
    criterion : str
        Critério aplicado, em pt-BR, autoexplicativo.
    """

    name: str
    unit: str
    n_in: int
    n_out: int
    criterion: str

    @property
    def n_removed(self) -> int:
        """Quantidade removida pela etapa."""
        return self.n_in - self.n_out


@dataclass
class CurationReport:
    """Relatório completo do funil, serializável para JSON."""

    steps: list[CurationStep] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def add(self, name: str, unit: str, n_in: int, n_out: int, criterion: str) -> None:
        """Acrescenta uma etapa ao relatório e a registra no log."""
        step = CurationStep(name=name, unit=unit, n_in=n_in, n_out=n_out, criterion=criterion)
        self.steps.append(step)
        logger.info(
            "[funil] %-38s %7d -> %7d  (-%d %s)",
            step.name,
            step.n_in,
            step.n_out,
            step.n_removed,
            step.unit,
        )

    def to_dict(self) -> dict[str, Any]:
        """Converte o relatório para dicionário serializável."""
        return {
            "params": self.params,
            "steps": [{**asdict(s), "n_removed": s.n_removed} for s in self.steps],
        }

    def to_frame(self) -> pd.DataFrame:
        """Converte o relatório para tabela (uma linha por etapa)."""
        return pd.DataFrame([{**asdict(s), "n_removed": s.n_removed} for s in self.steps])


def standardize_structure(smiles: str) -> tuple[str | None, str | None]:
    """Padroniza um SMILES e devolve ``(smiles_canônico, inchikey)``.

    Aplica o ``chembl_structure_pipeline``: normalização de grupos funcionais,
    remoção de sais/solventes (molécula-pai) e neutralização, seguidos da forma
    canônica do RDKit. A estereoquímica é preservada — ela distingue enantiômeros
    com potências diferentes e não pode ser descartada em silêncio.

    Parameters
    ----------
    smiles : str
        SMILES de entrada, como veio do ChEMBL.

    Returns
    -------
    tuple[str | None, str | None]
        SMILES canônico e InChIKey; ``(None, None)`` se a estrutura for inválida.
    """
    from chembl_structure_pipeline import standardizer
    from rdkit import Chem

    if not isinstance(smiles, str) or not smiles.strip():
        return None, None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None

    try:
        mol = standardizer.standardize_mol(mol)
        parent, _ = standardizer.get_parent_mol(mol)
        if parent is None or parent.GetNumAtoms() == 0:
            return None, None
        canonical = Chem.MolToSmiles(parent, canonical=True)
        return canonical, str(Chem.MolToInchiKey(parent))
    except Exception as exc:  # noqa: BLE001 — RDKit/CSP levantam exceções heterogêneas
        logger.debug("Padronização falhou para '%s': %s", smiles, exc)
        return None, None


def murcko_scaffold(smiles: str, *, generic: bool = False) -> str | None:
    """Calcula o esqueleto de Murcko de um SMILES.

    Parameters
    ----------
    smiles : str
        SMILES canônico da molécula.
    generic : bool, optional
        Se ``True``, retorna o esqueleto genérico (todos os átomos convertidos em
        carbono e todas as ligações em simples), que agrupa quimiotipos de forma mais
        agressiva. Se ``False``, retorna o esqueleto de Murcko convencional.

    Returns
    -------
    str | None
        SMILES do esqueleto, string vazia para moléculas acíclicas, ou ``None`` se a
        estrutura for inválida.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if generic:
            scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
        return str(Chem.MolToSmiles(scaffold, canonical=True))
    except Exception:  # noqa: BLE001
        return None


def _molecular_properties(smiles: str) -> tuple[float, bool]:
    """Retorna ``(peso_molecular, contém_carbono)`` para um SMILES canônico."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return float("nan"), False
    has_carbon = any(atom.GetSymbol() == "C" for atom in mol.GetAtoms())
    return float(Descriptors.MolWt(mol)), has_carbon


def curate_bioactivities(
    raw: pd.DataFrame,
    *,
    smiles_col: str = "canonical_smiles",
    value_col: str = "standard_value",
    standard_type: str = "IC50",
    standard_units: str = "nM",
    standard_relation: str = "=",
    assay_type: str = "B",
    pic50_min: float = 3.0,
    pic50_max: float = 12.0,
    mw_min: float = 100.0,
    mw_max: float = 900.0,
    max_replicate_log_range: float = 1.0,
    active_threshold: float = 6.0,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, CurationReport]:
    """Executa o funil de curadoria completo sobre bioatividades brutas do ChEMBL.

    Parameters
    ----------
    raw : pandas.DataFrame
        Tabela bruta do ChEMBL, uma linha por medida.
    smiles_col, value_col : str, optional
        Colunas de estrutura e de valor de IC50 (nM).
    standard_type, standard_units, standard_relation, assay_type : str, optional
        Critérios de homogeneidade do ensaio. Registros que divergem são descartados.
    pic50_min, pic50_max : float, optional
        Faixa de pIC50 considerada fisicamente plausível para um ensaio bioquímico.
    mw_min, mw_max : float, optional
        Faixa de peso molecular aceita (Da).
    max_replicate_log_range : float, optional
        Amplitude máxima tolerada, em unidades de log, entre medidas repetidas do
        mesmo composto. Acima disso o composto é descartado por irreconciliável.
    active_threshold : float, optional
        Limiar de pIC50 para o rótulo binário de atividade.
    n_jobs : int, optional
        Paralelismo do RDKit via joblib (``-1`` usa todos os núcleos).

    Returns
    -------
    tuple[pandas.DataFrame, CurationReport]
        Conjunto curado (uma linha por composto) e o relatório do funil.

    Raises
    ------
    KeyError
        Se uma coluna obrigatória estiver ausente.
    ValueError
        Se o conjunto ficar vazio após a curadoria.
    """
    from joblib import Parallel, delayed

    for col in (smiles_col, value_col):
        if col not in raw.columns:
            raise KeyError(f"Coluna obrigatória ausente na tabela bruta: '{col}'")

    report = CurationReport(
        params={
            "standard_type": standard_type,
            "standard_units": standard_units,
            "standard_relation": standard_relation,
            "assay_type": assay_type,
            "pic50_range": [pic50_min, pic50_max],
            "mw_range": [mw_min, mw_max],
            "max_replicate_log_range": max_replicate_log_range,
            "active_threshold": active_threshold,
        }
    )

    work = raw.copy()
    report.add(
        "Registros brutos do ChEMBL", "registros", len(work), len(work), "conjunto de partida"
    )

    # --- 1. Homogeneidade do ensaio ------------------------------------------------
    n_in = len(work)
    for col, expected in (
        ("standard_type", standard_type),
        ("standard_units", standard_units),
        ("standard_relation", standard_relation),
        ("assay_type", assay_type),
    ):
        if col in work.columns:
            work = work[work[col].astype(str) == expected]
    report.add(
        "Ensaio homogêneo",
        "registros",
        n_in,
        len(work),
        f"{standard_type} em {standard_units}, relação '{standard_relation}', "
        f"ensaio '{assay_type}'",
    )

    # --- 2. Valor de atividade utilizável ------------------------------------------
    n_in = len(work)
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[value_col, smiles_col])
    work = work[work[value_col] > 0]
    report.add(
        "Valor de IC50 numérico e positivo",
        "registros",
        n_in,
        len(work),
        "IC50 > 0 e SMILES presente",
    )

    # --- 3. Faixa de atividade plausível -------------------------------------------
    n_in = len(work)
    work["pIC50"] = 9.0 - np.log10(work[value_col].to_numpy(dtype=float))
    work = work[work["pIC50"].between(pic50_min, pic50_max)]
    report.add(
        "Faixa de atividade plausível",
        "registros",
        n_in,
        len(work),
        f"pIC50 entre {pic50_min:g} e {pic50_max:g} (IC50 de 1 mM a 1 pM)",
    )

    # --- 4. Padronização estrutural -------------------------------------------------
    n_in = len(work)
    unique_smiles = work[smiles_col].astype(str).unique().tolist()
    logger.info("Padronizando %d estruturas únicas...", len(unique_smiles))
    standardized = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(standardize_structure)(s) for s in unique_smiles
    )
    smiles_map = {orig: std for orig, (std, _) in zip(unique_smiles, standardized, strict=True)}
    inchikey_map = {orig: key for orig, (_, key) in zip(unique_smiles, standardized, strict=True)}
    work["smiles"] = work[smiles_col].astype(str).map(smiles_map)
    work["inchikey"] = work[smiles_col].astype(str).map(inchikey_map)
    work = work.dropna(subset=["smiles", "inchikey"])
    report.add(
        "Padronização estrutural",
        "registros",
        n_in,
        len(work),
        "chembl_structure_pipeline: normalização, molécula-pai (sais/solventes), neutralização",
    )

    # --- 5. Filtros físico-químicos --------------------------------------------------
    n_in = len(work)
    unique_std = work["smiles"].unique().tolist()
    props = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(_molecular_properties)(s) for s in unique_std
    )
    mw_map = {s: p[0] for s, p in zip(unique_std, props, strict=True)}
    carbon_map = {s: p[1] for s, p in zip(unique_std, props, strict=True)}
    work["mw"] = work["smiles"].map(mw_map)
    work = work[work["smiles"].map(carbon_map).fillna(False).astype(bool)]
    report.add(
        "Remoção de espécies inorgânicas", "registros", n_in, len(work), "estrutura sem carbono"
    )

    n_in = len(work)
    work = work[work["mw"].between(mw_min, mw_max)]
    report.add(
        "Faixa de peso molecular",
        "registros",
        n_in,
        len(work),
        f"MW entre {mw_min:g} e {mw_max:g} Da",
    )

    # --- 6. Deduplicação por InChIKey, com verificação de concordância ---------------
    n_records = len(work)
    grouped = work.groupby("inchikey", sort=False)
    agg = grouped.agg(
        smiles=("smiles", "first"),
        mw=("mw", "first"),
        n_records=("pIC50", "size"),
        pIC50=("pIC50", "median"),
        pic50_min_obs=("pIC50", "min"),
        pic50_max_obs=("pIC50", "max"),
    ).reset_index()
    if "molecule_chembl_id" in work.columns:
        first_id = grouped["molecule_chembl_id"].first().rename("molecule_chembl_id")
        agg = agg.merge(first_id, on="inchikey", how="left")
    agg["pic50_log_range"] = agg["pic50_max_obs"] - agg["pic50_min_obs"]
    report.add(
        "Deduplicação por InChIKey",
        "compostos",
        n_records,
        len(agg),
        "agregação pela mediana de pIC50 entre réplicas do mesmo composto",
    )

    n_in = len(agg)
    replicated = agg["n_records"] > 1
    discordant = replicated & (agg["pic50_log_range"] > max_replicate_log_range)
    agg = agg[~discordant]
    report.add(
        "Concordância entre réplicas",
        "compostos",
        n_in,
        len(agg),
        (
            f"amplitude entre medidas repetidas ≤ {max_replicate_log_range:g} unidade de log "
            f"({int(replicated.sum())} compostos tinham réplicas)"
        ),
    )

    if agg.empty:
        raise ValueError("O funil de curadoria eliminou todos os compostos — revise os critérios.")

    # --- 7. Rótulo binário e esqueleto de Murcko -------------------------------------
    agg["active"] = (agg["pIC50"] >= active_threshold).astype(int)
    scaffolds = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(murcko_scaffold)(s) for s in agg["smiles"]
    )
    agg["murcko_scaffold"] = scaffolds
    agg["murcko_scaffold"] = agg["murcko_scaffold"].fillna("")

    columns = [
        "inchikey",
        "molecule_chembl_id",
        "smiles",
        "murcko_scaffold",
        "mw",
        "n_records",
        "pIC50",
        "pic50_log_range",
        "active",
    ]
    out = agg[[c for c in columns if c in agg.columns]].reset_index(drop=True)

    logger.info(
        "Curadoria concluída: %d compostos | ativos=%d (%.1f%%) | esqueletos únicos=%d",
        len(out),
        int(out["active"].sum()),
        100.0 * float(out["active"].mean()),
        out["murcko_scaffold"].nunique(),
    )
    return out, report

"""Preparação de ligantes para docking: protonação a pH fisiológico, 3D e PDBQT.

Esta etapa fecha uma lacuna que o pipeline de descritores 3D não precisa fechar, mas o
docking precisa: **estado de protonação**. Os confôrmeros usados para descritores partem
da forma neutra padronizada, que é a escolha certa para comparabilidade de descritores.
Para docking, essa escolha está errada — um ácido carboxílico neutro e o seu
carboxilato têm cargas parciais e padrões de ligação de hidrogênio diferentes, e o
AutoDock pontua os dois de forma diferente sem emitir nenhum aviso.

O protocolo aqui é, portanto, independente:

1. **Dimorphite-DL** a pH 7,4, retendo o protômero dominante. A limitação declarada é
   que apenas um protômero é dockado por composto; enumerar todos multiplicaria o custo
   e exigiria um critério de consenso que este trabalho não define.
2. **Exclusão de elementos sem parâmetro** no campo de força AutoDock 4.2 (boro,
   selênio, silício), com contagem registrada.
3. **Geração de confôrmero 3D** sobre a forma protonada, com hidrogênios explícitos.
4. **Meeko** para tipagem de átomos, cargas de Gasteiger e árvore de torções.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from egfr_qsar.docking.grids import UNSUPPORTED_ELEMENTS
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["LigandPreparation", "prepare_ligand", "prepare_ligands"]


@dataclass(frozen=True)
class LigandPreparation:
    """Resultado da preparação de um ligante para docking."""

    index: int
    ligand_id: str
    status: str
    protonated_smiles: str | None
    pdbqt: str | None
    n_torsions: int
    detail: str = ""


def _unsupported_elements(mol: object) -> set[str]:
    """Retorna os elementos da molécula sem parametrização no AutoDock 4.2."""
    symbols = {atom.GetSymbol() for atom in mol.GetAtoms()}  # type: ignore[attr-defined]
    return symbols & UNSUPPORTED_ELEMENTS


def prepare_ligand(
    smiles: str,
    ligand_id: str,
    index: int,
    *,
    seed: int = 42,
    max_iters: int = 500,
) -> LigandPreparation:
    """Prepara um ligante já protonado para docking, devolvendo o texto do PDBQT.

    Parameters
    ----------
    smiles : str
        SMILES já no estado de protonação desejado.
    ligand_id : str
        Identificador do composto (InChIKey), usado como nome no PDBQT.
    index : int
        Posição na tabela de entrada.
    seed : int, optional
        Semente do ETKDG.
    max_iters : int, optional
        Iterações da minimização MMFF.

    Returns
    -------
    LigandPreparation
        Estado da preparação. Falhas ficam registradas com o motivo, nunca silenciadas.
    """
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return LigandPreparation(index, ligand_id, "invalid_smiles", smiles, None, 0)

    exotic = _unsupported_elements(mol)
    if exotic:
        return LigandPreparation(
            index,
            ligand_id,
            "unsupported_element",
            smiles,
            None,
            0,
            detail=",".join(sorted(exotic)),
        )

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        params.enforceChirality = False
        if AllChem.EmbedMolecule(mol, params) != 0:
            return LigandPreparation(index, ligand_id, "embed_failed", smiles, None, 0)

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=max_iters, mmffVariant="MMFF94s")
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=max_iters)
    except Exception as exc:  # noqa: BLE001 — minimização é opcional para o docking
        logger.debug("Minimização do ligante %s falhou: %s", ligand_id, exc)

    try:
        preparator = MoleculePreparation()
        setups = preparator.prepare(mol)
        if not setups:
            return LigandPreparation(index, ligand_id, "meeko_failed", smiles, None, 0)
        pdbqt_string, is_ok, error = PDBQTWriterLegacy.write_string(setups[0])
        if not is_ok:
            return LigandPreparation(
                index, ligand_id, "pdbqt_failed", smiles, None, 0, detail=str(error)[:200]
            )
    except Exception as exc:  # noqa: BLE001 — o Meeko levanta exceções heterogêneas
        return LigandPreparation(
            index,
            ligand_id,
            "meeko_error",
            smiles,
            None,
            0,
            detail=f"{type(exc).__name__}: {exc}"[:200],
        )

    torsions = sum(1 for line in pdbqt_string.splitlines() if line.startswith("BRANCH"))
    # O nome vai no PDBQT para que o resultado do AutoDock-GPU seja rastreável.
    pdbqt_string = f"REMARK  Name = {ligand_id}\n{pdbqt_string}"
    return LigandPreparation(index, ligand_id, "ok", smiles, pdbqt_string, torsions)


def prepare_ligands(
    df: pd.DataFrame,
    *,
    output_dir: str | Path,
    smiles_col: str = "smiles",
    id_col: str = "inchikey",
    ph: float = 7.4,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Protona, embute em 3D e converte para PDBQT um conjunto inteiro de ligantes.

    Parameters
    ----------
    df : pandas.DataFrame
        Tabela com SMILES e identificador.
    output_dir : str | Path
        Diretório onde os PDBQT são gravados, um arquivo por ligante.
    smiles_col, id_col : str, optional
        Nomes das colunas.
    ph : float, optional
        pH para a enumeração de protonação.
    seed : int, optional
        Semente da geração de confôrmero.
    n_jobs : int, optional
        Paralelismo (``-1`` usa todos os núcleos).

    Returns
    -------
    pandas.DataFrame
        Uma linha por ligante, com ``status``, ``protonated_smiles``, ``n_torsions`` e
        o caminho do PDBQT quando houver.

    Raises
    ------
    KeyError
        Se uma coluna obrigatória estiver ausente.
    """
    from dimorphite_dl import protonate_smiles
    from joblib import Parallel, delayed
    from rdkit import RDLogger

    for col in (smiles_col, id_col):
        if col not in df.columns:
            raise KeyError(f"Coluna obrigatória ausente: '{col}'")

    RDLogger.DisableLog("rdApp.*")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    smiles = df[smiles_col].astype(str).tolist()
    ids = df[id_col].astype(str).tolist()

    logger.info("Protonando %d ligantes a pH %.1f (Dimorphite-DL)...", len(smiles), ph)
    protonated: list[str] = []
    for original in smiles:
        try:
            variants = protonate_smiles(original, ph_min=ph, ph_max=ph, max_variants=1)
            protonated.append(variants[0] if variants else original)
        except Exception:  # noqa: BLE001 — a forma neutra é um recuo aceitável e registrável
            protonated.append(original)

    n_changed = sum(1 for a, b in zip(smiles, protonated, strict=True) if a != b)
    logger.info(
        "Protonação alterou %d de %d estruturas (%.1f%%).",
        n_changed,
        len(smiles),
        100.0 * n_changed / max(len(smiles), 1),
    )

    logger.info("Gerando 3D e PDBQT...")
    results: list[LigandPreparation] = Parallel(n_jobs=n_jobs, batch_size=32, verbose=5)(
        delayed(prepare_ligand)(smi, lid, i, seed=seed)
        for i, (smi, lid) in enumerate(zip(protonated, ids, strict=True))
    )

    paths: list[str | None] = []
    for res in results:
        if res.pdbqt is None:
            paths.append(None)
            continue
        path = out_dir / f"{res.ligand_id}.pdbqt"
        path.write_text(res.pdbqt, encoding="utf-8")
        paths.append(str(path))

    summary = pd.DataFrame(
        {
            id_col: ids,
            "smiles": smiles,
            "protonated_smiles": [r.protonated_smiles for r in results],
            "protonation_changed": [a != b for a, b in zip(smiles, protonated, strict=True)],
            "ligand_status": [r.status for r in results],
            "n_torsions": [r.n_torsions for r in results],
            "detail": [r.detail for r in results],
            "pdbqt_path": paths,
        }
    )
    counts = summary["ligand_status"].value_counts().to_dict()
    logger.info("Preparação de ligantes concluída. Status: %s", counts)
    return summary

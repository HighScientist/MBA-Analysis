"""Geração de confôrmeros 3D — base de todo descritor dependente de conformação.

Descritores 3D (WHIM, GETAWAY, RDF, MORSE, momentos de inércia) e fingerprints 3D
(E3FP) só existem sobre coordenadas. A qualidade dessas coordenadas define o teto de
desempenho de qualquer modelo 3D, e por isso o protocolo é explícito e versionado:

1. **ETKDGv3** (Riniker e Landrum, 2015; versão 3 de 2020) para a geração inicial.
   O ETKDG usa termos de torção derivados de estruturas cristalográficas do CSD, o que
   produz geometrias de partida muito melhores que a *distance geometry* pura.
2. **MMFF94s** para minimização, com **UFF** como alternativa quando a molécula não é
   parametrizável pelo MMFF (acontece com organometálicos e alguns heterociclos raros).
3. **Poda por RMSD** para eliminar confôrmeros redundantes antes da minimização, que é
   a etapa cara.
4. **Retenção do confôrmero de menor energia**, registrando a energia e o número de
   confôrmeros que sobreviveram à poda.

A limitação que isso carrega, e que precisa ser declarada: um único confôrmero de menor
energia no vácuo não é necessariamente a conformação bioativa. Descritores 3D
calculados assim medem a forma preferencial isolada, não a forma ligada ao receptor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["ConformerResult", "generate_conformer", "generate_conformers"]


@dataclass(frozen=True)
class ConformerResult:
    """Resultado da geração de confôrmeros para uma molécula.

    Parameters
    ----------
    index : int
        Posição da molécula na tabela de entrada, para religar o resultado.
    molblock : str | None
        Bloco MOL v2000 do confôrmero retido; ``None`` em caso de falha.
    energy : float
        Energia do campo de força do confôrmero retido (kcal/mol).
    n_conformers : int
        Confôrmeros que sobreviveram à poda por RMSD.
    force_field : str
        Campo de força efetivamente usado (``MMFF94s`` ou ``UFF``).
    status : str
        ``ok``, ``embed_failed``, ``optimize_failed`` ou ``invalid_smiles``.
    """

    index: int
    molblock: str | None
    energy: float
    n_conformers: int
    force_field: str
    status: str


def generate_conformer(
    smiles: str,
    index: int,
    *,
    n_confs: int = 10,
    prune_rms_thresh: float = 0.5,
    force_field: str = "MMFF94s",
    max_iters: int = 1000,
    seed: int = 42,
) -> ConformerResult:
    """Gera confôrmeros de uma molécula e retorna o de menor energia.

    Parameters
    ----------
    smiles : str
        SMILES canônico da molécula.
    index : int
        Posição da molécula na tabela de entrada.
    n_confs : int, optional
        Número de confôrmeros a gerar antes da poda.
    prune_rms_thresh : float, optional
        Limiar de RMSD (Å) para descartar confôrmeros redundantes.
    force_field : str, optional
        ``MMFF94s`` (padrão) ou ``UFF``.
    max_iters : int, optional
        Iterações máximas da minimização.
    seed : int, optional
        Semente do ETKDG — sem ela a geração não é reprodutível.

    Returns
    -------
    ConformerResult
        Confôrmero retido e metadados da geração.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ConformerResult(index, None, float("nan"), 0, force_field, "invalid_smiles")

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune_rms_thresh
    params.useSmallRingTorsions = True
    params.numThreads = 1  # o paralelismo vive no nível da molécula, não do confôrmero

    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not conf_ids:
        # Moléculas tensionadas às vezes falham com as restrições do ETKDG; a segunda
        # tentativa relaxa a checagem de quiralidade para não perder o composto.
        params.useRandomCoords = True
        params.enforceChirality = False
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    if not conf_ids:
        return ConformerResult(index, None, float("nan"), 0, force_field, "embed_failed")

    used_ff = force_field
    results: list[tuple[int, float]] = []
    try:
        if force_field.upper().startswith("MMFF") and AllChem.MMFFHasAllMoleculeParams(mol):
            variant = "MMFF94s" if force_field.upper() == "MMFF94S" else "MMFF94"
            converged = AllChem.MMFFOptimizeMoleculeConfs(
                mol, maxIters=max_iters, mmffVariant=variant, numThreads=1
            )
        else:
            used_ff = "UFF"
            converged = AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=max_iters, numThreads=1)
        results = [
            (cid, float(energy)) for cid, (_, energy) in zip(conf_ids, converged, strict=True)
        ]
    except Exception as exc:  # noqa: BLE001 — o RDKit levanta exceções heterogêneas aqui
        logger.debug("Minimização falhou para o índice %d: %s", index, exc)
        return ConformerResult(index, None, float("nan"), len(conf_ids), used_ff, "optimize_failed")

    best_id, best_energy = min(results, key=lambda pair: pair[1])
    molblock = Chem.MolToMolBlock(mol, confId=best_id)
    return ConformerResult(index, molblock, best_energy, len(conf_ids), used_ff, "ok")


def generate_conformers(
    df: pd.DataFrame,
    *,
    smiles_col: str = "smiles",
    id_col: str = "inchikey",
    output_sdf: str | Path,
    n_confs: int = 10,
    prune_rms_thresh: float = 0.5,
    force_field: str = "MMFF94s",
    max_iters: int = 1000,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Gera confôrmeros para uma tabela de moléculas e grava um SDF.

    O SDF resultante preserva a ordem da tabela de entrada e carrega, por molécula, o
    identificador, a energia e o campo de força usado — sem isso não é possível ligar
    um descritor 3D de volta ao composto que o originou.

    Parameters
    ----------
    df : pandas.DataFrame
        Tabela com as colunas de SMILES e de identificador.
    smiles_col, id_col : str, optional
        Nomes das colunas de estrutura e de identificador.
    output_sdf : str | Path
        Caminho do SDF de saída.
    n_confs, prune_rms_thresh, force_field, max_iters, seed : optional
        Parâmetros repassados a :func:`generate_conformer`.
    n_jobs : int, optional
        Paralelismo por molécula (``-1`` usa todos os núcleos).

    Returns
    -------
    pandas.DataFrame
        Uma linha por molécula, com ``status``, ``energy``, ``n_conformers`` e
        ``force_field``. Falhas ficam registradas, não silenciadas.

    Raises
    ------
    KeyError
        Se uma coluna obrigatória estiver ausente.
    """
    from joblib import Parallel, delayed
    from rdkit import Chem, RDLogger

    for col in (smiles_col, id_col):
        if col not in df.columns:
            raise KeyError(f"Coluna obrigatória ausente: '{col}'")

    RDLogger.DisableLog("rdApp.*")  # o volume de avisos de valência polui o log real

    smiles = df[smiles_col].astype(str).tolist()
    logger.info(
        "Gerando confôrmeros para %d moléculas (%s, n_confs=%d, poda RMSD=%.2f Å)...",
        len(smiles),
        force_field,
        n_confs,
        prune_rms_thresh,
    )

    results: list[ConformerResult] = Parallel(n_jobs=n_jobs, batch_size=16, verbose=5)(
        delayed(generate_conformer)(
            smi,
            i,
            n_confs=n_confs,
            prune_rms_thresh=prune_rms_thresh,
            force_field=force_field,
            max_iters=max_iters,
            seed=seed,
        )
        for i, smi in enumerate(smiles)
    )

    out_path = Path(output_sdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    identifiers = df[id_col].astype(str).tolist()

    n_written = 0
    with Chem.SDWriter(str(out_path)) as writer:
        for res in results:
            if res.molblock is None:
                continue
            mol = Chem.MolFromMolBlock(res.molblock, removeHs=False)
            if mol is None:
                continue
            mol.SetProp("_Name", identifiers[res.index])
            mol.SetProp("row_index", str(res.index))
            mol.SetProp("conformer_energy", f"{res.energy:.4f}")
            mol.SetProp("force_field", res.force_field)
            mol.SetProp("n_conformers", str(res.n_conformers))
            writer.write(mol)
            n_written += 1

    summary = pd.DataFrame(
        {
            id_col: identifiers,
            "conformer_status": [r.status for r in results],
            "conformer_energy": [r.energy for r in results],
            "n_conformers": [r.n_conformers for r in results],
            "force_field": [r.force_field for r in results],
        }
    )
    status_counts = summary["conformer_status"].value_counts().to_dict()
    logger.info(
        "Confôrmeros gravados em %s: %d moléculas. Status: %s", out_path, n_written, status_counts
    )
    return summary

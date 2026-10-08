"""Etapa 13 do pipeline — ancoragem dos candidatos priorizados na triagem prospectiva.

O funil da triagem terminava numa linha — "selecionados para ancoragem" — que anunciava
uma etapa que nenhum artefato executava: os candidatos priorizados não tinham energia
nenhuma. Uma linha de funil que promete um passo não realizado é pior do que a sua
ausência, porque o leitor conta com um resultado que não existe.

Esta etapa fecha o funil. Reutiliza o mesmo protocolo validado na etapa 7 — mesmos
receptores, mesma grade, mesmo número de corridas independentes, mesma protonação —, de
modo que as energias dos candidatos são comparáveis às do conjunto curado. Comparar com
energia obtida sob outro protocolo não teria sentido.

A execução é retomável pelo mesmo mecanismo da etapa 7: um ligante cujo XML já existe não
é redockado.

Uso
---
    python scripts/pipeline/13_dock_candidates.py [--limit 50] [--receptors 1M17]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from egfr_qsar.docking.gate import require_redocking_passed
from egfr_qsar.docking.ligands import prepare_ligands
from egfr_qsar.docking.runner import collect_results, run_autodock_gpu, write_filelist
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, write_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)

#: Nome do arquivo de candidatos produzido pela etapa de triagem.
CANDIDATES = "candidatos_priorizados.csv"


def load_candidates(tables_dir: Path, limit: int | None) -> pd.DataFrame:
    """Lê os candidatos priorizados, com as colunas que a preparação de ligantes exige."""
    caminho = tables_dir / "screening" / CANDIDATES
    if not caminho.is_file():
        raise FileNotFoundError(
            f"Candidatos ausentes em {caminho}. Rode scripts/pipeline/12_screening.py antes."
        )
    frame = pd.read_csv(caminho)
    faltando = {"inchikey", "smiles"} - set(frame.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes em {caminho.name}: {sorted(faltando)}")
    return frame.head(limit) if limit else frame


def summarise(final: pd.DataFrame, colunas_dg: list[str]) -> dict[str, Any]:
    """Resume a ancoragem dos candidatos e confronta as duas ordenações.

    A pergunta que fecha a triagem não é "qual o ΔG dos candidatos", e sim se a
    priorização por modelo e a estimativa física **concordam**. As duas são independentes
    — o modelo vê a estrutura do ligante, a ancoragem vê o receptor —, de modo que a
    correlação entre elas é um resultado, e não uma verificação de consistência.

    Parameters
    ----------
    final : pandas.DataFrame
        Candidatos priorizados já com as colunas de energia.
    colunas_dg : list[str]
        Colunas de energia, uma por receptor.

    Returns
    -------
    dict[str, Any]
        Resumo por receptor e concordância entre as duas ordenações.
    """
    from scipy.stats import spearmanr

    por_receptor: dict[str, dict[str, float]] = {}
    concordancia: dict[str, dict[str, dict[str, float]]] = {}
    for coluna in colunas_dg:
        energia = final[coluna]
        validos = energia.notna()
        por_receptor[coluna] = {
            "n_com_energia": int(validos.sum()),
            "media": float(energia.mean()),
            "desvio": float(energia.std()),
            "mediana": float(energia.median()),
            "minimo": float(energia.min()),
        }
        acordo: dict[str, dict[str, float]] = {}
        for predicao in ("prob_ativo", "pic50_previsto"):
            if predicao not in final.columns:
                continue
            par = final.loc[validos, [predicao, coluna]].dropna()
            if len(par) < 3:
                continue
            # ΔG mais negativo é melhor e a predição mais alta é melhor: se as duas
            # ordenações concordarem, a correlação esperada é negativa.
            rho, valor_p = spearmanr(par[predicao], par[coluna])
            acordo[predicao] = {"rho": float(rho), "p": float(valor_p), "n": int(len(par))}
        concordancia[coluna] = acordo
    return {
        "n_candidatos": int(len(final)),
        "por_receptor": por_receptor,
        "concordancia_modelo_ancoragem": concordancia,
    }


def main() -> None:
    """Ancora os candidatos priorizados contra os mesmos receptores da etapa 7."""
    parser = argparse.ArgumentParser(
        description="Ancoragem dos candidatos priorizados na triagem prospectiva."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--receptors", default=None, help="Lista separada por vírgula de PDB IDs.")
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--limit", type=int, default=None, help="Limita o nº de ligantes.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.seed))
    dock_cfg = cfg.docking.to_dict()
    tables_dir = Path(cfg.reporting["tables_dir"])
    require_redocking_passed(tables_dir / "docking_validation.json")

    candidatos = load_candidates(tables_dir, args.limit)
    logger.info("Candidatos priorizados: %d.", len(candidatos))

    base_dir = Path(dock_cfg["output_dir"])
    # Diretório próprio: os ligantes da biblioteca externa não se misturam com os do
    # conjunto curado, e a retomada de cada campanha continua independente da outra.
    ligand_dir = ensure_dir(base_dir / "candidate_ligands")
    receptors_dir = base_dir / "receptors"

    status_path = base_dir / "candidate_preparation.csv"
    if status_path.is_file() and len(pd.read_csv(status_path)) == len(candidatos):
        summary = pd.read_csv(status_path)
        logger.info("Preparação de ligantes reaproveitada de %s.", status_path)
    else:
        summary = prepare_ligands(
            candidatos,
            output_dir=ligand_dir,
            ph=float(dock_cfg["ligand_prep"]["ph"]),
            seed=int(cfg.seed),
        )
        write_table(summary, status_path)

    usable = summary[summary["ligand_status"] == "ok"].reset_index(drop=True)
    logger.info(
        "Ligantes prontos: %d de %d. Excluídos: %s",
        len(usable),
        len(summary),
        summary[summary["ligand_status"] != "ok"]["ligand_status"].value_counts().to_dict(),
    )
    if usable.empty:
        logger.error("Nenhum ligante preparado; nada a ancorar.")
        return

    wanted = (
        args.receptors.split(",") if args.receptors else [r["id"] for r in dock_cfg["receptors"]]
    )
    receptors = [r for r in dock_cfg["receptors"] if r["id"] in wanted]

    resultados: list[pd.DataFrame] = []
    for receptor in receptors:
        pdb_id = receptor["id"]
        fld = receptors_dir / f"{pdb_id}.maps.fld"
        out_dir = ensure_dir(base_dir / "candidate_results" / pdb_id)

        todo = [
            (str(row.inchikey), str(row.pdbqt_path))
            for row in usable.itertuples()
            if not (out_dir / f"{row.inchikey}.xml").is_file()
        ]
        logger.info(
            "%s (%s): %d a ancorar, %d já concluídos.",
            pdb_id,
            receptor["label"],
            len(todo),
            len(usable) - len(todo),
        )

        iniciado = time.perf_counter()
        for inicio in range(0, len(todo), args.batch_size):
            lote = todo[inicio : inicio + args.batch_size]
            filelist = write_filelist(fld, lote, out_dir / f"_batch_{inicio:06d}.filelist")
            run_autodock_gpu(
                filelist,
                output_dir=out_dir,
                nrun=int(dock_cfg["nrun"]),
                heuristics=bool(dock_cfg["heuristics"]),
                wsl_distro=dock_cfg["wsl_distro"],
                binary=dock_cfg["autodock_gpu_bin"],
            )
            feitos = inicio + len(lote)
            taxa = feitos / max(time.perf_counter() - iniciado, 1e-9)
            logger.info(
                "%s: %d/%d (%.2f ligantes/s, restam ~%.1f min).",
                pdb_id,
                feitos,
                len(todo),
                taxa,
                (len(todo) - feitos) / max(taxa, 1e-9) / 60,
            )

        frame = collect_results(out_dir, pdb_id, usable["inchikey"].astype(str).tolist())
        resultados.append(frame)
        logger.info("%s: %d resultados coletados.", pdb_id, len(frame))

    if not resultados:
        logger.warning("Nenhum receptor processado.")
        return

    combinado = pd.concat(resultados, ignore_index=True)
    largo = combinado.pivot_table(index="inchikey", columns="receptor_id", values="docking_energy")
    largo.columns = [f"dG_{c}" for c in largo.columns]
    largo = largo.reset_index()

    # A tabela final junta a priorização por modelo à energia física, que é o que permite
    # dizer se as duas ordenações concordam — a pergunta que a etapa existe para responder.
    final = candidatos.merge(largo, on="inchikey", how="left")
    destino = tables_dir / "screening" / "candidatos_ancorados.csv"
    write_table(final, destino)
    write_table(combinado, tables_dir / "screening" / "ancoragem_candidatos_longo.csv")

    colunas_dg = [c for c in final.columns if c.startswith("dG_")]
    resumo = summarise(final, colunas_dg)
    (tables_dir / "screening" / "ancoragem_candidatos_resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Ancoragem dos candidatos concluída ===")
    print(f"  {len(final)} candidatos | {len(colunas_dg)} receptores")
    print(final[colunas_dg].describe().to_string())
    print(f"\n  gravado em {destino}")


if __name__ == "__main__":
    main()

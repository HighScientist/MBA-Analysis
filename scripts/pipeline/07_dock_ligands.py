"""Etapa 7 do pipeline — docking do conjunto curado contra os três receptores de EGFR.

Prepara os ligantes uma única vez (protonação a pH 7,4, 3D, PDBQT) e depois executa o
AutoDock-GPU em lotes contra cada receptor. A execução é **retomável por lote**: um
ligante cujo XML já existe não é redockado, o que permite interromper e continuar sem
perder trabalho — necessário, porque a campanha inteira leva horas.

O ΔG registrado é o ``free_NRG_binding`` da melhor corrida, e o desvio entre as corridas
independentes vai junto: um ligante com desvio alto teve amostragem insuficiente e essa
informação precisa sobreviver até a análise.

Uso
---
    python scripts/pipeline/07_dock_ligands.py [--receptors 1M17] [--batch-size 500]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from egfr_qsar.docking.gate import require_redocking_passed
from egfr_qsar.docking.ligands import prepare_ligands
from egfr_qsar.docking.runner import collect_results, run_autodock_gpu, write_filelist
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, write_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)


def ensure_ligands(cfg, curated: pd.DataFrame, ligand_dir: Path) -> pd.DataFrame:  # noqa: ANN001
    """Prepara os PDBQT dos ligantes, reaproveitando o resultado anterior se existir."""
    status_path = ligand_dir.parent / "ligand_preparation.csv"
    if status_path.is_file():
        summary = pd.read_csv(status_path)
        if len(summary) == len(curated):
            logger.info("Preparação de ligantes reaproveitada de %s.", status_path)
            return summary
        logger.warning(
            "Preparação em disco tem %d linhas contra %d curadas — refazendo.",
            len(summary),
            len(curated),
        )

    summary = prepare_ligands(
        curated,
        output_dir=ligand_dir,
        ph=float(cfg.docking["ligand_prep"]["ph"]),
        seed=int(cfg.seed),
    )
    write_table(summary, status_path)
    return summary


def main() -> None:
    """Executa a campanha de docking sobre todos os receptores."""
    parser = argparse.ArgumentParser(description="Docking do conjunto curado com AutoDock-GPU.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--receptors", default=None, help="Lista separada por vírgula de PDB IDs.")
    parser.add_argument(
        "--batch-size", type=int, default=500, help="Ligantes por chamada do executável."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limita o nº de ligantes (para teste)."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.seed))
    dock_cfg = cfg.docking.to_dict()
    require_redocking_passed(Path(cfg.reporting["tables_dir"]) / "docking_validation.json")

    curated = read_table(Path(cfg.curation["interim_output"]))
    if args.limit:
        curated = curated.head(args.limit)

    base_dir = Path(dock_cfg["output_dir"])
    ligand_dir = ensure_dir(base_dir / "ligands")
    receptors_dir = base_dir / "receptors"

    summary = ensure_ligands(cfg, curated, ligand_dir)
    usable = summary[summary["ligand_status"] == "ok"].reset_index(drop=True)
    excluded = summary[summary["ligand_status"] != "ok"]
    logger.info(
        "Ligantes prontos para docking: %d de %d. Excluídos: %s",
        len(usable),
        len(summary),
        excluded["ligand_status"].value_counts().to_dict(),
    )

    wanted = (
        args.receptors.split(",") if args.receptors else [r["id"] for r in dock_cfg["receptors"]]
    )
    receptors = [r for r in dock_cfg["receptors"] if r["id"] in wanted]

    all_results: list[pd.DataFrame] = []
    for receptor in receptors:
        pdb_id = receptor["id"]
        fld = receptors_dir / f"{pdb_id}.maps.fld"
        out_dir = ensure_dir(base_dir / "results" / pdb_id)

        todo = [
            (str(row.inchikey), str(row.pdbqt_path))
            for row in usable.itertuples()
            if not (out_dir / f"{row.inchikey}.xml").is_file()
        ]
        logger.info(
            "%s (%s): %d ligantes a dockar, %d já concluídos.",
            pdb_id,
            receptor["label"],
            len(todo),
            len(usable) - len(todo),
        )

        started = time.perf_counter()
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            filelist = write_filelist(fld, batch, out_dir / f"_batch_{start:06d}.filelist")
            run_autodock_gpu(
                filelist,
                output_dir=out_dir,
                nrun=int(dock_cfg["nrun"]),
                heuristics=bool(dock_cfg["heuristics"]),
                wsl_distro=dock_cfg["wsl_distro"],
                binary=dock_cfg["autodock_gpu_bin"],
            )
            done = start + len(batch)
            rate = done / max(time.perf_counter() - started, 1e-9)
            logger.info(
                "%s: %d/%d ligantes (%.1f ligantes/s, restam ~%.1f min).",
                pdb_id,
                done,
                len(todo),
                rate,
                (len(todo) - done) / max(rate, 1e-9) / 60,
            )

        frame = collect_results(out_dir, pdb_id, usable["inchikey"].astype(str).tolist())
        all_results.append(frame)
        logger.info("%s: %d resultados coletados.", pdb_id, len(frame))

    if not all_results:
        logger.warning("Nenhum receptor processado.")
        return

    combined = pd.concat(all_results, ignore_index=True)
    wide = combined.pivot_table(index="inchikey", columns="receptor_id", values="docking_energy")
    wide.columns = [f"dG_{c}" for c in wide.columns]
    wide = wide.reset_index()

    table_path = Path(dock_cfg["results_table"])
    ensure_dir(table_path)
    combined.to_parquet(table_path, index=False)
    write_table(wide, table_path.with_name("docking_scores_wide.parquet"))

    print("\n=== Docking concluído ===")
    print(combined.groupby("receptor_id")["docking_energy"].describe().to_string())


if __name__ == "__main__":
    main()

"""Etapa 5 do pipeline — validação do protocolo de docking antes de usá-lo.

Nenhum ΔG entra no trabalho como variável-alvo antes de o protocolo passar por esta
etapa. São três checagens, e cada uma responde a uma pergunta diferente:

**Redocking.** O protocolo consegue reproduzir a pose cristalográfica do ligante que
veio com a estrutura? O critério clássico é RMSD abaixo de 2,0 Å para a pose de menor
energia. Se falha aqui, a caixa está no lugar errado, o receptor está mal preparado, ou
a amostragem é insuficiente — e todo o resto é ruído com unidade de kcal/mol.

**Plausibilidade física da pose (PoseBusters).** Uma pose pode ter RMSD baixo e ainda
assim ter geometria impossível: comprimentos de ligação distorcidos, choque estérico
com a proteína, estereoquímica invertida. O RMSD sozinho não detecta nada disso.

**Reprodutibilidade entre corridas.** O desvio do ΔG entre as corridas independentes de
algoritmo genético mede se a amostragem convergiu. Desvio alto significa que o número
de corridas é insuficiente para aquele ligante.

Uso
---
    python scripts/pipeline/05_validate_docking.py [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from egfr_qsar.docking.ligands import prepare_ligands
from egfr_qsar.docking.runner import (
    parse_dlg_poses,
    parse_xml,
    pose_rmsd,
    run_autodock_gpu,
    write_filelist,
)
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, write_table
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def run_posebusters(pose_sdf: Path, receptor_pdb: Path) -> dict[str, object]:
    """Roda o PoseBusters sobre uma pose e devolve o resumo das checagens."""
    try:
        from posebusters import PoseBusters

        buster = PoseBusters(config="dock")
        result = buster.bust([str(pose_sdf)], None, str(receptor_pdb))
        if result.empty:
            return {"posebusters_status": "sem_resultado"}
        row = result.iloc[0]
        checks = {k: bool(v) for k, v in row.items() if isinstance(v, (bool, np.bool_))}
        failed = [k for k, v in checks.items() if not v]
        return {
            "posebusters_passed": len(failed) == 0,
            "posebusters_n_checks": len(checks),
            "posebusters_failed": ", ".join(failed) if failed else "",
        }
    except Exception as exc:  # noqa: BLE001 — a validação não pode derrubar a etapa
        logger.warning("PoseBusters indisponível ou falhou: %s", exc)
        return {"posebusters_status": f"erro: {type(exc).__name__}"}


def main() -> None:
    """Valida o protocolo de docking em cada receptor por redocking."""
    parser = argparse.ArgumentParser(description="Validação do protocolo de docking.")
    parser.add_argument("--config", default="config/config.yaml", help="Caminho do YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dock_cfg = cfg.docking.to_dict()
    receptors_dir = Path(dock_cfg["output_dir"]) / "receptors"
    work_dir = ensure_dir(Path(dock_cfg["output_dir"]) / "validation")
    threshold = float(dock_cfg["validation"]["redock_rmsd_threshold"])

    rows: list[dict[str, object]] = []
    for receptor in dock_cfg["receptors"]:
        pdb_id = receptor["id"]
        crystal_sdf = receptors_dir / f"{pdb_id}_crystal_ligand.sdf"
        fld = receptors_dir / f"{pdb_id}.maps.fld"

        crystal = next(
            iter(Chem.SDMolSupplier(str(crystal_sdf), removeHs=True, sanitize=True)), None
        )
        if crystal is None:
            logger.error("%s: ligante cristalográfico ilegível — redocking impossível.", pdb_id)
            continue
        smiles = Chem.MolToSmiles(crystal)

        ligand_id = f"{pdb_id}_redock"
        prepared = prepare_ligands(
            pd.DataFrame({"smiles": [smiles], "inchikey": [ligand_id]}),
            output_dir=work_dir / "ligands",
            ph=float(dock_cfg["ligand_prep"]["ph"]),
            seed=int(cfg.seed),
            n_jobs=1,
        )
        status = str(prepared.loc[0, "ligand_status"])
        if status != "ok":
            logger.error("%s: preparação do ligante de redocking falhou (%s).", pdb_id, status)
            continue

        filelist = write_filelist(
            fld,
            [(ligand_id, prepared.loc[0, "pdbqt_path"])],
            work_dir / f"{pdb_id}_redock.filelist",
        )
        run_autodock_gpu(
            filelist,
            output_dir=work_dir,
            nrun=int(dock_cfg["nrun"]),
            heuristics=bool(dock_cfg["heuristics"]),
            wsl_distro=dock_cfg["wsl_distro"],
            binary=dock_cfg["autodock_gpu_bin"],
        )

        result = parse_xml(work_dir / f"{ligand_id}.xml", pdb_id)
        poses = parse_dlg_poses(work_dir / f"{ligand_id}.dlg")
        ranked = sorted((energy, block) for energy, block in poses)
        best_energy, best_block = ranked[0]
        rmsd_best = pose_rmsd(best_block, crystal_sdf)
        all_rmsd = [pose_rmsd(block, crystal_sdf) for _, block in ranked]
        finite = [value for value in all_rmsd if np.isfinite(value)]

        row: dict[str, object] = {
            "pdb_id": pdb_id,
            "label": receptor["label"],
            "ligand_resname": receptor["ligand_resname"],
            "n_runs": result.n_runs if result else 0,
            "docking_energy": round(best_energy, 2),
            "docking_energy_mean": round(result.mean_energy, 2) if result else np.nan,
            "docking_energy_std": round(result.std_energy, 2) if result else np.nan,
            "rmsd_best_pose": round(rmsd_best, 2) if np.isfinite(rmsd_best) else np.nan,
            "rmsd_min_any_pose": round(min(finite), 2) if finite else np.nan,
            "redock_passed": bool(np.isfinite(rmsd_best) and rmsd_best < threshold),
        }

        # PoseBusters precisa da pose como SDF com ordens de ligação corretas.
        pose_sdf = work_dir / f"{pdb_id}_best_pose.sdf"
        try:
            from rdkit.Chem import AllChem

            from egfr_qsar.docking.runner import pdbqt_to_pdb_block

            pose_mol = Chem.MolFromPDBBlock(
                pdbqt_to_pdb_block(best_block), removeHs=True, sanitize=False
            )
            pose_mol = AllChem.AssignBondOrdersFromTemplate(crystal, pose_mol)
            with Chem.SDWriter(str(pose_sdf)) as writer:
                writer.write(pose_mol)
            row.update(run_posebusters(pose_sdf, receptors_dir / f"{pdb_id}_protein.pdb"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: pose não exportada para PoseBusters (%s).", pdb_id, exc)

        rows.append(row)
        logger.info(
            "%s: ΔG=%.2f kcal/mol, RMSD=%.2f Å -> %s",
            pdb_id,
            best_energy,
            rmsd_best,
            "APROVADO" if row["redock_passed"] else "REPROVADO",
        )

    summary = pd.DataFrame(rows)
    write_table(summary, Path(cfg.reporting["tables_dir"]) / "docking_validation.csv")
    report_path = ensure_dir(Path(cfg.reporting["tables_dir"]) / "docking_validation.json")
    report_path.write_text(
        json.dumps(
            {
                "criterion_rmsd_angstrom": threshold,
                "nrun": dock_cfg["nrun"],
                "all_passed": bool(summary["redock_passed"].all()) if not summary.empty else False,
                "receptors": rows,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\n=== Validação do protocolo de docking (redocking) ===")
    display = [
        c
        for c in (
            "pdb_id",
            "label",
            "ligand_resname",
            "docking_energy",
            "docking_energy_std",
            "rmsd_best_pose",
            "rmsd_min_any_pose",
            "redock_passed",
            "posebusters_passed",
            "posebusters_failed",
        )
        if c in summary.columns
    ]
    print(summary[display].to_string(index=False))
    if not summary.empty and not summary["redock_passed"].all():
        print("\nATENÇÃO: ao menos um receptor não reproduziu a pose cristalográfica.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

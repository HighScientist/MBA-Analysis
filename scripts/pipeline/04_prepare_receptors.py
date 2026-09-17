"""Etapa 4 do pipeline — preparo dos receptores de EGFR para docking.

Para cada estrutura declarada em ``config.yaml``, baixa o PDB (se necessário), separa a
cadeia do ligante cristalográfico, remove solventes e aditivos, recupera as ordens de
ligação do ligante e escreve o PDBQT do receptor mais o arquivo de parâmetros do
AutoGrid, com a caixa centrada no sítio de ligação.

Uso
---
    python scripts/pipeline/04_prepare_receptors.py [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from egfr_qsar.docking.grids import (
    AUTODOCK4_LIGAND_TYPES,
    restrict_gpf_ligand_types,
    run_autogrid,
)
from egfr_qsar.docking.receptor import prepare_receptor
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, write_table
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def ensure_pdb(pdb_id: str, directory: Path) -> Path:
    """Garante que o arquivo PDB esteja em disco, baixando-o do RCSB se preciso."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{pdb_id}.pdb"
    if path.is_file():
        return path
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    logger.info("Baixando %s do RCSB...", pdb_id)
    with urllib.request.urlopen(url, timeout=120) as response:
        path.write_bytes(response.read())
    return path


def main() -> None:
    """Prepara todos os receptores declarados na configuração."""
    parser = argparse.ArgumentParser(description="Preparo de receptores para AutoDock-GPU.")
    parser.add_argument("--config", default="config/config.yaml", help="Caminho do YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dock_cfg = cfg.docking.to_dict()

    pdb_dir = Path("data/external/receptors")
    out_dir = ensure_dir(Path(dock_cfg["output_dir"]) / "receptors")
    npts = dock_cfg["grid"]["npts"]
    spacing = float(dock_cfg["grid"]["spacing"])
    box_size = tuple(float(n) * spacing for n in npts)

    rows = []
    for receptor in dock_cfg["receptors"]:
        pdb_id = receptor["id"]
        pdb_path = ensure_pdb(pdb_id, pdb_dir)
        prep = prepare_receptor(
            pdb_path,
            pdb_id=pdb_id,
            ligand_resname=receptor["ligand_resname"],
            output_dir=out_dir,
            box_size=box_size,  # type: ignore[arg-type]
            mk_prepare_receptor=str(Path(".venv/Scripts/mk_prepare_receptor.exe").resolve()),
        )
        # O AutoGrid precisa que o número de linhas "map" bata exatamente com os
        # tipos declarados; o Meeko gera uma lista mais generosa do que o AutoDock 4.2
        # sabe parametrizar.
        restrict_gpf_ligand_types(prep.gpf, AUTODOCK4_LIGAND_TYPES)
        fld = run_autogrid(
            prep.gpf,
            wsl_distro=dock_cfg["wsl_distro"],
            autogrid_bin=dock_cfg["autogrid_bin"],
        )

        rows.append(
            {
                "pdb_id": prep.pdb_id,
                "maps_fld": str(fld),
                "n_ligand_types": len(AUTODOCK4_LIGAND_TYPES),
                "label": receptor["label"],
                "chain": prep.chain,
                "ligand_resname": receptor["ligand_resname"],
                "n_protein_atoms": prep.n_protein_atoms,
                "n_removed_heteroatoms": prep.n_removed_het,
                "box_center_x": round(prep.box_center[0], 3),
                "box_center_y": round(prep.box_center[1], 3),
                "box_center_z": round(prep.box_center[2], 3),
                "box_size_a": box_size[0],
                "receptor_pdbqt": str(prep.receptor_pdbqt),
                "gpf": str(prep.gpf),
                "crystal_ligand_sdf": str(prep.ligand_sdf),
            }
        )

    summary = pd.DataFrame(rows)
    write_table(summary, Path(cfg.reporting["tables_dir"]) / "receptors.csv")
    print("\n=== Receptores preparados ===")
    print(
        summary[
            [
                "pdb_id",
                "label",
                "chain",
                "ligand_resname",
                "n_protein_atoms",
                "box_center_x",
                "box_center_y",
                "box_center_z",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

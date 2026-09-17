"""Etapa 2 do pipeline — geração de confôrmeros 3D para o conjunto curado.

Produz o SDF com um confôrmero de menor energia por composto e a tabela de status da
geração. Todos os descritores 3D e o E3FP dependem deste artefato.

Uso
---
    python scripts/pipeline/02_conformers.py [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from egfr_qsar.descriptors.conformers import generate_conformers
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import read_table, write_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)


def main() -> None:
    """Executa a geração de confôrmeros de ponta a ponta."""
    parser = argparse.ArgumentParser(description="Geração de confôrmeros 3D.")
    parser.add_argument("--config", default="config/config.yaml", help="Caminho do YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.seed)
    set_global_seed(seed)

    curated = read_table(Path(cfg.curation["interim_output"]))
    conf_cfg = cfg.descriptors["conformers"]

    summary = generate_conformers(
        curated,
        smiles_col="smiles",
        id_col="inchikey",
        output_sdf=conf_cfg["output"],
        n_confs=int(conf_cfg["n_confs"]),
        prune_rms_thresh=float(conf_cfg["prune_rms_thresh"]),
        force_field=str(conf_cfg["force_field"]),
        max_iters=int(conf_cfg["max_iters"]),
        seed=seed,
    )

    summary_path = Path(conf_cfg["output"]).with_suffix(".status.csv")
    write_table(summary, summary_path)

    print("\n=== Geração de confôrmeros ===")
    print(summary["conformer_status"].value_counts().to_string())
    print(f"\nCampo de força usado:\n{summary['force_field'].value_counts().to_string()}")
    ok = summary[summary["conformer_status"] == "ok"]
    if not ok.empty:
        print(f"\nConfôrmeros retidos por molécula: mediana {ok['n_conformers'].median():.0f}")


if __name__ == "__main__":
    main()

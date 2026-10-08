"""Etapa 1 do pipeline — curadoria auditável das bioatividades de EGFR.

Lê a tabela bruta do ChEMBL, executa o funil de :mod:`egfr_qsar.curation.funnel` e
grava o conjunto curado junto com o relatório do funil (JSON + CSV), que é a fonte da
figura de fluxo de curadoria do TCC.

Uso
---
    python scripts/pipeline/01_curate.py [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from egfr_qsar.curation.funnel import curate_bioactivities
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, write_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)


def main() -> None:
    """Executa a etapa de curadoria de ponta a ponta."""
    parser = argparse.ArgumentParser(description="Curadoria das bioatividades de EGFR.")
    parser.add_argument("--config", default="config/config.yaml", help="Caminho do YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.seed))

    raw_path = Path(cfg.data_acquisition["raw_output"])
    raw = read_table(raw_path)
    logger.info("Tabela bruta lida: %s (%d registros).", raw_path, len(raw))

    cur = cfg.curation
    curated, report = curate_bioactivities(
        raw,
        standard_type=cfg.data_acquisition["standard_type"],
        standard_units=cfg.data_acquisition["standard_units"],
        standard_relation=cfg.data_acquisition["standard_relation"],
        assay_type=cfg.data_acquisition["assay_type"],
        pic50_min=float(cur["pic50_min"]),
        pic50_max=float(cur["pic50_max"]),
        mw_min=float(cur["mw_min"]),
        mw_max=float(cur["mw_max"]),
        max_replicate_log_range=float(cur["max_replicate_log_range"]),
        active_threshold=float(cur["pic50_active_threshold"]),
    )

    out_path = Path(cur["interim_output"])
    write_table(curated, out_path)

    report_path = ensure_dir(Path(cur["funnel_report"]))
    payload = report.to_dict()
    payload["source"] = {
        "raw_file": str(raw_path),
        "raw_records": int(len(raw)),
    }
    payload["result"] = {
        "compounds": int(len(curated)),
        "actives": int(curated["active"].sum()),
        "inactives": int((curated["active"] == 0).sum()),
        "active_fraction": float(curated["active"].mean()),
        "unique_scaffolds": int(curated["murcko_scaffold"].dropna().nunique()),
        "pic50_min": float(curated["pIC50"].min()),
        "pic50_max": float(curated["pIC50"].max()),
        "pic50_median": float(curated["pIC50"].median()),
        "pic50_iqr": [
            float(curated["pIC50"].quantile(0.25)),
            float(curated["pIC50"].quantile(0.75)),
        ],
    }
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Relatório do funil gravado: %s", report_path)

    write_table(report.to_frame(), report_path.with_suffix(".csv"))

    print("\n=== Funil de curadoria ===")
    with pd.option_context("display.width", 140, "display.max_colwidth", 62):
        print(report.to_frame().to_string(index=False))
    print("\n=== Conjunto curado ===")
    for key, value in payload["result"].items():
        print(f"  {key:20s} {value}")


if __name__ == "__main__":
    main()

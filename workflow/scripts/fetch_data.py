"""Script Snakemake: aquisição de bioatividades de EGFR (ChEMBL).

Acessa ``snakemake.output`` e ``snakemake.config``. Não é executado diretamente;
é invocado pela regra ``fetch_chembl``.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Garante que o pacote src/ seja importável quando rodado pelo Snakemake.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from egfr_qsar.data import fetch_egfr_bioactivities  # noqa: E402
from egfr_qsar.utils.io import write_table  # noqa: E402
from egfr_qsar.utils.seeds import set_global_seed  # noqa: E402

snakemake = snakemake  # type: ignore  # noqa: F821  (injetado pelo Snakemake)

set_global_seed(snakemake.config["seed"])
cfg = snakemake.config["data_acquisition"]

df = fetch_egfr_bioactivities(
    target_chembl_id=cfg["target_chembl_id"],
    standard_type=cfg["standard_type"],
    standard_units=cfg["standard_units"],
    target_organism=cfg["target_organism"],
    standard_relation=cfg["standard_relation"],
    assay_type=cfg["assay_type"],
    pchembl_only=cfg["pchembl_only"],
)
write_table(df, str(snakemake.output[0]))

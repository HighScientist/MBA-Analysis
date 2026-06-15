"""Script Snakemake: curadoria e padronização molecular."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from egfr_qsar.curation import curate_dataset  # noqa: E402
from egfr_qsar.utils.io import read_table, write_table  # noqa: E402
from egfr_qsar.utils.seeds import set_global_seed  # noqa: E402

snakemake = snakemake  # type: ignore  # noqa: F821

set_global_seed(snakemake.config["seed"])
cfg = snakemake.config["curation"]

raw = read_table(str(snakemake.input[0]))
curated = curate_dataset(
    raw,
    mw_min=cfg["mw_min"],
    mw_max=cfg["mw_max"],
    remove_salts=cfg["remove_salts"],
    neutralize=cfg["neutralize_charges"],
    remove_inorganic=cfg["remove_inorganic"],
    duplicate_aggregation=cfg["duplicate_aggregation"],
    pic50_active_threshold=cfg["pic50_active_threshold"],
)
write_table(curated, str(snakemake.output[0]))

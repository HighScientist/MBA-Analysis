"""Script Snakemake: cálculo de uma representação molecular (wildcard {rep}).

Representações suportadas: ecfp4, maccs, rdkit, mordred, admet. Representações
contínuas (rdkit, mordred, admet) passam pela limpeza de descritores; os
fingerprints binários (ecfp4, maccs) são gravados sem limpeza.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from egfr_qsar.descriptors import (  # noqa: E402
    clean_descriptor_matrix,
    compute_admet_descriptors,
    compute_ecfp4,
    compute_maccs,
    compute_mordred,
    compute_rdkit_descriptors,
)
from egfr_qsar.utils.io import read_table  # noqa: E402
from egfr_qsar.utils.seeds import set_global_seed  # noqa: E402

snakemake = snakemake  # type: ignore  # noqa: F821

set_global_seed(snakemake.config["seed"])
rep = snakemake.wildcards.rep
dcfg = snakemake.config["descriptors"]

df = read_table(str(snakemake.input[0]))
smiles = df["smiles"]

continuous = {"rdkit", "mordred", "admet"}

if rep == "ecfp4":
    features = compute_ecfp4(smiles, radius=dcfg["ecfp4"]["radius"], n_bits=dcfg["ecfp4"]["n_bits"])
elif rep == "maccs":
    features = compute_maccs(smiles)
elif rep == "rdkit":
    features = compute_rdkit_descriptors(smiles)
elif rep == "mordred":
    features = compute_mordred(smiles, ignore_3d=dcfg["mordred"]["ignore_3d"])
elif rep == "admet":
    features = compute_admet_descriptors(smiles)
else:  # pragma: no cover - barrado por wildcard_constraints
    raise ValueError(f"Representação desconhecida: {rep}")

if rep in continuous:
    clean = dcfg["cleaning"]
    features = clean_descriptor_matrix(
        features,
        missing_threshold=clean["missing_threshold"],
        impute_strategy=clean["impute_strategy"],
        variance_threshold=clean["variance_threshold"],
        correlation_threshold=clean["correlation_threshold"],
    )

# Mantém alvo e identificadores junto aos atributos para a etapa de modelagem.
out = pd.concat(
    [df[["inchikey", "smiles", "pIC50", "active"]].reset_index(drop=True),
     features.reset_index(drop=True)],
    axis=1,
)
out.to_parquet(str(snakemake.output[0]), index=False)

"""Etapa 1b — anotação da variante de EGFR por composto curado.

Acrescenta ao conjunto curado, **sem removê-lo nem reordená-lo**, a composição de
variantes de EGFR dos ensaios que originaram cada composto. A coluna é metadado: o
conjunto principal continua sendo o agregado, como na literatura comparável, mas passa
a existir a informação necessária para a análise de sensibilidade e para a declaração
honesta da limitação.

A ordem das linhas é preservada porque as quinze matrizes de representação já
calculadas estão alinhadas a ela por posição.

Uso
---
    python scripts/pipeline/01b_annotate_variants.py [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from egfr_qsar.curation import standardize_structure
from egfr_qsar.data.assay_annotation import EGFR_VARIANTS, annotate_assays
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import read_table, write_table
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Anota a composição de variantes de EGFR de cada composto curado."""
    parser = argparse.ArgumentParser(description="Anotação de variante de EGFR por composto.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    curated_path = Path(cfg.curation["interim_output"])
    curated = read_table(curated_path)
    raw = read_table(Path(cfg.data_acquisition["raw_output"]))

    annotated = annotate_assays(raw)

    # O InChIKey do conjunto curado vem da estrutura padronizada; para ligar de volta
    # aos registros brutos é preciso aplicar a mesma padronização aos SMILES de origem.
    from joblib import Parallel, delayed

    unique_smiles = annotated["canonical_smiles"].astype(str).unique().tolist()
    logger.info("Repadronizando %d estruturas para religar aos ensaios...", len(unique_smiles))
    standardized = Parallel(n_jobs=-1, batch_size=64)(
        delayed(standardize_structure)(s) for s in unique_smiles
    )
    key_map = {s: key for s, (_, key) in zip(unique_smiles, standardized, strict=True)}
    annotated["inchikey"] = annotated["canonical_smiles"].astype(str).map(key_map)

    grouped = annotated.dropna(subset=["inchikey"]).groupby("inchikey")["egfr_variant"]
    composition = grouped.value_counts().unstack(fill_value=0)
    for variant in EGFR_VARIANTS:
        if variant not in composition.columns:
            composition[variant] = 0
    composition = composition[list(EGFR_VARIANTS)]

    total = composition.sum(axis=1)
    dominant = composition.idxmax(axis=1)
    mutant_columns = [v for v in EGFR_VARIANTS if v not in {"selvagem", "nao_especificada"}]

    enriched = curated.copy()
    enriched["egfr_variant_dominant"] = (
        enriched["inchikey"].map(dominant).fillna("nao_especificada")
    )
    enriched["n_assay_records"] = enriched["inchikey"].map(total).fillna(0).astype(int)
    enriched["frac_mutant_assays"] = (
        enriched["inchikey"].map(composition[mutant_columns].sum(axis=1) / total.replace(0, pd.NA))
    ).astype(float)
    # Subconjunto para a análise de sensibilidade: compostos cuja evidência não vem
    # predominantemente de ensaios com mutantes.
    enriched["wt_or_unspecified"] = enriched["frac_mutant_assays"].fillna(1.0) < 0.5

    assert enriched["inchikey"].equals(curated["inchikey"]), "A ordem das linhas mudou."
    write_table(enriched, curated_path)

    summary = (
        enriched["egfr_variant_dominant"]
        .value_counts()
        .rename_axis("variante")
        .reset_index(name="compostos")
    )
    summary["percentual"] = (100 * summary["compostos"] / len(enriched)).round(2)
    tables_dir = Path(cfg.reporting["tables_dir"])
    write_table(summary, tables_dir / "egfr_variant_composition.csv")

    # O texto dos documentos cita quantos ensaios de origem foram recuperados e
    # classificados. Sem este artefato, esse número não é verificável por quem lê o
    # repositório — e um número não verificável num trabalho que se propõe auditável é
    # exatamente o tipo de coisa que um parecer encontra.
    statistics = {
        "n_ensaios_anotados": int(annotated["assay_chembl_id"].nunique())
        if "assay_chembl_id" in annotated
        else int(len(annotated)),
        "n_registros_anotados": int(len(annotated)),
        "n_compostos_curados": int(len(enriched)),
        "n_compostos_com_ensaio_ligado": int(annotated["inchikey"].notna().sum()),
        "n_wt_ou_nao_especificada": int(enriched["wt_or_unspecified"].sum()),
        "frac_wt_ou_nao_especificada": round(float(enriched["wt_or_unspecified"].mean()), 4),
    }
    (tables_dir / "egfr_variant_statistics.json").write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Estatísticas de anotação gravadas: %s", statistics)

    print("\n=== Composição de variantes de EGFR (por composto curado) ===")
    print(summary.to_string(index=False))
    print(
        f"\nCompostos com evidência predominantemente de tipo selvagem ou não especificada: "
        f"{int(enriched['wt_or_unspecified'].sum()):,}".replace(",", ".")
        + f" de {len(enriched):,}".replace(",", ".")
        + f" ({100 * enriched['wt_or_unspecified'].mean():.1f}%)".replace(".", ",")
    )


if __name__ == "__main__":
    main()

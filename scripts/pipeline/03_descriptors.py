"""Etapa 3 do pipeline — cálculo de todas as representações moleculares.

Percorre as representações declaradas em ``config.yaml`` e grava uma matriz Parquet por
representação em ``data/processed/``. Representações 3D consomem o SDF de confôrmeros
produzido pela etapa 2; a ordem das linhas é sempre a do conjunto curado, o que permite
juntar qualquer representação ao alvo sem chave.

Uso
---
    python scripts/pipeline/03_descriptors.py [--only ecfp4,maccs] [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

from egfr_qsar.descriptors.featurizers import REGISTRY, featurize
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, write_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)


def load_molecules(
    curated: pd.DataFrame, sdf_path: Path, *, need_3d: bool
) -> tuple[list[Any], list[Any]]:
    """Carrega as moléculas 2D (do SMILES) e 3D (do SDF), alinhadas ao conjunto curado.

    Parameters
    ----------
    curated : pandas.DataFrame
        Conjunto curado, com as colunas ``smiles`` e ``inchikey``.
    sdf_path : Path
        SDF de confôrmeros gerado pela etapa 2.
    need_3d : bool
        Se ``False``, o SDF nem é aberto e a lista 3D volta vazia.

    Returns
    -------
    tuple[list, list]
        Lista de moléculas 2D e lista de moléculas 3D, ambas com o mesmo comprimento
        do conjunto curado. Posições sem confôrmero recebem ``None``.

    Raises
    ------
    FileNotFoundError
        Se o SDF de confôrmeros for necessário e não existir.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    mols_2d = [Chem.MolFromSmiles(s) for s in curated["smiles"].astype(str)]
    if not need_3d:
        logger.info(
            "Moléculas carregadas: %d em 2D (3D não requerido).",
            sum(m is not None for m in mols_2d),
        )
        return mols_2d, []

    if not sdf_path.is_file():
        raise FileNotFoundError(
            f"SDF de confôrmeros não encontrado: {sdf_path}. "
            "Rode scripts/pipeline/02_conformers.py antes."
        )

    mols_3d: list[Any] = [None] * len(curated)
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    n_loaded = 0
    for mol in supplier:
        if mol is None or not mol.HasProp("row_index"):
            continue
        index = int(mol.GetProp("row_index"))
        if 0 <= index < len(mols_3d):
            mols_3d[index] = mol
            n_loaded += 1
    logger.info(
        "Moléculas carregadas: %d em 2D, %d com confôrmero 3D (%.1f%%).",
        sum(m is not None for m in mols_2d),
        n_loaded,
        100.0 * n_loaded / max(len(curated), 1),
    )
    return mols_2d, mols_3d


def main() -> None:
    """Calcula e grava todas as representações declaradas na configuração."""
    parser = argparse.ArgumentParser(description="Cálculo de representações moleculares.")
    parser.add_argument("--config", default="config/config.yaml", help="Caminho do YAML.")
    parser.add_argument(
        "--only", default=None, help="Lista separada por vírgula de representações."
    )
    parser.add_argument(
        "--force", action="store_true", help="Recalcula mesmo se o Parquet existir."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.seed))

    curated = read_table(Path(cfg.curation["interim_output"]))
    desc_cfg = cfg.descriptors.to_dict()
    output_dir = ensure_dir(Path(desc_cfg["output_dir"]))
    sdf_path = Path(desc_cfg["conformers"]["output"])

    requested = (
        [r.strip() for r in args.only.split(",")]
        if args.only
        else list(desc_cfg["representations"])
    )
    unknown = [r for r in requested if r not in REGISTRY]
    if unknown:
        raise KeyError(f"Representações desconhecidas em config/--only: {unknown}")

    needs_3d = any(REGISTRY[r].requires_3d for r in requested)
    mols_2d, mols_3d = load_molecules(curated, sdf_path, need_3d=needs_3d)

    manifest: dict[str, dict[str, Any]] = {}
    for name in requested:
        spec = REGISTRY[name]
        out_path = output_dir / f"{name}.parquet"
        if out_path.is_file() and not args.force:
            existing = pd.read_parquet(out_path)
            # Um Parquet de uma curadoria anterior tem outro número de linhas e, se for
            # aceito como cache, alinha silenciosamente descritores ao alvo errado.
            # A checagem é por identificador, não só por contagem.
            stale = int(existing.shape[0]) != len(curated) or (
                "inchikey" in existing.columns
                and not existing["inchikey"]
                .reset_index(drop=True)
                .equals(curated["inchikey"].reset_index(drop=True))
            )
            if stale:
                logger.warning(
                    "Representação '%s' em cache não corresponde ao conjunto curado "
                    "(%d linhas em disco contra %d curadas) — recalculando.",
                    name,
                    existing.shape[0],
                    len(curated),
                )
            else:
                logger.info("Representação '%s' já existe (%s) — pulando.", name, existing.shape)
                manifest[name] = {
                    "dimensionality": spec.dimensionality,
                    "binary": spec.binary,
                    "n_features": int(existing.shape[1] - 1),
                    "n_rows": int(existing.shape[0]),
                    "status": "cached",
                }
                continue

        mols = mols_3d if spec.requires_3d else mols_2d
        params = dict(desc_cfg[name]) if isinstance(desc_cfg.get(name), dict) else {}
        if name.startswith("mordred"):
            # O Mordred paraleliza internamente por molécula; sem isto ele roda
            # em um núcleo só e vira o gargalo desta etapa.
            params["n_jobs"] = max(1, (os.cpu_count() or 2) - 2)
        started = time.perf_counter()
        frame = featurize(name, mols, params=params or None)
        elapsed = time.perf_counter() - started

        frame.insert(0, "inchikey", curated["inchikey"].to_numpy())
        write_table(frame, out_path)
        manifest[name] = {
            "dimensionality": spec.dimensionality,
            "binary": spec.binary,
            "requires_3d": spec.requires_3d,
            "description": spec.description,
            "n_features": int(frame.shape[1] - 1),
            "n_rows": int(frame.shape[0]),
            "missing_fraction": float(frame.drop(columns=["inchikey"]).isna().mean().mean()),
            "seconds": round(elapsed, 1),
            "status": "computed",
        }

    manifest_path = ensure_dir(Path(cfg.reporting["tables_dir"]) / "representations_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = pd.DataFrame(manifest).T.rename_axis("representation").reset_index()
    write_table(summary, manifest_path.with_suffix(".csv"))
    print("\n=== Representações calculadas ===")
    cols = [
        c
        for c in ("representation", "dimensionality", "n_features", "missing_fraction", "seconds")
        if c in summary
    ]
    print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()

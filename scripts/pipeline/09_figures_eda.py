"""Etapa 9 — figuras descritivas do conjunto curado.

Gera as figuras que descrevem os dados antes de qualquer modelo: o funil de curadoria,
a distribuição de potência, o espaço químico e a estrutura de séries de análogos. Cada
uma sai em PDF e PNG acompanhada do seu registro de proveniência.

A figura de similaridade intra-conjunto não é decorativa: ela é a evidência que
justifica o esquema de partição por esqueleto. Um conjunto em que a similaridade mediana
entre vizinhos é alta é um conjunto dominado por séries de análogos, e nele a partição
aleatória mede interpolação dentro de série, não generalização.

Uso
---
    python scripts/pipeline/09_figures_eda.py [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed
from egfr_qsar.viz.figures import activity_distribution, chemical_space, curation_funnel
from egfr_qsar.viz.style import OKABE_ITO, new_figure, save_figure

logger = get_logger(__name__)


def scaffold_and_similarity_figure(
    curated: pd.DataFrame, neighbor_similarity: np.ndarray, *, width: str = "double"
):  # noqa: ANN201
    """Distribuição de tamanho das séries de análogos e similaridade entre vizinhos."""
    figure, axes = new_figure(width, height_mm=62.0, ncols=2)

    sizes = curated["murcko_scaffold"].value_counts()
    axes[0].hist(
        sizes.to_numpy(),
        bins=np.logspace(0, np.log10(max(sizes.max(), 2)), 40),
        color=OKABE_ITO[0],
        edgecolor="white",
        linewidth=0.2,
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Compostos por esqueleto de Murcko")
    axes[0].set_ylabel("Esqueletos")
    axes[0].text(
        0.42,
        0.92,
        f"{len(sizes):,} esqueletos".replace(",", ".")
        + f"\nmaior série: {int(sizes.max()):,}".replace(",", ".")
        + f"\nsingletos: {int((sizes == 1).sum()):,}".replace(",", "."),
        transform=axes[0].transAxes,
        fontsize=6.5,
        va="top",
    )
    axes[0].text(-0.16, 1.04, "a", transform=axes[0].transAxes, fontweight="bold", fontsize=9)

    axes[1].hist(neighbor_similarity, bins=50, color=OKABE_ITO[2], edgecolor="white", linewidth=0.2)
    median = float(np.median(neighbor_similarity))
    axes[1].axvline(median, color=OKABE_ITO[1], linestyle="--", linewidth=1.0)
    axes[1].text(
        median - 0.02,
        axes[1].get_ylim()[1] * 0.92,
        f"mediana = {median:.2f}".replace(".", ","),
        fontsize=6.5,
        color=OKABE_ITO[1],
        ha="right",
    )
    axes[1].set_xlabel("Similaridade de Tanimoto aos 5 vizinhos (ECFP4)")
    axes[1].set_ylabel("Compostos")
    axes[1].text(-0.16, 1.04, "b", transform=axes[1].transAxes, fontweight="bold", fontsize=9)

    figure.tight_layout()
    return figure


def main() -> None:
    """Gera as figuras descritivas."""
    parser = argparse.ArgumentParser(description="Figuras descritivas do conjunto curado.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.seed)
    set_global_seed(seed)

    curated_path = Path(cfg.curation["interim_output"])
    curated = read_table(curated_path)
    figures_dir = ensure_dir(Path(cfg.reporting["figures_dir"]))
    formats = tuple(cfg.reporting["figure_formats"])

    # --- Figura 1: funil de curadoria ---
    funnel_csv = Path(cfg.curation["funnel_report"]).with_suffix(".csv")
    if funnel_csv.is_file():
        steps = read_table(funnel_csv)
        save_figure(
            curation_funnel(steps),
            figures_dir / "fig01_funil_curadoria",
            sources=[funnel_csv],
            n_plotted=int(len(steps)),
            notes={"unidade_final": "compostos", "n_final": int(steps["n_out"].iloc[-1])},
            formats=formats,
        )
    else:
        logger.warning("Relatório do funil ausente (%s) — figura 1 não gerada.", funnel_csv)

    # --- Figura 2: distribuição de atividade ---
    save_figure(
        activity_distribution(curated, threshold=float(cfg.curation["pic50_active_threshold"])),
        figures_dir / "fig02_distribuicao_atividade",
        sources=[curated_path],
        n_plotted=int(len(curated)),
        notes={
            "pic50_mediana": float(curated["pIC50"].median()),
            "fracao_ativos": float(curated["active"].mean()),
        },
        formats=formats,
    )

    # --- Figura 3: espaço químico (PCA sobre ECFP4) ---
    ecfp_path = Path(cfg.descriptors["output_dir"]) / "ecfp4.parquet"
    fingerprints = pd.read_parquet(ecfp_path).drop(columns=["inchikey"]).to_numpy(dtype=np.float32)

    from sklearn.decomposition import PCA

    projection = PCA(n_components=2, random_state=seed)
    coordinates = projection.fit_transform(fingerprints)
    save_figure(
        chemical_space(
            coordinates,
            curated["active"].to_numpy(),
            explained_variance=(
                float(projection.explained_variance_ratio_[0]),
                float(projection.explained_variance_ratio_[1]),
            ),
            method="PCA",
        ),
        figures_dir / "fig03_espaco_quimico",
        sources=[ecfp_path, curated_path],
        n_plotted=int(len(curated)),
        notes={
            "metodo": "PCA sobre ECFP4 2048 bits",
            "variancia_explicada_total": float(projection.explained_variance_ratio_[:2].sum()),
            "semente": seed,
        },
        formats=formats,
    )

    # --- Figura 4: séries de análogos e similaridade entre vizinhos ---
    from egfr_qsar.screening.applicability import TanimotoDomain

    domain = TanimotoDomain(k=5, percentile=5).fit(fingerprints)
    figure = scaffold_and_similarity_figure(curated, domain.train_scores_)
    save_figure(
        figure,
        figures_dir / "fig04_series_analogas",
        sources=[ecfp_path, curated_path],
        n_plotted=int(len(curated)),
        notes={
            "similaridade_mediana_5nn": float(np.median(domain.train_scores_)),
            "limiar_dominio_percentil5": float(domain.threshold_),
            "esqueletos_unicos": int(curated["murcko_scaffold"].nunique()),
        },
        formats=formats,
    )

    print("\n=== Figuras descritivas geradas ===")
    for path in sorted(figures_dir.glob("fig0*.png")):
        print(f"  {path.name}")
    print(
        f"\nSimilaridade mediana aos 5 vizinhos: {np.median(domain.train_scores_):.3f}".replace(
            ".", ","
        )
    )
    print(
        f"Limiar do domínio de aplicabilidade (percentil 5): {domain.threshold_:.3f}".replace(
            ".", ","
        )
    )


if __name__ == "__main__":
    main()

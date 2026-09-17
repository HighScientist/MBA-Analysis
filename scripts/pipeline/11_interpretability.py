"""Etapa 11 — interpretabilidade dos melhores modelos por SHAP.

Seleciona, a partir dos resultados consolidados, o melhor modelo de cada tarefa **sob a
partição por esqueleto** — e não sob a aleatória. A razão é metodológica: só faz sentido
perguntar de que um modelo depende se ele generaliza para quimiotipos que não viu; um
modelo que só interpola dentro de série explica a série, não o alvo.

O modelo é reajustado em uma partição de treino por esqueleto e explicado sobre a
partição de teste, de modo que as atribuições descrevem o comportamento em compostos
não vistos.

Uso
---
    python scripts/pipeline/11_interpretability.py [--top-n 20]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from egfr_qsar.descriptors.featurizers import REGISTRY
from egfr_qsar.interpretability import (
    TRANSLATABLE_FINGERPRINTS,
    aggregate_by_bit_environment,
    compute_shap,
    top_features,
)
from egfr_qsar.modeling.models import build_estimator
from egfr_qsar.modeling.splits import scaffold_split
from egfr_qsar.modeling.targets import build_targets
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, save_model, write_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed
from egfr_qsar.viz.style import OKABE_ITO, new_figure, save_figure

logger = get_logger(__name__)


def shap_summary_figure(table: pd.DataFrame, *, metric_label: str, width: str = "single"):  # noqa: ANN201
    """Barras horizontais da atribuição média absoluta, coloridas pela direção."""
    frame = table.iloc[::-1].reset_index(drop=True)
    figure, ax = new_figure(width, height_mm=max(60.0, 5.0 * len(frame) + 22.0))

    colors = [OKABE_ITO[0] if d == "aumenta" else OKABE_ITO[1] for d in frame["direcao"]]
    ax.barh(np.arange(len(frame)), frame["shap_medio_absoluto"], color=colors, height=0.68)
    ax.set_yticks(np.arange(len(frame)))
    labels = (
        frame["subestrutura"].where(
            frame.get("subestrutura", pd.Series(dtype=str)).astype(str) != "", frame["atributo"]
        )
        if "subestrutura" in frame
        else frame["atributo"]
    )
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"|SHAP| médio sobre {metric_label}")

    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=OKABE_ITO[0], label="aumenta a predição"),
            Patch(facecolor=OKABE_ITO[1], label="reduz a predição"),
        ],
        loc="lower right",
        fontsize=6,
    )
    figure.tight_layout()
    return figure


def main() -> None:
    """Explica os melhores modelos e grava tabelas e figuras de interpretabilidade."""
    parser = argparse.ArgumentParser(description="Interpretabilidade por SHAP.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--scheme", default="scaffold")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.seed)
    set_global_seed(seed)

    interp = cfg.interpretability.to_dict()
    top_n = args.top_n or int(interp["top_n_features"])
    tables_dir = ensure_dir(Path(cfg.reporting["tables_dir"]))
    figures_dir = ensure_dir(Path(cfg.reporting["figures_dir"]))

    summary_path = tables_dir / "cv_resultados_resumo.csv"
    if not summary_path.is_file():
        logger.error("Resumo de CV ausente (%s). Rode a etapa 10 antes.", summary_path)
        return
    summary = read_table(summary_path)

    curated = read_table(Path(cfg.curation["interim_output"]))
    groups = curated["murcko_scaffold"].fillna("").to_numpy()
    processed_dir = Path(cfg.descriptors["output_dir"])
    explainable = set(interp["tree_explainer_models"]) | set(interp["kernel_explainer_models"])

    targets, task_kinds = build_targets(cfg, curated)
    all_smiles = curated["smiles"].astype(str).to_numpy()

    report: dict[str, object] = {}
    for task, y_full in targets.items():
        kind = task_kinds[task]
        metric = "roc_auc" if kind == "classification" else "r2"
        metric_label = {
            "classification": "a probabilidade de atividade",
            "regression": "o pIC50 previsto",
        }.get(task, "a energia de ancoragem prevista")
        subset = summary[
            (summary["task"] == task)
            & (summary["scheme"] == args.scheme)
            & (summary["metric"] == metric)
            & (summary["family"] == "classica")
            & (summary["model"].isin(explainable))
        ]
        if subset.empty:
            logger.warning("Sem modelos explicáveis para %s/%s ainda.", task, args.scheme)
            continue

        best = subset.sort_values("mean", ascending=False).iloc[0]
        representation, model_name = str(best["representation"]), str(best["model"])
        spec = REGISTRY[representation]
        logger.info(
            "Explicando %s/%s: %s × %s (%s = %.4f).",
            task,
            args.scheme,
            representation,
            model_name,
            metric,
            float(best["mean"]),
        )

        X = pd.read_parquet(processed_dir / f"{representation}.parquet").drop(columns=["inchikey"])
        # Alvos de ancoragem não cobrem todo o conjunto curado; o recorte precisa ser o
        # mesmo aplicado na etapa 6, ou a explicação descreveria um modelo diferente do
        # que foi avaliado.
        usable = np.isfinite(np.asarray(y_full, dtype=float))
        X = X if usable.all() else X.loc[usable].reset_index(drop=True)
        y = np.asarray(y_full)[usable]
        task_groups = groups[usable]
        task_smiles = all_smiles[usable]
        train_idx, test_idx = scaffold_split(X, y, task_groups, test_size=0.20, seed=seed)

        estimator = build_estimator(
            model_name,
            task=kind,
            binary_features=spec.binary,
            seed=seed,
            n_jobs=-1,
            cleaning=None if spec.binary else cfg.descriptors["cleaning"].to_dict(),
        )
        estimator.fit(X.iloc[train_idx], y[train_idx])
        save_model(
            estimator,
            Path(cfg.modeling["models_dir"]) / task / f"{representation}__{model_name}.joblib",
        )

        try:
            result = compute_shap(
                estimator,
                X.iloc[test_idx],
                sample_size=int(interp["shap_sample_size"]),
                background_size=int(interp["kernel_background_size"]),
                task=kind,
                seed=seed,
            )
        except Exception as exc:  # noqa: BLE001,PERF203 — um braço não derruba os demais
            # Sem este recorte, uma falha no último braço descartava os quatro anteriores
            # e deixava o artefato em disco com os valores da execução passada — o pior
            # dos dois mundos, porque o arquivo continua parecendo atual.
            logger.error(
                "Interpretabilidade de %s/%s falhou (%s × %s): %s",
                task,
                args.scheme,
                representation,
                model_name,
                exc,
            )
            continue
        table = top_features(result, n=top_n)

        # Um bit sozinho não comunica nada a um químico medicinal; traduzir para a
        # subestrutura que o acendeu é o que transforma o ranking em hipótese de SAR. Nem
        # toda fingerprint permite a tradução — MACCS e Avalon não expõem a origem do bit
        # —, e nesse caso a tabela sai sem a coluna, o que o texto declara.
        if representation in TRANSLATABLE_FINGERPRINTS:
            options = cfg.descriptors[representation].to_dict()
            test_smiles = [str(task_smiles[i]) for i in test_idx]
            bits = aggregate_by_bit_environment(
                result,
                test_smiles,
                representation=representation,
                radius=int(options.get("radius", 2)),
                max_path=int(options.get("max_path", 7)),
                n_bits=int(options.get("n_bits", 2048)),
                top_n=top_n,
            )
            table = table.merge(
                bits[["bit", "subestrutura", "exemplo_smiles"]],
                left_on=table["atributo"].str.split("_").str[-1].astype(int),
                right_on="bit",
                how="left",
            ).drop(columns=["key_0", "bit"], errors="ignore")

        write_table(
            table, tables_dir / f"shap__{task}__{args.scheme}__{representation}__{model_name}.csv"
        )
        save_figure(
            shap_summary_figure(
                table,
                metric_label=metric_label,
            ),
            figures_dir / f"shap__{task}__{args.scheme}",
            sources=[processed_dir / f"{representation}.parquet", summary_path],
            n_plotted=int(len(table)),
            notes={
                "representacao": representation,
                "modelo": model_name,
                "explicador": result.explainer,
                "amostras_explicadas": result.n_samples,
                "particao": f"teste por esqueleto ({len(test_idx)} compostos)",
                f"{metric}_cv": float(best["mean"]),
            },
        )
        report[f"{task}__{args.scheme}"] = {
            "representacao": representation,
            "modelo": model_name,
            "explicador": result.explainer,
            "n_amostras": result.n_samples,
            "n_treino": int(len(train_idx)),
            "n_teste": int(len(test_idx)),
            f"{metric}_cv": round(float(best["mean"]), 4),
            "atributos_principais": table.head(10).to_dict(orient="records"),
        }
        print(f"\n=== SHAP — {task} / {args.scheme} — {representation} × {model_name} ===")
        columns = [
            c for c in ("atributo", "subestrutura", "shap_medio_absoluto", "direcao") if c in table
        ]
        print(table[columns].head(15).to_string(index=False))

    if report:
        path = tables_dir / "interpretabilidade.json"
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        logger.info("Relatório de interpretabilidade gravado: %s", path)


if __name__ == "__main__":
    main()

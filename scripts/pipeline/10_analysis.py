"""Etapa 10 — consolidação, testes estatísticos e figuras de resultado.

Lê todos os JSON de validação cruzada — clássicos e profundos —, monta as tabelas do
trabalho e aplica os testes de múltiplas comparações. É seguro rodar com a varredura
ainda em andamento: os testes usam apenas **blocos completos**, e o relatório declara
quantas combinações entraram em cada análise.

Três contrastes são declarados a priori, antes de olhar os resultados, e por isso podem
ser testados com Wilcoxon pareado em vez de pós-hoc:

C1. Fingerprints circulares superam o descritor constitucional (1D).
C2. Acrescentar descritores 3D supera a melhor representação 2D.
C3. A partição por esqueleto degrada o desempenho em relação à aleatória.

Uso
---
    python scripts/pipeline/10_analysis.py [--metric roc_auc] [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from egfr_qsar.analysis.aggregate import load_cv_results, pivot_for_tests, to_long, to_summary
from egfr_qsar.modeling.compare import (
    average_ranks,
    critical_difference,
    friedman_test,
    nemenyi_posthoc,
    pairwise_wilcoxon,
)
from egfr_qsar.modeling.models import BASELINES
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, write_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.viz.figures import (
    classic_vs_deep,
    critical_difference_diagram,
    performance_dotplot,
    split_scheme_effect,
)
from egfr_qsar.viz.style import save_figure

logger = get_logger(__name__)

#: Métrica principal por tarefa. As demais entram nas tabelas, não nos testes.
PRIMARY_METRIC: dict[str, str] = {"classification": "roc_auc", "regression": "r2"}


def split_scheme_contrast(paired: pd.DataFrame, *, alpha: float) -> dict[str, Any]:
    """Resume o contraste entre esquemas de partição sobre um conjunto de pares.

    O teste de Wilcoxon é indefinido quando todas as diferenças pareadas são nulas, e
    ``scipy`` sinaliza isso devolvendo ``nan``. Um ``nan`` propagado até o documento final
    aparece impresso no resumo do trabalho, então ele é interceptado aqui: o contraste sai
    com ``status`` explícito e ``wilcoxon_p`` nulo, e quem consome sabe que não houve teste.

    Parameters
    ----------
    paired : pandas.DataFrame
        Uma linha por combinação, com as colunas ``random`` e ``scaffold``.
    alpha : float
        Nível de significância.

    Returns
    -------
    dict
        Resumo serializável do contraste.
    """
    differences = (paired["random"] - paired["scaffold"]).to_numpy(dtype=float)
    n_degenerate = int(np.sum(differences == 0.0))
    summary: dict[str, Any] = {
        "hipotese": "a partição por esqueleto degrada o desempenho",
        "n_combinacoes": int(len(paired)),
        "n_diferencas_nulas": n_degenerate,
        "modelos": sorted(paired["model"].astype(str).unique()),
        "mediana_aleatoria": round(float(paired["random"].median()), 4),
        "mediana_esqueleto": round(float(paired["scaffold"].median()), 4),
        "queda_mediana": round(float(np.median(differences)), 4),
        "n_quedas": int(np.sum(differences > 0)),
    }
    if n_degenerate == len(differences):
        summary.update(
            {
                "wilcoxon_p": None,
                "significativo": None,
                "status": "indefinido",
                "motivo": (
                    "todas as diferenças pareadas são nulas; o teste de Wilcoxon não é "
                    "definido nesse caso"
                ),
            }
        )
        return summary

    test = wilcoxon(paired["random"], paired["scaffold"])
    p_value = float(test.pvalue)
    if not np.isfinite(p_value):
        summary.update(
            {
                "wilcoxon_p": None,
                "significativo": None,
                "status": "indefinido",
                "motivo": "o teste de Wilcoxon devolveu um valor-p não finito",
            }
        )
        return summary
    summary.update({"wilcoxon_p": p_value, "significativo": bool(p_value < alpha), "status": "ok"})
    return summary


def primary_metric(task: str) -> str:
    """Devolve a métrica principal de um alvo.

    Os alvos de energia de ancoragem chamam-se ``docking_<PDB>`` e são regressões; por
    isso a consulta cai no padrão de regressão em vez de exigir uma entrada por receptor.

    Parameters
    ----------
    task : str
        Nome do alvo.

    Returns
    -------
    str
        Nome da métrica.
    """
    return PRIMARY_METRIC.get(task, "r2")


def size_bias_control(curated: pd.DataFrame, docking: Path | None) -> pd.DataFrame:
    """Correlaciona peso molecular e lipofilicidade com os alvos.

    Enyedy e Egan mostraram que peso molecular e ClogP separam ativos de inativos tão
    bem quanto um escore de docking. Reportar essa correlação é o controle que impede
    interpretar como reconhecimento molecular aquilo que é apenas efeito de tamanho.

    Parameters
    ----------
    curated : pandas.DataFrame
        Conjunto curado, com ``pIC50`` e ``mw``.
    docking : Path | None
        Tabela larga de ΔG por receptor, se disponível.

    Returns
    -------
    pandas.DataFrame
        Uma linha por par (propriedade, alvo) com Spearman e n.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen
    from scipy.stats import spearmanr

    RDLogger.DisableLog("rdApp.*")
    frame = curated.copy()
    frame["logp"] = [
        Crippen.MolLogP(m) if (m := Chem.MolFromSmiles(s)) is not None else np.nan
        for s in frame["smiles"].astype(str)
    ]

    targets: dict[str, pd.Series] = {"pIC50": frame["pIC50"]}
    if docking is not None and docking.is_file():
        wide = pd.read_parquet(docking)
        merged = frame[["inchikey"]].merge(wide, on="inchikey", how="left")
        for column in wide.columns:
            if column.startswith("dG_"):
                targets[column] = merged[column]

    rows: list[dict[str, Any]] = []
    for property_name in ("mw", "logp"):
        for target_name, values in targets.items():
            mask = frame[property_name].notna() & values.notna()
            if mask.sum() < 10:
                continue
            result = spearmanr(frame.loc[mask, property_name], values[mask])
            rows.append(
                {
                    "propriedade": property_name,
                    "alvo": target_name,
                    "spearman": round(float(result.statistic), 4),
                    "p_valor": float(result.pvalue),
                    "n": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def analyse_block(
    long: pd.DataFrame,
    *,
    task: str,
    scheme: str,
    metric: str,
    by: str,
    alpha: float,
    figures_dir: Path,
    tables_dir: Path,
    label: str,
) -> dict[str, Any]:
    """Aplica Friedman + Nemenyi a um recorte e grava tabela e diagrama."""
    matrix = pivot_for_tests(long, task=task, scheme=scheme, metric=metric, by=by)
    if matrix.shape[1] < 3:
        logger.info(
            "%s: bloco com %d colunas — testes não aplicáveis ainda.", label, matrix.shape[1]
        )
        return {"label": label, "n_models": int(matrix.shape[1]), "status": "bloco_incompleto"}

    friedman = friedman_test(matrix, metric=metric, alpha=alpha)
    ranks = average_ranks(matrix, metric=metric)
    distance = critical_difference(friedman.n_models, friedman.n_folds, alpha=alpha)

    payload: dict[str, Any] = {
        "label": label,
        "task": task,
        "scheme": scheme,
        "metric": metric,
        "by": by,
        "n_models": friedman.n_models,
        "n_folds": friedman.n_folds,
        "friedman_statistic": round(friedman.statistic, 4),
        "friedman_p": friedman.p_value,
        "significant": friedman.significant,
        "critical_difference": round(distance, 4),
        "best": str(ranks.index[0]),
        "best_rank": round(float(ranks.iloc[0]), 3),
        "status": "ok",
    }

    # Um bloco em que todos os modelos têm o mesmo ranque em todos os folds devolve
    # estatística e valor-p não finitos. Marcá-lo "ok" faz o relatório afirmar que o teste
    # de Friedman foi aplicado quando ele não foi; o estado precisa dizer o que houve.
    if not (np.isfinite(friedman.statistic) and np.isfinite(friedman.p_value)):
        payload["status"] = "indefinido"
        payload["significant"] = None
        payload["motivo"] = (
            "o teste de Friedman devolveu estatística ou valor-p não finito; os ranques não "
            "variam entre os modelos deste bloco"
        )

    # Com poucos folds e muitos modelos, a diferença crítica pode superar a própria
    # amplitude dos ranques — o pós-hoc de Nemenyi passa a não distinguir nada, e um
    # diagrama silencioso sobre isso convida à leitura errada de que "todos empatam por
    # semelhança". A limitação é do poder do teste, não do dado, e vai declarada.
    rank_span = float(ranks.iloc[-1] - ranks.iloc[0])
    payload["rank_span"] = round(rank_span, 3)
    payload["posthoc_has_power"] = bool(distance < rank_span)
    if not payload["posthoc_has_power"]:
        payload["posthoc_note"] = (
            f"a diferença crítica ({distance:.2f}) excede a amplitude de ranques "
            f"({rank_span:.2f}) com {friedman.n_folds} folds e {friedman.n_models} modelos: "
            "o pós-hoc de Nemenyi não tem poder para separar pares neste bloco. A "
            "inferência dirigida fica com os contrastes declarados a priori."
        )

    if friedman.significant:
        posthoc = nemenyi_posthoc(matrix, metric=metric)
        write_table(
            posthoc.rename_axis("modelo").reset_index(),
            tables_dir / f"nemenyi__{task}__{scheme}__{by}.csv",
        )
        # Modelos indistinguíveis do melhor: a leitura correta do pódio.
        indistinguishable = [n for n, r in ranks.items() if r - ranks.iloc[0] <= distance]
        payload["indistinguishable_from_best"] = indistinguishable
        payload["n_indistinguishable"] = len(indistinguishable)
        # Se o melhor colocado não se distingue de uma referência trivial, o pódio não
        # sustenta afirmação de superioridade — e essa é a leitura que precisa chegar ao
        # texto, não a contagem crua de empates.
        trivial_ties = [
            name
            for name in indistinguishable
            if any(baseline in str(name).split(" × ") for baseline in BASELINES)
            or str(name) in BASELINES
        ]
        payload["referencias_triviais_indistinguiveis"] = trivial_ties
        payload["melhor_supera_referencia_trivial"] = not trivial_ties

    write_table(
        ranks.rename("ranque_medio").rename_axis("modelo").reset_index(),
        tables_dir / f"ranques__{task}__{scheme}__{by}.csv",
    )
    save_figure(
        critical_difference_diagram(ranks, distance),
        figures_dir / f"cd__{task}__{scheme}__{by}",
        n_plotted=friedman.n_models,
        notes={k: v for k, v in payload.items() if k != "indistinguishable_from_best"},
    )
    return payload


def main() -> None:
    """Consolida os resultados e aplica os testes estatísticos."""
    parser = argparse.ArgumentParser(description="Análise estatística dos resultados de CV.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--metric", default=None, help="Sobrescreve a métrica principal.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    stats_cfg = cfg.statistics.to_dict()
    alpha = float(stats_cfg["alpha"])
    tables_dir = ensure_dir(Path(cfg.reporting["tables_dir"]))
    figures_dir = ensure_dir(Path(cfg.reporting["figures_dir"]))

    results = load_cv_results(cfg.modeling["results_dir"], cfg.deep_learning["results_dir"])
    if not results:
        logger.error("Nenhum resultado de validação cruzada encontrado.")
        return

    long = to_long(results)
    summary = to_summary(
        long, bootstrap_iterations=int(stats_cfg["bootstrap_iterations"]), seed=int(cfg.seed)
    )
    write_table(long, tables_dir / "cv_resultados_longo.csv")
    write_table(summary, tables_dir / "cv_resultados_resumo.csv")

    logger.info(
        "Combinações consolidadas: %d (%s).",
        long.groupby(["task", "scheme", "representation", "model"]).ngroups,
        ", ".join(f"{k}={v}" for k, v in long["family"].value_counts().items()),
    )

    report: dict[str, Any] = {"blocos": [], "contrastes": {}, "melhores": {}}

    for task in sorted(long["task"].unique()):
        metric = args.metric or primary_metric(task)
        metric_label = {"roc_auc": "AUC-ROC", "r2": "R²"}.get(metric, metric)

        for scheme in sorted(long[long["task"] == task]["scheme"].unique()):
            subset = summary[
                (summary["task"] == task)
                & (summary["scheme"] == scheme)
                & (summary["metric"] == metric)
            ]
            if subset.empty:
                continue

            # --- tabela e figura do pódio de combinações ---
            ordered = subset.sort_values("mean", ascending=False)
            write_table(ordered, tables_dir / f"desempenho__{task}__{scheme}__{metric}.csv")
            best = ordered.iloc[0]
            report["melhores"][f"{task}__{scheme}"] = {
                "representacao": str(best["representation"]),
                "modelo": str(best["model"]),
                "familia": str(best["family"]),
                "metrica": metric,
                "media": round(float(best["mean"]), 4),
                "desvio": round(float(best["std"]), 4) if np.isfinite(best["std"]) else None,
                "ic95": [round(float(best["ci_lower"]), 4), round(float(best["ci_upper"]), 4)],
            }

            plot_frame = ordered.copy()
            plot_frame["rotulo"] = plot_frame["representation"] + " × " + plot_frame["model"]
            save_figure(
                performance_dotplot(
                    plot_frame,
                    label_column="rotulo",
                    metric_label=metric_label,
                    reference=0.5 if task == "classification" else 0.0,
                    top_n=20,
                ),
                figures_dir / f"desempenho__{task}__{scheme}",
                sources=[tables_dir / "cv_resultados_resumo.csv"],
                n_plotted=int(min(len(plot_frame), 20)),
                notes={"metrica": metric, "combinacoes_avaliadas": int(len(plot_frame))},
            )

            # --- melhor por representação, agregando algoritmos ---
            per_representation = ordered.groupby(
                ["representation", "dimensionality"], as_index=False
            ).agg(mean=("mean", "max"), ci_lower=("ci_lower", "max"), ci_upper=("ci_upper", "max"))
            save_figure(
                performance_dotplot(
                    per_representation,
                    label_column="representation",
                    metric_label=f"melhor {metric_label}",
                    reference=0.5 if task == "classification" else 0.0,
                ),
                figures_dir / f"representacoes__{task}__{scheme}",
                sources=[tables_dir / "cv_resultados_resumo.csv"],
                n_plotted=int(len(per_representation)),
                notes={"agregacao": "melhor algoritmo por representação", "metrica": metric},
            )

            # --- testes de múltiplas comparações ---
            for by, label in (
                ("combination", f"{task}/{scheme}: representação × algoritmo"),
                ("model", f"{task}/{scheme}: algoritmos"),
                ("representation", f"{task}/{scheme}: representações"),
            ):
                report["blocos"].append(
                    analyse_block(
                        long,
                        task=task,
                        scheme=scheme,
                        metric=metric,
                        by=by,
                        alpha=alpha,
                        figures_dir=figures_dir,
                        tables_dir=tables_dir,
                        label=label,
                    )
                )

        # --- efeito do esquema de partição (contraste C3) ---
        paired = (
            summary[(summary["task"] == task) & (summary["metric"] == metric)]
            .pivot_table(
                index=["representation", "model", "dimensionality"],
                columns="scheme",
                values="mean",
            )
            .dropna()
            .reset_index()
        )
        if {"random", "scaffold"}.issubset(paired.columns) and len(paired) >= 5:
            save_figure(
                split_scheme_effect(paired, metric_label=metric_label),
                figures_dir / f"esquema_particao__{task}",
                sources=[tables_dir / "cv_resultados_resumo.csv"],
                n_plotted=int(len(paired)),
                notes={
                    "queda_mediana": float((paired["scaffold"] - paired["random"]).median()),
                    "combinacoes_pareadas": int(len(paired)),
                },
            )
            # O contraste é reportado duas vezes. Sobre todos os pares, que é a leitura
            # completa; e sobre os pares que excluem as referências triviais, que é a
            # leitura interpretável. Um preditor maioritário tem desempenho idêntico nos
            # dois esquemas por construção — ele não olha a molécula —, de modo que cada
            # par `× dummy` injeta uma diferença exatamente zero e puxa a mediana para
            # baixo sem que nada tenha sido medido. Reportar só o agregado esconderia o
            # efeito atrás do seu próprio controle.
            paired = paired.assign(referencia_trivial=paired["model"].isin(BASELINES))
            report["contrastes"][f"C3_particao__{task}"] = split_scheme_contrast(
                paired, alpha=alpha
            )
            non_trivial = paired[~paired["referencia_trivial"]]
            if not non_trivial.empty:
                report["contrastes"][f"C3_particao_sem_triviais__{task}"] = split_scheme_contrast(
                    non_trivial, alpha=alpha
                )
            write_table(paired, tables_dir / f"esquema_particao__{task}.csv")

        # --- contrastes C1 e C2, dentro do esquema por esqueleto ---
        matrix = pivot_for_tests(
            long, task=task, scheme="scaffold", metric=metric, by="combination"
        )
        if not matrix.empty:
            contrasts: list[tuple[str, str]] = []
            columns = list(matrix.columns)

            def best_of(
                prefixes: tuple[str, ...],
                *,
                cols: list[str] = columns,
                scores: pd.DataFrame = matrix,
            ) -> str | None:
                """Melhor combinação, em média, entre as que usam uma das representações."""
                candidates = [c for c in cols if c.split(" × ")[0] in prefixes]
                if not candidates:
                    return None
                return max(candidates, key=lambda c: scores[c].mean())

            fingerprint = best_of(
                ("ecfp4", "ecfp6", "fcfp4", "maccs", "rdkitfp", "atompair", "torsion", "avalon")
            )
            constitutional = best_of(("constitutional",))
            two_d = best_of(("rdkit", "mordred2d", "admet"))
            three_d = best_of(("mordred3d", "shape3d", "e3fp"))
            if fingerprint and constitutional:
                contrasts.append((fingerprint, constitutional))
            if three_d and two_d:
                contrasts.append((three_d, two_d))

            if contrasts:
                frame = pairwise_wilcoxon(
                    matrix,
                    contrasts,
                    metric=metric,
                    correction=str(stats_cfg["pairwise_correction"]),
                    alpha=alpha,
                )
                write_table(frame, tables_dir / f"contrastes_apriori__{task}.csv")
                report["contrastes"][f"C1_C2__{task}"] = frame.to_dict(orient="records")

    # --- clássico contra profundo ---
    if "deep_learning" in set(long["family"]):
        for task in sorted(long["task"].unique()):
            metric = args.metric or primary_metric(task)
            subset = summary[(summary["task"] == task) & (summary["metric"] == metric)]
            if subset.empty:
                continue
            save_figure(
                classic_vs_deep(
                    subset, metric_label={"roc_auc": "AUC-ROC", "r2": "R²"}.get(metric, metric)
                ),
                figures_dir / f"classico_vs_profundo__{task}",
                sources=[tables_dir / "cv_resultados_resumo.csv"],
                n_plotted=int(len(subset)),
                notes={"metrica": metric},
            )

    # --- controle de viés de tamanho ---
    curated = read_table(Path(cfg.curation["interim_output"]))
    docking_wide = Path(cfg.docking["results_table"]).with_name("docking_scores_wide.parquet")
    bias = size_bias_control(curated, docking_wide if docking_wide.is_file() else None)
    if not bias.empty:
        write_table(bias, tables_dir / "controle_vies_tamanho.csv")
        report["controle_vies_tamanho"] = bias.to_dict(orient="records")

    report_path = tables_dir / "analise_estatistica.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    print("\n=== Melhores combinações ===")
    for key, value in report["melhores"].items():
        print(
            f"  {key:28s} {value['representacao']:15s} × {value['modelo']:14s} "
            f"{value['metrica']} = {value['media']:.4f} ± {value['desvio'] or float('nan'):.4f}"
        )
    print("\n=== Testes de Friedman ===")
    for block in report["blocos"]:
        if block.get("status") != "ok":
            continue
        print(
            f"  {block['label']:52s} n={block['n_models']:3d}  p={block['friedman_p']:.3e}  "
            f"DC={block['critical_difference']:.2f}  melhor={block['best']}"
        )
    if report["contrastes"]:
        print("\n=== Contrastes declarados a priori ===")
        for key, value in report["contrastes"].items():
            print(f"  {key}: {json.dumps(value, ensure_ascii=False, default=str)[:180]}")
    if not bias.empty:
        print("\n=== Controle de viés de tamanho (Spearman) ===")
        print(bias.to_string(index=False))


if __name__ == "__main__":
    main()

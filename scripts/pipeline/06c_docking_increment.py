"""Etapa 6c — ganho incremental da energia de ancoragem sobre os descritores.

A varredura da etapa 6 responde metade da quarta pergunta de pesquisa: **o ΔG é
predizível a partir da estrutura do ligante?** Ela o trata como variável-resposta e mede
quanto da sua variância os descritores explicam.

A outra metade é diferente e não sai daquele delineamento: **o ΔG carrega informação além
da que os descritores já carregam?** Responder isso exige inverter o papel dele — de alvo
para atributo — e medir o ganho incremental sobre a predição de potência.

O contraste é pareado por fold e tem três controles que o tornam interpretável:

**Mesmo subconjunto de compostos.** A condição sem ΔG roda sobre exatamente os mesmos
compostos da condição com ΔG, e não sobre o conjunto curado inteiro. Sem isso, a
comparação mistura "acrescentar o ΔG" com "mudar o ``n``", e a diferença medida deixa de
ter interpretação.

**Mesmo orçamento de busca.** O espaço de hiperparâmetros e o número de candidatos são os
mesmos nas duas condições. Dar mais busca à condição enriquecida mediria a busca.

**Mesmos folds.** A semente e o esquema de partição são idênticos, de modo que a diferença
por fold é pareável e o teste de Wilcoxon é aplicável.

Um controle negativo acompanha o contraste: as mesmas três colunas de ΔG, embaralhadas
entre compostos. Se o ganho aparente sobreviver ao embaralhamento, ele não vinha da
energia — vinha de o modelo ter três colunas a mais para ajustar.

Uso
---
    python scripts/pipeline/06c_docking_increment.py [--models lightgbm,xgboost]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.descriptors.featurizers import REGISTRY
from egfr_qsar.modeling.models import (
    build_estimator,
    get_param_distributions,
    suggested_search_jobs,
)
from egfr_qsar.modeling.nested_cv import nested_cross_validate
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, write_table
from egfr_qsar.utils.logging import configure_console, get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)

#: Condições comparadas. ``embaralhado`` é o controle negativo.
CONDITIONS: tuple[str, ...] = ("sem_docking", "com_docking", "docking_embaralhado")


def docking_columns(cfg: Any, curated: pd.DataFrame) -> pd.DataFrame:  # noqa: ANN401
    """Devolve as colunas de ΔG alinhadas ao conjunto curado.

    Parameters
    ----------
    cfg : Config
        Configuração do projeto.
    curated : pandas.DataFrame
        Conjunto curado, na ordem canônica.

    Returns
    -------
    pandas.DataFrame
        Uma coluna por receptor, com ``NaN`` nos compostos não ancorados.

    Raises
    ------
    FileNotFoundError
        Se a tabela consolidada de ancoragem não existir.
    """
    path = Path(cfg.docking["results_table"]).with_name("docking_scores_wide.parquet")
    if not path.is_file():
        raise FileNotFoundError(
            f"Tabela de ancoragem ausente: {path}. Rode scripts/pipeline/07_dock_ligands.py."
        )
    wide = pd.read_parquet(path)
    merged = curated[["inchikey"]].merge(wide, on="inchikey", how="left")
    colunas = [c for c in merged.columns if c.startswith("dG_")]
    return merged[colunas].reset_index(drop=True)


def build_matrix(
    base: pd.DataFrame, energies: pd.DataFrame, condition: str, seed: int
) -> pd.DataFrame:
    """Monta a matriz de atributos de uma das condições.

    Parameters
    ----------
    base : pandas.DataFrame
        Descritores da representação, já restritos ao subconjunto ancorado.
    energies : pandas.DataFrame
        Colunas de ΔG, no mesmo subconjunto e na mesma ordem.
    condition : str
        Uma de :data:`CONDITIONS`.
    seed : int
        Semente do embaralhamento do controle negativo.

    Returns
    -------
    pandas.DataFrame
        Matriz pronta para a validação cruzada.
    """
    if condition == "sem_docking":
        return base
    if condition == "com_docking":
        return pd.concat([base, energies], axis=1)
    # Controle negativo: as mesmas colunas, com a correspondência composto-energia
    # destruída. Um ganho que sobrevive a isto é ganho de grau de liberdade, não de
    # informação física.
    rng = np.random.default_rng(seed)
    permutado = energies.iloc[rng.permutation(len(energies))].reset_index(drop=True)
    permutado.columns = [f"{c}_embaralhado" for c in permutado.columns]
    return pd.concat([base, permutado], axis=1)


def main() -> None:
    """Mede o ganho incremental do ΔG sobre a predição de potência."""
    configure_console()
    parser = argparse.ArgumentParser(description="Ganho incremental da energia de ancoragem.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--models", default="lightgbm,xgboost")
    parser.add_argument("--representations", default=None, help="padrão: todas")
    parser.add_argument("--schemes", default=None, help="padrão: as da configuração")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.seed)
    set_global_seed(seed)

    curated = read_table(Path(cfg.curation["interim_output"]))
    processed = Path(cfg.descriptors["output_dir"])
    tables_dir = ensure_dir(Path(cfg.reporting["tables_dir"]))
    results_dir = ensure_dir(tables_dir / "incremento_docking")

    energies_full = docking_columns(cfg, curated)
    # O subconjunto é definido uma vez e vale para as três condições: comparar matrizes
    # com `n` diferente responderia a outra pergunta.
    usable = energies_full.notna().all(axis=1).to_numpy()
    logger.info(
        "Compostos com ΔG nos três receptores: %d de %d (%.1f%%).",
        int(usable.sum()),
        len(curated),
        100 * usable.mean(),
    )
    energies = energies_full.loc[usable].reset_index(drop=True)
    y = curated.loc[usable, "pIC50"].to_numpy(dtype=float)
    groups = curated.loc[usable, "murcko_scaffold"].fillna("").to_numpy()

    modeling = cfg.modeling.to_dict()
    nested = modeling["nested_cv"]
    representations = (
        args.representations.split(",")
        if args.representations
        else list(cfg.descriptors["representations"])
    )
    schemes = args.schemes.split(",") if args.schemes else list(cfg.modeling["split_schemes"])
    models = [m for m in args.models.split(",") if m in set(cfg.modeling["regressors"])]

    registros: list[dict[str, Any]] = []
    for model in models:
        search_jobs, estimator_jobs = suggested_search_jobs(model, args.n_jobs)
        for representation in representations:
            spec = REGISTRY[representation]
            frame = pd.read_parquet(processed / f"{representation}.parquet")
            base = (
                frame.drop(columns=["inchikey"], errors="ignore").loc[usable].reset_index(drop=True)
            )
            for scheme in schemes:
                for condition in CONDITIONS:
                    destino = results_dir / f"{representation}__{model}__{scheme}__{condition}.json"
                    if destino.is_file() and not args.force:
                        registros.append(json.loads(destino.read_text(encoding="utf-8")))
                        continue

                    X = build_matrix(base, energies, condition, seed)
                    # Acrescentar colunas contínuas a uma fingerprint binária faz a matriz
                    # deixar de ser binária: a limpeza e a escala passam a ser necessárias,
                    # e o estimador tem de saber disso.
                    binario = spec.binary and condition == "sem_docking"
                    estimator = build_estimator(
                        model,
                        task="regression",
                        binary_features=binario,
                        seed=seed,
                        n_jobs=estimator_jobs,
                        cleaning=None if binario else cfg.descriptors["cleaning"].to_dict(),
                    )
                    distributions = get_param_distributions(
                        model, task="regression", n_features=X.shape[1], binary_features=binario
                    )
                    logger.info(
                        "%s | %s | %s | %s (%d atributos, n=%d)",
                        representation,
                        model,
                        scheme,
                        condition,
                        X.shape[1],
                        len(y),
                    )
                    resultado = nested_cross_validate(
                        estimator,
                        distributions,
                        X,
                        y,
                        task="regression",
                        scheme=scheme,
                        groups=groups,
                        outer_folds=int(nested["outer_folds"]),
                        inner_folds=int(nested["inner_folds"]),
                        search=str(nested["search"]),
                        n_iter=int(nested["n_iter"]),
                        scoring=modeling["scoring"]["regression"],
                        seed=seed,
                        search_jobs=search_jobs,
                    )
                    resultado.update(
                        {
                            "representation": representation,
                            "model": model,
                            "condition": condition,
                            "n_features": int(X.shape[1]),
                        }
                    )
                    destino.write_text(
                        json.dumps(resultado, indent=2, ensure_ascii=False, default=str),
                        encoding="utf-8",
                    )
                    registros.append(resultado)
                    logger.info("  -> r2 = %.4f", resultado["mean"].get("r2", float("nan")))

    if not registros:
        logger.warning("Nenhum resultado produzido.")
        return

    linhas = [
        {
            "representacao": r["representation"],
            "modelo": r["model"],
            "esquema": r["scheme"],
            "condicao": r["condition"],
            "r2": r["mean"].get("r2"),
            "r2_por_fold": r.get("fold_metrics", []),
        }
        for r in registros
    ]
    frame = pd.DataFrame(
        [{k: v for k, v in linha.items() if k != "r2_por_fold"} for linha in linhas]
    )
    write_table(frame, tables_dir / "incremento_docking.csv")

    pivot = frame.pivot_table(
        index=["representacao", "modelo", "esquema"], columns="condicao", values="r2"
    )
    if {"sem_docking", "com_docking"} <= set(pivot.columns):
        pivot["ganho"] = pivot["com_docking"] - pivot["sem_docking"]
        if "docking_embaralhado" in pivot:
            pivot["ganho_embaralhado"] = pivot["docking_embaralhado"] - pivot["sem_docking"]
    write_table(pivot.reset_index(), tables_dir / "incremento_docking_resumo.csv")
    print("\n=== Ganho incremental da energia de ancoragem sobre o pIC50 ===")
    print(pivot.round(4).to_string())


if __name__ == "__main__":
    main()

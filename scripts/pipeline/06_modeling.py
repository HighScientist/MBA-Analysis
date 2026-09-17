"""Etapa 6 do pipeline — validação cruzada aninhada de todas as combinações.

Percorre o produto cartesiano ``alvo × esquema de partição × representação × algoritmo``
e grava um JSON por combinação em ``reports/tables/cv/``. Cada arquivo é autossuficiente:
traz os escores por fold externo, os hiperparâmetros escolhidos em cada fold, as previsões
fora da amostra e os metadados de execução.

Os alvos são a classificação de atividade, a regressão de pIC50 e — assim que a tabela de
ancoragem existir — uma regressão da energia de ligação por receptor. O ΔG entra como
alvo, e não como atributo: a pergunta é se ele é predizível a partir da estrutura do
ligante.

A execução é **retomável**: combinações já gravadas são puladas, o que permite rodar em
sessões separadas, interromper e continuar sem perder trabalho.

Uso
---
    # Sondagem de custo antes de disparar a varredura completa
    python scripts/pipeline/06_modeling.py --probe

    # Varredura completa
    python scripts/pipeline/06_modeling.py

    # Recortes
    python scripts/pipeline/06_modeling.py --task regression --representations ecfp4,rdkit
    python scripts/pipeline/06_modeling.py --models xgboost,random_forest --schemes scaffold
    python scripts/pipeline/06_modeling.py --task docking_1M17
"""

from __future__ import annotations

import argparse
import json
import os
import time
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
from egfr_qsar.modeling.targets import build_targets
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)

#: Combinações usadas pela sondagem de custo: uma representação de cada porte e os
#: algoritmos que dominam o custo total.
_PROBE_REPRESENTATIONS: tuple[str, ...] = ("constitutional", "rdkit", "ecfp4", "mordred2d")
_PROBE_MODELS: tuple[str, ...] = ("random_forest", "xgboost", "svm", "knn", "mlp")

#: Ordem de execução dos algoritmos, do menor ao maior custo medido. Algoritmos ausentes
#: da lista de uma tarefa são simplesmente pulados, de modo que a mesma ordem serve para
#: classificação e regressão.
_MODEL_PRIORITY: tuple[str, ...] = (
    "dummy",  # referência trivial: custa segundos e ancora a leitura de tudo
    "knn1",
    "xgboost",  # rápido e forte: o primeiro bloco completo já é informativo
    "lightgbm",
    "random_forest",
    "extra_trees",
    "knn",
    "naive_bayes",
    "logistic",
    "ridge",
    "lasso",
    "pls",
    "catboost",
    "mlp",
    "svm",  # custo quadrático em n; fecha a fila
)


def load_representation(name: str, processed_dir: Path, curated: pd.DataFrame) -> pd.DataFrame:
    """Lê a matriz de uma representação e confere o alinhamento com o conjunto curado.

    Parameters
    ----------
    name : str
        Nome da representação.
    processed_dir : Path
        Diretório com os Parquet.
    curated : pandas.DataFrame
        Conjunto curado, usado para conferir a ordem por InChIKey.

    Returns
    -------
    pandas.DataFrame
        Matriz de atributos, sem a coluna de identificador.

    Raises
    ------
    FileNotFoundError
        Se o Parquet não existir.
    ValueError
        Se a ordem das linhas não corresponder ao conjunto curado.
    """
    path = processed_dir / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Representação '{name}' não calculada: {path}")
    frame = pd.read_parquet(path)
    if "inchikey" in frame.columns:
        if (
            not frame["inchikey"]
            .reset_index(drop=True)
            .equals(curated["inchikey"].reset_index(drop=True))
        ):
            raise ValueError(
                f"Representação '{name}' não está alinhada ao conjunto curado. "
                "Recalcule com scripts/pipeline/03_descriptors.py --force."
            )
        frame = frame.drop(columns=["inchikey"])
    return frame.reset_index(drop=True)


def result_path(results_dir: Path, task: str, scheme: str, representation: str, model: str) -> Path:
    """Compõe o caminho do JSON de uma combinação."""
    return results_dir / f"{task}__{scheme}__{representation}__{model}.json"


def run_combination(
    *,
    task: str,
    kind: str,
    scheme: str,
    representation: str,
    model: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    cfg: Any,  # noqa: ANN401
    n_jobs_total: int,
) -> dict[str, Any]:
    """Executa a nested CV de uma combinação e devolve o resultado serializável.

    ``task`` é o nome do alvo, que vai para o nome do arquivo e para as tabelas;
    ``kind`` é o tipo de problema. Os dois coincidem para bioatividade, mas um alvo
    de ancoragem chama-se ``docking_1M17`` e é uma regressão.
    """
    spec = REGISTRY[representation]
    modeling = cfg.modeling.to_dict()
    nested = modeling["nested_cv"]

    search_jobs, estimator_jobs = suggested_search_jobs(model, n_jobs_total)
    estimator = build_estimator(
        model,
        task=kind,
        binary_features=spec.binary,
        seed=int(cfg.seed),
        n_jobs=estimator_jobs,
        cleaning=None if spec.binary else cfg.descriptors["cleaning"].to_dict(),
    )
    distributions = get_param_distributions(
        model, task=kind, n_features=X.shape[1], binary_features=spec.binary
    )

    result = nested_cross_validate(
        estimator,
        distributions,
        X,
        y,
        task=kind,
        scheme=scheme,
        groups=groups,
        outer_folds=int(nested["outer_folds"]),
        inner_folds=int(nested["inner_folds"]),
        search=str(nested["search"]),
        n_iter=int(nested["n_iter"]),
        scoring=modeling["scoring"][kind],
        seed=int(cfg.seed),
        search_jobs=search_jobs,
    )
    result.update(
        {
            "task": task,
            "task_kind": kind,
            "representation": representation,
            "dimensionality": spec.dimensionality,
            "binary_representation": spec.binary,
            "model": model,
        }
    )
    return result


def main() -> None:
    """Executa a varredura de modelagem clássica."""
    parser = argparse.ArgumentParser(
        description="Nested CV das combinações representação × algoritmo."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--task",
        default=None,
        help="classification, regression ou docking_<PDB> (padrão: todos os disponíveis).",
    )
    parser.add_argument("--schemes", default=None, help="random,scaffold")
    parser.add_argument("--representations", default=None, help="lista separada por vírgula")
    parser.add_argument("--models", default=None, help="lista separada por vírgula")
    parser.add_argument(
        "--probe", action="store_true", help="Sondagem de custo em um recorte pequeno."
    )
    parser.add_argument("--force", action="store_true", help="Recalcula combinações já gravadas.")
    parser.add_argument("--n-jobs", type=int, default=None, help="Núcleos disponíveis.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg.seed))

    n_jobs_total = args.n_jobs or max(1, (os.cpu_count() or 4) - 2)
    curated = read_table(Path(cfg.curation["interim_output"]))
    processed_dir = Path(cfg.descriptors["output_dir"])
    results_dir = ensure_dir(Path(cfg.modeling["results_dir"]))

    targets, task_kind = build_targets(cfg, curated)
    groups = curated["murcko_scaffold"].fillna("").to_numpy()

    tasks = [args.task] if args.task else list(targets)
    unknown = [t for t in tasks if t not in targets]
    if unknown:
        raise SystemExit(
            f"Alvo(s) inexistente(s): {', '.join(unknown)}. Disponíveis: {', '.join(targets)}."
        )
    schemes = args.schemes.split(",") if args.schemes else list(cfg.modeling["split_schemes"])
    representations = (
        args.representations.split(",")
        if args.representations
        else (
            list(_PROBE_REPRESENTATIONS) if args.probe else list(cfg.descriptors["representations"])
        )
    )

    # A fila é ordenada por algoritmo, do mais barato-e-forte ao mais caro. Assim, a
    # cada algoritmo concluído existe um **bloco completo** (todas as representações,
    # os dois esquemas, as duas tarefas) — que é exatamente o que o teste de Friedman
    # exige. Uma varredura interrompida no meio ainda produz análise válida; uma
    # varredura em ordem arbitrária, não.
    combos: list[tuple[str, str, str, str]] = []
    for model in _MODEL_PRIORITY:
        for task in tasks:
            # Algoritmos aplicáveis ao tipo de problema deste alvo. A interseção com um
            # `--models` explícito é obrigatória: sem ela, pedir `--models naive_bayes`
            # enfileirava um classificador contra os alvos de regressão de ΔG e gravava um
            # arquivo de falha por combinação. Um recorte pedido pelo usuário restringe o
            # que roda; não autoriza o que não faz sentido.
            aplicaveis = set(
                cfg.modeling["classifiers" if task_kind[task] == "classification" else "regressors"]
            )
            if args.models:
                available = [m for m in args.models.split(",") if m in aplicaveis]
            elif args.probe:
                available = [m for m in _PROBE_MODELS if m in aplicaveis]
            else:
                available = sorted(aplicaveis)
            if model not in available:
                continue
            for scheme in schemes:
                for representation in representations:
                    combos.append((task, scheme, representation, model))

    pending = [c for c in combos if args.force or not result_path(results_dir, *c).is_file()]
    logger.info(
        "Combinações: %d no total, %d pendentes, %d já gravadas.",
        len(combos),
        len(pending),
        len(combos) - len(pending),
    )

    cache: dict[str, pd.DataFrame] = {}
    timings: list[dict[str, Any]] = []
    started_all = time.perf_counter()

    for position, (task, scheme, representation, model) in enumerate(pending, start=1):
        if representation not in cache:
            cache[representation] = load_representation(representation, processed_dir, curated)
        X = cache[representation]
        y_full = np.asarray(targets[task], dtype=float)
        # Um alvo de ancoragem não cobre todos os compostos: os excluídos do docking
        # por elemento sem parametrização ficam sem energia. Restringir o subconjunto
        # aqui mantém os demais alvos intactos.
        usable = np.isfinite(y_full)
        X_task = X if usable.all() else X.loc[usable].reset_index(drop=True)
        y_task = np.asarray(targets[task])[usable]
        groups_task = groups[usable]

        logger.info(
            "[%d/%d] %s (n=%d) | %s | %s (%d atributos) | %s",
            position,
            len(pending),
            task,
            len(y_task),
            scheme,
            representation,
            X_task.shape[1],
            model,
        )
        started = time.perf_counter()
        try:
            result = run_combination(
                task=task,
                kind=task_kind[task],
                scheme=scheme,
                representation=representation,
                model=model,
                X=X_task,
                y=y_task,
                groups=groups_task,
                cfg=cfg,
                n_jobs_total=n_jobs_total,
            )
        except Exception as exc:  # noqa: BLE001 — uma combinação não pode derrubar a varredura
            logger.error(
                "Combinação %s/%s/%s/%s falhou: %s: %s",
                task,
                scheme,
                representation,
                model,
                type(exc).__name__,
                exc,
            )
            result_path(results_dir, task, scheme, representation, model).with_suffix(
                ".failed.json"
            ).write_text(
                json.dumps(
                    {
                        "task": task,
                        "scheme": scheme,
                        "representation": representation,
                        "model": model,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            continue

        elapsed = time.perf_counter() - started
        out = result_path(results_dir, task, scheme, representation, model)
        out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        timings.append(
            {
                "task": task,
                "scheme": scheme,
                "representation": representation,
                "model": model,
                "n_features": X_task.shape[1],
                "n_samples": len(y_task),
                "seconds": round(elapsed, 1),
            }
        )
        primary = "roc_auc" if task_kind[task] == "classification" else "r2"
        logger.info(
            "  -> %s = %.4f ± %.4f  (%.1f s)",
            primary,
            result["mean"].get(primary, float("nan")),
            result["std"].get(primary, float("nan")),
            elapsed,
        )

    total = time.perf_counter() - started_all
    logger.info("Varredura concluída em %.1f min.", total / 60)

    if timings:
        frame = pd.DataFrame(timings).sort_values("seconds", ascending=False)
        frame.to_csv(results_dir / "_timings.csv", index=False)
        print("\n=== Tempo por combinação (10 mais caras) ===")
        print(frame.head(10).to_string(index=False))
        mediana = float(frame["seconds"].median())
        print(f"\nTotal: {total / 60:.1f} min | mediana por combinação: {mediana:.1f} s")
        if args.probe:
            n_full = (
                len(list(cfg.descriptors["representations"]))
                * (len(cfg.modeling["classifiers"]) + len(cfg.modeling["regressors"]))
                * len(schemes)
            )
            print(
                f"\nProjeção para a varredura completa ({n_full} combinações): "
                f"{n_full * frame['seconds'].median() / 3600:.1f} h "
                f"(mediana) a {n_full * frame['seconds'].mean() / 3600:.1f} h (média)"
            )


if __name__ == "__main__":
    main()

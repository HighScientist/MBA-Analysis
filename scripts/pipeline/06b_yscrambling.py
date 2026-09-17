"""Etapa 6b — controle negativo por embaralhamento de rótulos (*y-scrambling*).

As referências triviais estabelecem o piso do **algoritmo**: quanto se consegue sem
aprender nada de estrutura. Elas não estabelecem o piso do **delineamento**: quanto se
consegue com um modelo real sobre rótulos que não têm relação alguma com a molécula. Essa
segunda pergunta é a que o embaralhamento responde, e é a que separa sinal químico de
artefato de partição — sobretudo num conjunto dominado por séries de análogos, em que a
estrutura de grupos por si só carrega informação.

O procedimento é o teste de permutação de Ojala e Garriga: a mesma partição externa, o
mesmo estimador, os rótulos permutados ``n`` vezes. O valor-p é a fração de permutações
que igualam ou superam o escore observado.

Uma simplificação é declarada: o estimador é ajustado com os hiperparâmetros **já
escolhidos** na varredura, e não com uma busca interna por permutação. Refazer a busca a
cada permutação multiplicaria o custo pelo número de candidatos sem mudar a conclusão —
um modelo que não encontra sinal em rótulos aleatórios não o encontra com outro
hiperparâmetro.

Uso
---
    python scripts/pipeline/06b_yscrambling.py [--permutations 100] [--n-jobs 8]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.descriptors.featurizers import REGISTRY
from egfr_qsar.modeling.models import BASELINES, build_estimator
from egfr_qsar.modeling.splits import make_cv_splitter
from egfr_qsar.modeling.targets import build_targets
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, write_table
from egfr_qsar.utils.logging import configure_console, get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)


def best_non_trivial(
    summary: pd.DataFrame, task: str, scheme: str, metric: str
) -> pd.Series | None:
    """Melhor combinação clássica que **não** seja uma referência trivial.

    Embaralhar rótulos contra um preditor maioritário não informa nada: ele já ignora a
    molécula. O controle só é interpretável sobre um modelo que aprende.

    O recorte também exclui as arquiteturas profundas: elas não passam pela interface do
    scikit-learn nem pelo registro de representações, e o teste de permutação aqui é o do
    ``sklearn``. Um controle equivalente para o eixo profundo é trabalho da etapa 8.

    Parameters
    ----------
    summary : pandas.DataFrame
        Resumo consolidado da validação cruzada.
    task, scheme, metric : str
        Recorte a examinar.

    Returns
    -------
    pandas.Series | None
        A linha da melhor combinação não trivial, ou ``None`` se não houver.
    """
    subset = summary[
        (summary["task"] == task)
        & (summary["scheme"] == scheme)
        & (summary["metric"] == metric)
        & (summary["family"] == "classica")
        & (~summary["model"].isin(BASELINES))
        & (summary["representation"].isin(REGISTRY))
    ]
    if subset.empty:
        return None
    return subset.sort_values("mean", ascending=False).iloc[0]


def permutation_test(
    estimator: Any,  # noqa: ANN401
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    groups: np.ndarray,
    splitter: Any,  # noqa: ANN401
    scoring: str,
    n_permutations: int,
    n_jobs: int | None,
    seed: int,
) -> tuple[float, np.ndarray, float]:
    """Teste de permutação com o agrupamento usado **só** para particionar.

    ``sklearn.model_selection.permutation_test_score`` aceita ``groups`` e o usa para duas
    coisas ao mesmo tempo: restringir a partição e **restringir a permutação ao interior de
    cada grupo**. Num conjunto de séries de análogos, a segunda torna o teste inútil:
    permutar rótulos dentro de um esqueleto cujos membros têm atividade parecida devolve
    quase o mesmo vetor, a hipótese nula fica quase idêntica à observação e o controle
    negativo passa a "confirmar" um sinal que não testou. Medido aqui antes da correção:
    AUC-ROC de 0,89 sob rótulos supostamente aleatórios.

    A permutação correta é **global** — ela desfaz a associação entre estrutura e rótulo,
    inclusive a que vem do esqueleto —, enquanto o agrupamento continua valendo para
    montar as partições.

    Parameters
    ----------
    estimator : sklearn estimator
        Estimador já parametrizado.
    X : pandas.DataFrame
        Matriz de atributos.
    y : numpy.ndarray
        Vetor-alvo observado.
    groups : numpy.ndarray
        Identificador de grupo por composto, usado apenas pelo particionador.
    splitter : sklearn splitter
        Objeto de validação cruzada.
    scoring : str
        Métrica.
    n_permutations : int
        Número de permutações.
    n_jobs : int | None
        Paralelismo da validação cruzada.
    seed : int
        Semente das permutações.

    Returns
    -------
    tuple[float, numpy.ndarray, float]
        Escore observado, escores permutados e valor-p.
    """
    from sklearn.model_selection import cross_val_score

    def evaluate(target: np.ndarray) -> float:
        scores = cross_val_score(
            estimator, X, target, groups=groups, cv=splitter, scoring=scoring, n_jobs=n_jobs
        )
        return float(np.mean(scores))

    observed = evaluate(y)
    rng = np.random.default_rng(seed)
    permuted = np.array([evaluate(rng.permutation(y)) for _ in range(n_permutations)])
    # Convenção de Ojala e Garriga: o observado entra na contagem, o que evita p = 0.
    p_value = float((np.sum(permuted >= observed) + 1) / (n_permutations + 1))
    return observed, permuted, p_value


def coerce(value: Any) -> Any:  # noqa: ANN401
    """Recupera o tipo de um hiperparâmetro serializado como texto.

    As primeiras rodadas da varredura gravaram os hiperparâmetros como strings, e
    ``max_depth="5"`` não é aceito onde o estimador espera um inteiro. Rodadas posteriores
    gravam tipos nativos; a coerção aqui aceita os dois formatos, para que um resultado
    antigo continue utilizável sem ser recalculado.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    lowered = text.lower()
    if lowered in {"none", "null"}:
        return None
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return value


def selected_hyperparameters(path: Path) -> dict[str, Any]:
    """Hiperparâmetros mais frequentes entre os folds externos de uma combinação.

    A nested CV escolhe um conjunto por fold; não existe "o" conjunto vencedor. O modo —
    o mais frequente por chave — é a escolha defensável para reajustar uma única vez, e a
    dispersão entre folds fica registrada no próprio arquivo de resultado.

    Parameters
    ----------
    path : Path
        JSON gravado pela etapa 6.

    Returns
    -------
    dict
        Hiperparâmetros a aplicar, possivelmente vazio.
    """
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    per_fold = payload.get("best_params") or []
    if not per_fold:
        return {}
    chosen: dict[str, Any] = {}
    keys = {key for fold in per_fold for key in fold}
    for key in keys:
        values = [repr(fold[key]) for fold in per_fold if key in fold]
        most_common, _ = Counter(values).most_common(1)[0]
        for fold in per_fold:
            if key in fold and repr(fold[key]) == most_common:
                chosen[key] = coerce(fold[key])
                break
    return chosen


def main() -> None:
    """Executa o controle negativo e grava o relatório."""
    configure_console()
    parser = argparse.ArgumentParser(description="Controle negativo por y-scrambling.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--task", default=None, help="Restringe a um alvo.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.seed)
    set_global_seed(seed)

    tables_dir = ensure_dir(Path(cfg.reporting["tables_dir"]))
    summary_path = tables_dir / "cv_resultados_resumo.csv"
    if not summary_path.is_file():
        logger.error("Resumo de CV ausente (%s). Rode a etapa 10 antes.", summary_path)
        return

    summary = read_table(summary_path)
    curated = read_table(Path(cfg.curation["interim_output"]))
    processed_dir = Path(cfg.descriptors["output_dir"])
    results_dir = Path(cfg.modeling["results_dir"])
    groups = curated["murcko_scaffold"].fillna("").to_numpy()
    targets, kinds = build_targets(cfg, curated)

    nested = cfg.modeling["nested_cv"].to_dict()
    records: list[dict[str, Any]] = []

    tasks = [args.task] if args.task else list(targets)
    for task in tasks:
        kind = kinds[task]
        metric = "roc_auc" if kind == "classification" else "r2"
        scoring = cfg.modeling["scoring"][kind]
        for scheme in cfg.modeling["split_schemes"]:
            best = best_non_trivial(summary, task, scheme, metric)
            if best is None:
                logger.warning(
                    "Sem modelo não trivial em %s/%s ainda; controle negativo adiado.",
                    task,
                    scheme,
                )
                continue

            representation, model = str(best["representation"]), str(best["model"])
            spec = REGISTRY[representation]
            frame = pd.read_parquet(processed_dir / f"{representation}.parquet")
            X = frame.drop(columns=["inchikey"], errors="ignore").reset_index(drop=True)

            y_full = np.asarray(targets[task], dtype=float)
            usable = np.isfinite(y_full)
            X_task = X if usable.all() else X.loc[usable].reset_index(drop=True)
            y_task = np.asarray(targets[task])[usable]
            groups_task = groups[usable]

            estimator = build_estimator(
                model,
                task=kind,
                binary_features=spec.binary,
                seed=seed,
                n_jobs=1,
                cleaning=None if spec.binary else cfg.descriptors["cleaning"].to_dict(),
            )
            params = selected_hyperparameters(
                results_dir / f"{task}__{scheme}__{representation}__{model}.json"
            )
            if params:
                estimator.set_params(**params)

            splitter = make_cv_splitter(
                scheme=scheme, task=kind, n_splits=int(nested["outer_folds"]), seed=seed
            )
            logger.info(
                "Embaralhando %s/%s: %s × %s, %d permutações (n=%d).",
                task,
                scheme,
                representation,
                model,
                args.permutations,
                len(y_task),
            )
            observed, permuted, p_value = permutation_test(
                estimator,
                X_task,
                y_task,
                groups=groups_task,
                splitter=splitter,
                scoring=scoring,
                n_permutations=int(args.permutations),
                n_jobs=args.n_jobs,
                seed=seed,
            )
            records.append(
                {
                    "task": task,
                    "scheme": scheme,
                    "representation": representation,
                    "model": model,
                    "metric": scoring,
                    "escore_observado": round(float(observed), 4),
                    "escore_permutado_medio": round(float(np.mean(permuted)), 4),
                    "escore_permutado_desvio": round(float(np.std(permuted, ddof=1)), 4),
                    "escore_permutado_maximo": round(float(np.max(permuted)), 4),
                    "n_permutacoes": int(args.permutations),
                    "p_valor": float(p_value),
                    "hiperparametros": json.dumps(params, default=str),
                }
            )
            logger.info(
                "  observado %.4f | permutado %.4f ± %.4f | p = %.4f",
                observed,
                float(np.mean(permuted)),
                float(np.std(permuted, ddof=1)),
                p_value,
            )

    if not records:
        logger.warning("Nenhum controle negativo executado.")
        return

    frame = pd.DataFrame(records)
    write_table(frame, tables_dir / "controle_yscrambling.csv")
    print("\n=== Controle negativo por embaralhamento de rótulos ===")
    print(frame.drop(columns=["hiperparametros"]).to_string(index=False))


if __name__ == "__main__":
    main()

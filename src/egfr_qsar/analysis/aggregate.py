"""Leitura e consolidação dos resultados de validação cruzada.

Cada combinação avaliada — clássica ou profunda — grava um JSON autossuficiente. Este
módulo os lê e produz duas visões:

**Longa (*tidy*).** Uma linha por ``(tarefa, esquema, representação, modelo, fold,
métrica)``. É a forma que os testes estatísticos consomem, porque preserva o escore por
fold, que é a unidade pareável entre modelos.

**Larga.** Uma linha por combinação, com média, desvio e intervalo de confiança por
bootstrap. É a forma que vira tabela do TCC.

A regra que atravessa o módulo: **nada é agregado sobre folds diferentes de modelos
diferentes**. Comparar a média de um modelo avaliado em cinco folds com a de outro
avaliado em quatro produz um número que parece uma comparação e não é.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.modeling.compare import bootstrap_ci
from egfr_qsar.modeling.metrics import HIGHER_IS_BETTER
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["load_cv_results", "to_long", "to_summary", "pivot_for_tests", "COMBINATION_KEYS"]

#: Colunas que identificam univocamente uma combinação avaliada.
COMBINATION_KEYS: tuple[str, ...] = ("task", "scheme", "representation", "model")


def load_cv_results(*directories: str | Path) -> list[dict[str, Any]]:
    """Lê todos os JSON de resultado dos diretórios dados.

    Parameters
    ----------
    *directories : str | Path
        Diretórios com os JSON gravados pelas etapas 6 e 8.

    Returns
    -------
    list[dict]
        Resultados carregados. Arquivos ``*.failed.json`` são ignorados, mas contados
        no log — uma falha silenciosa vira um buraco no delineamento.
    """
    results: list[dict[str, Any]] = []
    n_failed = 0
    for directory in directories:
        path = Path(directory)
        if not path.is_dir():
            logger.warning("Diretório de resultados inexistente: %s", path)
            continue
        for file in sorted(path.glob("*.json")):
            if file.name.startswith("_"):
                continue
            if file.name.endswith(".failed.json"):
                n_failed += 1
                continue
            try:
                results.append(json.loads(file.read_text(encoding="utf-8")))
            except json.JSONDecodeError as exc:
                logger.warning("JSON de resultado ilegível (%s): %s", file.name, exc)
    logger.info(
        "Resultados carregados: %d combinações (%d falhas registradas).", len(results), n_failed
    )
    return results


def to_long(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Converte os resultados para a forma longa, uma linha por fold e métrica.

    Parameters
    ----------
    results : list[dict]
        Saída de :func:`load_cv_results`.

    Returns
    -------
    pandas.DataFrame
        Colunas: ``task``, ``scheme``, ``representation``, ``model``, ``family``,
        ``dimensionality``, ``fold``, ``metric``, ``value``.
    """
    rows: list[dict[str, Any]] = []
    for result in results:
        family = result.get("family", "classica")
        for fold, metrics in enumerate(result.get("fold_metrics", []), start=1):
            for metric, value in metrics.items():
                rows.append(
                    {
                        "task": result["task"],
                        "scheme": result["scheme"],
                        "representation": result.get("representation", "?"),
                        "model": result.get("model", "?"),
                        "family": family,
                        "dimensionality": result.get("dimensionality", "?"),
                        "n_features": result.get("n_features"),
                        "fold": fold,
                        "metric": metric,
                        "value": float(value) if value is not None else np.nan,
                    }
                )
    frame = pd.DataFrame(rows)
    if frame.empty:
        logger.warning("Nenhum resultado convertido para a forma longa.")
        return frame
    frame["combination"] = frame["representation"] + " × " + frame["model"]
    return frame


def to_summary(
    long: pd.DataFrame, *, bootstrap_iterations: int = 1000, seed: int = 42
) -> pd.DataFrame:
    """Resume a forma longa em uma linha por combinação e métrica.

    Parameters
    ----------
    long : pandas.DataFrame
        Saída de :func:`to_long`.
    bootstrap_iterations : int, optional
        Reamostragens do intervalo de confiança.
    seed : int, optional
        Semente do bootstrap.

    Returns
    -------
    pandas.DataFrame
        Média, desvio, mínimo, máximo e intervalo de confiança de 95% por combinação.
    """
    if long.empty:
        return long

    records: list[dict[str, Any]] = []
    keys = [*COMBINATION_KEYS, "family", "dimensionality", "n_features", "metric"]
    for values, group in long.groupby(keys, dropna=False):
        scores = group["value"].to_numpy(dtype=float)
        finite = scores[np.isfinite(scores)]
        lower, upper = bootstrap_ci(scores, n_iterations=bootstrap_iterations, seed=seed)
        record = dict(zip(keys, values, strict=True))
        # Uma métrica pode ser indefinida por construção — a correlação de Spearman de um
        # regressor que prevê sempre a média, por exemplo. Nesse caso o resumo devolve
        # NaN explicitamente, em vez de deixar o NumPy avisar e produzir o mesmo NaN.
        record.update(
            {
                "n_folds": int(finite.size),
                "mean": float(finite.mean()) if finite.size else np.nan,
                "std": float(finite.std(ddof=1)) if finite.size > 1 else np.nan,
                "min": float(finite.min()) if finite.size else np.nan,
                "max": float(finite.max()) if finite.size else np.nan,
                "ci_lower": lower,
                "ci_upper": upper,
                "higher_is_better": HIGHER_IS_BETTER.get(str(record["metric"]), True),
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def pivot_for_tests(
    long: pd.DataFrame,
    *,
    task: str,
    scheme: str,
    metric: str,
    by: str = "combination",
) -> pd.DataFrame:
    """Monta a matriz folds × modelos exigida pelos testes de múltiplas comparações.

    Parameters
    ----------
    long : pandas.DataFrame
        Saída de :func:`to_long`.
    task, scheme, metric : str
        Recorte a analisar.
    by : str, optional
        Coluna que define o "modelo" na comparação: ``combination`` (representação ×
        algoritmo), ``model`` (algoritmo, agregando representações) ou
        ``representation``.

    Returns
    -------
    pandas.DataFrame
        Linhas = folds, colunas = níveis de ``by``. Colunas com qualquer fold ausente
        são descartadas, porque o teste de Friedman exige blocos completos.
    """
    subset = long[(long["task"] == task) & (long["scheme"] == scheme) & (long["metric"] == metric)]
    if subset.empty:
        return pd.DataFrame()

    wide = subset.pivot_table(index="fold", columns=by, values="value", aggfunc="mean")
    complete = wide.dropna(axis=1, how="any")
    dropped = wide.shape[1] - complete.shape[1]
    if dropped:
        logger.info(
            "%s/%s/%s: %d de %d colunas descartadas por bloco incompleto.",
            task,
            scheme,
            metric,
            dropped,
            wide.shape[1],
        )
    return complete

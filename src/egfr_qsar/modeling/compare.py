"""Comparação estatística pareada entre modelos.

Aplica o teste de Wilcoxon dos postos sinalizados sobre os escores por fold
(ou por composto) de pares de modelos, com correção de Bonferroni para
múltiplas comparações (Subramanian et al., 2016; Ji et al., 2022).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def wilcoxon_bonferroni(
    scores: dict[str, np.ndarray],
    *,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compara modelos par a par via Wilcoxon com correção de Bonferroni.

    Parameters
    ----------
    scores : dict[str, numpy.ndarray]
        Mapeia o nome de cada modelo aos seus escores pareados (ex.: métrica por
        fold externo). Todos os vetores devem ter o mesmo comprimento.
    alpha : float, optional
        Nível de significância antes da correção.

    Returns
    -------
    pandas.DataFrame
        Uma linha por par com ``statistic``, ``p_value``, ``p_value_bonferroni``
        e ``significant``.

    Raises
    ------
    ValueError
        Se houver menos de dois modelos ou comprimentos divergentes.
    """
    names = list(scores)
    if len(names) < 2:
        raise ValueError("São necessários ao menos dois modelos para comparar.")
    lengths = {len(v) for v in scores.values()}
    if len(lengths) != 1:
        raise ValueError("Todos os vetores de escores devem ter o mesmo comprimento.")

    pairs = list(combinations(names, 2))
    n_comparisons = len(pairs)
    rows: list[dict[str, object]] = []

    for a, b in pairs:
        try:
            stat, p = wilcoxon(scores[a], scores[b])
        except ValueError:
            # Ocorre quando todas as diferenças são zero (modelos idênticos).
            stat, p = float("nan"), 1.0
        p_corrected = min(1.0, p * n_comparisons)
        rows.append({
            "model_a": a,
            "model_b": b,
            "statistic": float(stat),
            "p_value": float(p),
            "p_value_bonferroni": float(p_corrected),
            "significant": bool(p_corrected < alpha),
        })

    return pd.DataFrame(rows)

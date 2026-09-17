"""Comparação estatística entre muitos modelos, sobre os escores por fold.

Comparar dezenas de modelos não é o mesmo problema que comparar dois. Com 2 modelos, um
Wilcoxon pareado resolve. Com 30, fazer 435 testes pareados e corrigir por Bonferroni é
tão conservador que nada resulta significativo — e mesmo assim o procedimento continua
sendo criticado porque cada teste usa só um par, descartando a informação dos demais.

O procedimento adotado é o recomendado por Demšar (2006) e refinado por García e
Herrera (2008) para comparar múltiplos classificadores em múltiplos conjuntos:

1. **Ranquear** os modelos dentro de cada fold (o fold faz o papel de "conjunto de
   dados" do procedimento original). Ranquear, e não comparar médias, torna o
   procedimento robusto a escalas diferentes entre folds.
2. **Teste de Friedman** sobre os ranques médios: a hipótese nula é que todos os modelos
   têm o mesmo ranque esperado.
3. **Pós-hoc de Nemenyi** quando o Friedman rejeita, com a **diferença crítica** que
   define quando dois ranques médios são distinguíveis.

Para contrastes declarados a priori — "ECFP4 supera MACCS", "partição por esqueleto
degrada o desempenho" — o Wilcoxon pareado com correção de Holm continua sendo o
instrumento certo, porque a hipótese foi formulada antes de ver o resultado.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from egfr_qsar.modeling.metrics import HIGHER_IS_BETTER
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "FriedmanResult",
    "average_ranks",
    "critical_difference",
    "friedman_test",
    "nemenyi_posthoc",
    "minimum_achievable_p",
    "pairwise_wilcoxon",
    "bootstrap_ci",
]


@dataclass(frozen=True)
class FriedmanResult:
    """Resultado do teste de Friedman sobre os escores por fold."""

    statistic: float
    p_value: float
    n_models: int
    n_folds: int
    significant: bool
    alpha: float


def _orient(scores: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Inverte o sinal quando a métrica é do tipo "menor é melhor"."""
    return scores if HIGHER_IS_BETTER.get(metric, True) else -scores


def average_ranks(scores: pd.DataFrame, metric: str = "roc_auc") -> pd.Series:
    """Calcula o ranque médio de cada modelo ao longo dos folds.

    Parameters
    ----------
    scores : pandas.DataFrame
        Linhas = folds, colunas = modelos, valores = métrica naquele fold.
    metric : str, optional
        Nome da métrica, usado apenas para saber a direção de "melhor".

    Returns
    -------
    pandas.Series
        Ranque médio por modelo, do melhor (1) ao pior. Ordenada de forma crescente.
    """
    oriented = _orient(scores, metric)
    ranks = oriented.rank(axis=1, ascending=False, method="average")
    return ranks.mean(axis=0).sort_values()


def friedman_test(
    scores: pd.DataFrame, *, metric: str = "roc_auc", alpha: float = 0.05
) -> FriedmanResult:
    """Aplica o teste de Friedman aos escores por fold.

    Parameters
    ----------
    scores : pandas.DataFrame
        Linhas = folds, colunas = modelos.
    metric : str, optional
        Métrica avaliada.
    alpha : float, optional
        Nível de significância.

    Returns
    -------
    FriedmanResult

    Raises
    ------
    ValueError
        Se houver menos de três modelos ou menos de dois folds.
    """
    clean = scores.dropna(axis=1, how="any")
    if clean.shape[1] < 3:
        raise ValueError(
            f"O teste de Friedman exige ao menos três modelos sem valores ausentes; "
            f"há {clean.shape[1]}."
        )
    if clean.shape[0] < 2:
        raise ValueError("O teste de Friedman exige ao menos dois folds.")

    oriented = _orient(clean, metric)
    # Um bloco em que, **dentro de cada fold**, todos os modelos produzem o mesmo
    # escore — vários classificadores triviais juntos, por exemplo — não tem ranque a
    # comparar, e a estatística de Friedman divide por zero. A condição é a variação
    # *entre modelos dentro do fold*, e não a variação do ranque de um modelo entre
    # folds: esta última é zero justamente quando a separação é perfeita, que é o caso
    # mais significativo possível.
    within_fold_spread = float(np.nansum(np.nanstd(oriented.to_numpy(), axis=1)))
    if within_fold_spread == 0.0:
        logger.info("Bloco sem variação entre modelos — teste de Friedman não aplicável.")
        return FriedmanResult(
            statistic=float("nan"),
            p_value=1.0,
            n_models=int(clean.shape[1]),
            n_folds=int(clean.shape[0]),
            significant=False,
            alpha=alpha,
        )

    statistic, p_value = friedmanchisquare(*[oriented[c].to_numpy() for c in oriented.columns])
    return FriedmanResult(
        statistic=float(statistic),
        p_value=float(p_value),
        n_models=int(clean.shape[1]),
        n_folds=int(clean.shape[0]),
        significant=bool(p_value < alpha),
        alpha=alpha,
    )


def nemenyi_posthoc(scores: pd.DataFrame, *, metric: str = "roc_auc") -> pd.DataFrame:
    """Aplica o pós-hoc de Nemenyi e devolve a matriz de valores-p.

    Parameters
    ----------
    scores : pandas.DataFrame
        Linhas = folds, colunas = modelos.
    metric : str, optional
        Métrica avaliada.

    Returns
    -------
    pandas.DataFrame
        Matriz simétrica de valores-p entre todos os pares de modelos.
    """
    import scikit_posthocs as sp

    oriented = _orient(scores.dropna(axis=1, how="any"), metric)
    labels = dict(enumerate(oriented.columns))
    return sp.posthoc_nemenyi_friedman(oriented.to_numpy()).rename(index=labels, columns=labels)


def critical_difference(n_models: int, n_folds: int, *, alpha: float = 0.05) -> float:
    """Calcula a diferença crítica do teste de Nemenyi.

    Dois modelos cujos ranques médios diferem menos que este valor não são
    distinguíveis ao nível ``alpha``. É o número que dá sentido a um diagrama de
    diferença crítica: sem ele, o diagrama é apenas um ranking ordenado.

    O valor crítico ``q_alpha`` é o quantil da distribuição da amplitude studentizada
    com infinitos graus de liberdade, dividido por raiz de dois. A literatura costuma
    trazê-lo tabelado até vinte ou trinta modelos (Demsar, 2006, Tabela 5); aqui ele é
    **calculado**, porque o delineamento deste trabalho compara bem mais que trinta
    combinações e uma tabela truncada faria a análise falhar exatamente no caso em que
    ela é mais necessária.

    Parameters
    ----------
    n_models : int
        Número de modelos comparados.
    n_folds : int
        Número de folds (as unidades experimentais do teste).
    alpha : float, optional
        Nível de significância.

    Returns
    -------
    float
        Diferença crítica, em unidades de ranque médio.

    Raises
    ------
    ValueError
        Se ``n_models`` for menor que 2, ``n_folds`` menor que 1, ou ``alpha`` estiver
        fora de (0, 1).
    """
    from scipy.stats import studentized_range

    if n_models < 2:
        raise ValueError(f"São necessários ao menos dois modelos; recebido {n_models}.")
    if n_folds < 1:
        raise ValueError(f"São necessários ao menos um fold; recebido {n_folds}.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha deve estar em (0, 1); recebido {alpha}.")

    q = float(studentized_range.ppf(1.0 - alpha, n_models, np.inf)) / np.sqrt(2.0)
    return float(q * np.sqrt(n_models * (n_models + 1) / (6.0 * n_folds)))


def minimum_achievable_p(n_pairs: int, n_contrasts: int = 1, correction: str = "holm") -> float:
    """Menor valor-p corrigido que um teste de Wilcoxon pareado pode produzir.

    O teste de postos sinalizados é discreto: com ``n`` pares, a estatística assume um
    número finito de valores, e o menor valor-p bilateral é ``2 / 2**n``. Com cinco folds
    isso dá 0,0625 — já acima de 0,05 antes de qualquer correção para multiplicidade.

    Conhecer esse teto é o que separa "não houve efeito" de "o teste não podia detectar
    efeito nenhum". As duas conclusões são opostas e o valor-p sozinho não as distingue.

    Parameters
    ----------
    n_pairs : int
        Número de pares — aqui, de folds externos.
    n_contrasts : int, optional
        Quantidade de contrastes corrigidos em conjunto.
    correction : str, optional
        ``holm`` e ``bonferroni`` multiplicam o menor p pelo número de contrastes.

    Returns
    -------
    float
        Menor valor-p corrigido alcançável, limitado a 1.
    """
    if n_pairs < 1:
        return 1.0
    bruto = min(1.0, 2.0 / (2.0**n_pairs))
    if correction in {"holm", "bonferroni"}:
        return min(1.0, bruto * max(1, n_contrasts))
    return bruto


def pairwise_wilcoxon(
    scores: pd.DataFrame,
    contrasts: list[tuple[str, str]],
    *,
    metric: str = "roc_auc",
    correction: str = "holm",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Testa contrastes pareados declarados a priori, com correção para multiplicidade.

    Parameters
    ----------
    scores : pandas.DataFrame
        Linhas = folds, colunas = modelos.
    contrasts : list[tuple[str, str]]
        Pares ``(a, b)`` a comparar. Devem ser definidos antes de olhar os resultados.
    metric : str, optional
        Métrica avaliada.
    correction : str, optional
        Método de correção (``holm``, ``bonferroni``, ``fdr_bh``).
    alpha : float, optional
        Nível de significância.

    Returns
    -------
    pandas.DataFrame
        Uma linha por contraste, com estatística, p bruto, p corrigido, diferença
        mediana e decisão.
    """
    from statsmodels.stats.multitest import multipletests

    oriented = _orient(scores, metric)
    rows: list[dict[str, Any]] = []
    for a, b in contrasts:
        if a not in oriented.columns or b not in oriented.columns:
            logger.warning("Contraste ignorado: '%s' ou '%s' ausente nos escores.", a, b)
            continue
        x, y = oriented[a].to_numpy(), oriented[b].to_numpy()
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3 or np.allclose(x[mask], y[mask]):
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "statistic": np.nan,
                    "p_value": 1.0,
                    "median_difference": (
                        float(np.median(x[mask] - y[mask])) if mask.any() else np.nan
                    ),
                }
            )
            continue
        result = wilcoxon(x[mask], y[mask])
        rows.append(
            {
                "a": a,
                "b": b,
                "statistic": float(result.statistic),
                "p_value": float(result.pvalue),
                "median_difference": float(np.median(x[mask] - y[mask])),
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    reject, p_adjusted, _, _ = multipletests(
        frame["p_value"].to_numpy(), alpha=alpha, method=correction
    )
    frame["p_adjusted"] = p_adjusted
    frame["significant"] = reject
    frame["correction"] = correction

    # O teto de significância viaja junto com o resultado. Sem ele, um `significant=False`
    # sobre cinco folds é indistinguível de ausência de efeito — quando na verdade o teste
    # não tinha como rejeitar nem com o efeito maior do mundo.
    n_pairs = int(np.isfinite(oriented.to_numpy()).all(axis=1).sum())
    piso = minimum_achievable_p(n_pairs, len(frame), correction)
    frame["n_pares"] = n_pairs
    frame["p_minimo_alcancavel"] = piso
    frame["teste_tem_poder"] = piso <= alpha
    return frame


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Calcula o intervalo de confiança percentil por reamostragem.

    Com apenas cinco folds externos, o desvio-padrão amostral é uma estimativa ruim da
    incerteza. O intervalo percentil por bootstrap não assume normalidade e é o que
    aparece nas tabelas do trabalho ao lado da média.

    Parameters
    ----------
    values : numpy.ndarray
        Escores por fold.
    n_iterations : int, optional
        Reamostragens.
    confidence : float, optional
        Nível de confiança.
    seed : int, optional
        Semente do gerador.

    Returns
    -------
    tuple[float, float]
        Limites inferior e superior.
    """
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(array, size=(n_iterations, array.size), replace=True).mean(axis=1)
    lower = float(np.percentile(means, 100 * (1 - confidence) / 2))
    upper = float(np.percentile(means, 100 * (1 - (1 - confidence) / 2)))
    return lower, upper

"""Funções de plotagem (matplotlib/seaborn) reutilizáveis em notebooks/relatórios.

Todas retornam o ``Axes`` para permitir composição e salvamento pelo chamador.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes


def plot_pic50_distribution(
    df: pd.DataFrame,
    *,
    col: str = "pIC50",
    threshold: float | None = 6.0,
    ax: Axes | None = None,
) -> Axes:
    """Histograma da distribuição de pIC50 com linha de limiar opcional."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df[col], bins=40, kde=True, ax=ax, color="#2c7fb8")
    if threshold is not None:
        ax.axvline(threshold, color="crimson", linestyle="--",
                   label=f"limiar = {threshold}")
        ax.legend()
    ax.set_xlabel("pIC50")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição de pIC50")
    return ax


def plot_class_balance(
    df: pd.DataFrame,
    *,
    col: str = "active",
    ax: Axes | None = None,
) -> Axes:
    """Gráfico de barras do balanceamento de classes (ativo/inativo)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    counts = df[col].value_counts().sort_index()
    labels = ["Inativo (0)", "Ativo (1)"]
    ax.bar(labels[: len(counts)], counts.values, color=["#fc8d59", "#91cf60"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(int(v)), ha="center", va="bottom")
    ax.set_ylabel("Nº de compostos")
    ax.set_title("Balanceamento de classes")
    return ax


def plot_model_comparison(
    results: pd.DataFrame,
    *,
    metric: str,
    group_col: str = "representation",
    model_col: str = "model",
    ax: Axes | None = None,
) -> Axes:
    """Heatmap de uma métrica por (representação × algoritmo).

    Parameters
    ----------
    results : pandas.DataFrame
        Tabela longa com colunas de representação, modelo e a métrica.
    metric : str
        Nome da coluna de métrica a exibir.
    group_col, model_col : str, optional
        Nomes das colunas de agrupamento.
    ax : matplotlib.axes.Axes | None, optional
        Eixo onde desenhar.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    pivot = results.pivot(index=group_col, columns=model_col, values=metric)
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", ax=ax)
    ax.set_title(f"{metric} por representação × algoritmo")
    return ax


def plot_regression_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    ax: Axes | None = None,
) -> Axes:
    """Gráfico de paridade (observado vs. previsto) para regressão de pIC50."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, alpha=0.4, edgecolor="none", color="#2c7fb8")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set_xlabel("pIC50 observado")
    ax.set_ylabel("pIC50 previsto")
    ax.set_title("Paridade (observado vs. previsto)")
    return ax

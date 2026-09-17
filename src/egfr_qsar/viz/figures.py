"""Figuras do TCC e do artigo.

Cada função monta uma figura completa, no tamanho final de coluna, e devolve o objeto
``Figure`` para que o chamador decida onde gravar — a gravação passa sempre por
:func:`egfr_qsar.viz.style.save_figure`, que escreve o registro de proveniência junto.

A escolha do tipo de gráfico segue a pergunta, não o gosto: distribuição vira histograma
ou ECDF (nunca barra com desvio, que esconde a distribuição); relação entre contínuas com
muitos pontos vira densidade 2D (nunca dispersão com dezenas de milhares de pontos);
comparação de muitos modelos vira ponto com intervalo de confiança ordenado (nunca barra).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from egfr_qsar.viz.style import DIMENSION_COLORS, OKABE_ITO, new_figure

__all__ = [
    "curation_funnel",
    "activity_distribution",
    "chemical_space",
    "performance_dotplot",
    "split_scheme_effect",
    "critical_difference_diagram",
    "docking_vs_activity",
    "docking_distributions",
    "classic_vs_deep",
    "receptor_agreement",
    "scrambling_null",
    "incremental_gain",
    "target_predictability",
    "task_label",
    "scheme_label",
]


#: Rótulos legíveis dos alvos de predição, para eixos e legendas de figura. Os nomes
#: internos são identificadores em inglês e não devem aparecer num documento em português.
TASK_LABELS: dict[str, str] = {
    "classification": "atividade",
    "regression": "pIC50",
    "docking_1M17": "ΔG 1M17",
    "docking_1XKK": "ΔG 1XKK",
    "docking_3W2O": "ΔG 3W2O",
}

#: Rótulos dos esquemas de partição.
SCHEME_LABELS: dict[str, str] = {"random": "aleatória", "scaffold": "por esqueleto"}


def task_label(name: str) -> str:
    """Nome legível de um alvo, com recuo para o identificador quando não houver."""
    return TASK_LABELS.get(name, name.replace("docking_", "ΔG "))


def scheme_label(name: str) -> str:
    """Nome legível de um esquema de partição."""
    return SCHEME_LABELS.get(name, name)


def _thousands(value: float) -> str:
    """Formata um inteiro com ponto como separador de milhar, conforme a norma."""
    return f"{int(value):,}".replace(",", ".")


def curation_funnel(steps: pd.DataFrame, *, width: str = "onehalf") -> Figure:
    """Diagrama de fluxo da curadoria, com o ``n`` em cada etapa.

    Um fluxo de curadoria descrito só em prosa é impossível de auditar. Este diagrama
    mostra quanto sobrou e quanto saiu, etapa a etapa.

    A barra representa apenas o que **sobrevive** à etapa; o que foi removido aparece
    como anotação à direita. A versão empilhada — sobreviventes mais removidos — foi
    descartada porque, quando a remoção é pequena, os dois rótulos caem no mesmo ponto
    do eixo e se sobrepõem, que é precisamente o caso das primeiras etapas deste funil.

    Parameters
    ----------
    steps : pandas.DataFrame
        Saída de ``CurationReport.to_frame()``: colunas ``name``, ``n_in``, ``n_out``,
        ``n_removed``, ``unit``.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    frame = steps.reset_index(drop=True)
    figure, ax = new_figure(width, height_mm=max(58.0, 9.5 * len(frame) + 18.0))

    positions = np.arange(len(frame))[::-1]
    # Etapas que contam compostos (após a deduplicação) recebem cor própria: a unidade
    # do eixo muda ali, e ler as duas metades como a mesma grandeza seria um erro.
    is_compound = frame["unit"].astype(str).eq("compostos").to_numpy()
    colors = np.where(is_compound, OKABE_ITO[2], OKABE_ITO[0])

    ax.barh(positions, frame["n_out"], color=list(colors), height=0.62, zorder=3)

    limit = float(frame["n_in"].max())
    for position, row in zip(positions, frame.itertuples(), strict=True):
        label = _thousands(row.n_out)
        if row.n_removed:
            label += f"   −{_thousands(row.n_removed)}"
        ax.text(
            row.n_out + limit * 0.015,
            position,
            label,
            va="center",
            ha="left",
            fontsize=6.5,
        )

    ax.set_yticks(positions)
    ax.set_yticklabels(frame["name"], fontsize=6.5)
    ax.set_xlabel("Quantidade remanescente")
    ax.set_xlim(0, limit * 1.30)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _thousands(v)))

    from matplotlib.patches import Patch

    # A legenda vai abaixo do eixo: dentro da área de dados ela colidiria com os
    # rótulos numéricos das últimas barras, que são as mais curtas.
    figure.legend(
        handles=[
            Patch(facecolor=OKABE_ITO[0], label="registros de bioatividade"),
            Patch(facecolor=OKABE_ITO[2], label="compostos únicos"),
        ],
        loc="lower center",
        ncols=2,
        fontsize=6.5,
        bbox_to_anchor=(0.5, -0.01),
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    return figure


def activity_distribution(
    curated: pd.DataFrame, *, threshold: float = 6.0, width: str = "double"
) -> Figure:
    """Distribuição de pIC50 e composição de classes, em dois painéis.

    Parameters
    ----------
    curated : pandas.DataFrame
        Conjunto curado, com ``pIC50`` e ``active``.
    threshold : float, optional
        Limiar de atividade, marcado no histograma.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    figure, axes = new_figure(width, height_mm=60.0, ncols=2, gridspec_kw={"width_ratios": [2, 1]})

    values = curated["pIC50"].to_numpy(dtype=float)
    axes[0].hist(values, bins=60, color=OKABE_ITO[0], edgecolor="white", linewidth=0.2)
    axes[0].axvline(threshold, color=OKABE_ITO[1], linestyle="--", linewidth=1.0)
    axes[0].text(
        threshold + 0.1,
        axes[0].get_ylim()[1] * 0.92,
        f"limiar = {threshold:.1f}".replace(".", ","),
        fontsize=6.5,
        color=OKABE_ITO[1],
    )
    axes[0].set_xlabel("pIC50")
    axes[0].set_ylabel("Compostos")
    axes[0].text(-0.14, 1.03, "a", transform=axes[0].transAxes, fontweight="bold", fontsize=9)

    counts = curated["active"].value_counts().reindex([1, 0]).fillna(0)
    total = float(counts.sum())
    bars = axes[1].bar(
        ["Ativos", "Inativos"],
        counts.to_numpy(),
        color=[OKABE_ITO[2], OKABE_ITO[4]],
        width=0.6,
    )
    for bar, value in zip(bars, counts.to_numpy(), strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{int(value):,}".replace(",", ".")
            + f"\n({100 * value / total:.1f}%)".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    axes[1].set_ylabel("Compostos")
    axes[1].set_ylim(0, counts.max() * 1.25)
    axes[1].text(-0.28, 1.03, "b", transform=axes[1].transAxes, fontweight="bold", fontsize=9)

    figure.tight_layout()
    return figure


def chemical_space(
    coordinates: np.ndarray,
    labels: np.ndarray,
    *,
    explained_variance: tuple[float, float] | None = None,
    method: str = "PCA",
    width: str = "single",
) -> Figure:
    """Projeção 2D do espaço químico, colorida por classe de atividade.

    Com milhares de pontos, a dispersão comum vira uma mancha. Aqui a camada de dados é
    rasterizada — o arquivo fica pequeno — e a densidade é lida pela transparência.

    Parameters
    ----------
    coordinates : numpy.ndarray
        Matriz ``(n, 2)`` da projeção.
    labels : numpy.ndarray
        Rótulo binário de atividade por composto.
    explained_variance : tuple[float, float] | None, optional
        Fração da variância explicada por cada componente, quando aplicável.
    method : str, optional
        Nome do método, usado nos rótulos dos eixos.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    figure, ax = new_figure(width, height_mm=75.0)
    labels = np.asarray(labels)

    for value, color, name in ((0, OKABE_ITO[4], "Inativo"), (1, OKABE_ITO[0], "Ativo")):
        mask = labels == value
        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=2.0,
            c=color,
            alpha=0.35,
            linewidths=0,
            label=f"{name} (n = {int(mask.sum()):,})".replace(",", "."),
            rasterized=True,  # só a camada de dados; eixos e texto seguem vetoriais
        )

    if explained_variance:
        ax.set_xlabel(f"{method} 1 ({100 * explained_variance[0]:.1f}%)".replace(".", ","))
        ax.set_ylabel(f"{method} 2 ({100 * explained_variance[1]:.1f}%)".replace(".", ","))
    else:
        ax.set_xlabel(f"{method} 1")
        ax.set_ylabel(f"{method} 2")
    ax.legend(loc="best", markerscale=3, fontsize=6.5)
    figure.tight_layout()
    return figure


def performance_dotplot(
    summary: pd.DataFrame,
    *,
    label_column: str = "representation",
    color_column: str | None = "dimensionality",
    metric_label: str = "AUC-ROC",
    reference: float | None = None,
    width: str = "single",
    top_n: int | None = None,
) -> Figure:
    """Desempenho por ponto com intervalo de confiança, ordenado do melhor ao pior.

    Substitui o gráfico de barras: barra com barra de erro sugere que a origem do eixo é
    significativa, o que não é o caso de uma AUC, e desperdiça tinta.

    Parameters
    ----------
    summary : pandas.DataFrame
        Colunas ``mean``, ``ci_lower``, ``ci_upper``, além de ``label_column`` e
        ``color_column``.
    label_column : str, optional
        Coluna que rotula cada linha.
    color_column : str | None, optional
        Coluna que define a cor (por dimensionalidade, por padrão).
    metric_label : str, optional
        Rótulo do eixo x.
    reference : float | None, optional
        Linha vertical de referência (por exemplo, o acaso em 0,5).
    width : str, optional
        Largura de coluna.
    top_n : int | None, optional
        Restringe às ``top_n`` melhores linhas.

    Returns
    -------
    matplotlib.figure.Figure
    """
    frame = summary.sort_values("mean", ascending=True).reset_index(drop=True)
    if top_n:
        frame = frame.tail(top_n).reset_index(drop=True)

    height = max(55.0, 5.0 * len(frame) + 20.0)
    figure, ax = new_figure(width, height_mm=height)

    positions = np.arange(len(frame))
    colors = (
        [DIMENSION_COLORS.get(str(v), OKABE_ITO[0]) for v in frame[color_column]]
        if color_column and color_column in frame
        else [OKABE_ITO[0]] * len(frame)
    )

    ax.hlines(
        positions,
        frame["ci_lower"],
        frame["ci_upper"],
        color=colors,
        linewidth=1.4,
        alpha=0.75,
        zorder=2,
    )
    ax.scatter(
        frame["mean"], positions, c=colors, s=14, zorder=3, edgecolors="white", linewidths=0.4
    )

    if reference is not None:
        ax.axvline(reference, color="#888888", linestyle=":", linewidth=0.8, zorder=1)

    ax.set_yticks(positions)
    ax.set_yticklabels(frame[label_column], fontsize=6.5)
    ax.set_xlabel(f"{metric_label} (média entre folds, IC 95%)")
    ax.set_ylim(-0.8, len(frame) - 0.2)

    if color_column and color_column in frame:
        from matplotlib.lines import Line2D

        present = [d for d in DIMENSION_COLORS if d in set(frame[color_column].astype(str))]
        ax.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    linestyle="",
                    color=DIMENSION_COLORS[d],
                    label=d,
                    markersize=4,
                )
                for d in present
            ],
            # A legenda vai **fora** dos eixos. Em `lower right` ela caía exatamente sobre
            # as duas últimas combinações — os pontos ficam todos no canto direito, que é
            # onde o desempenho é alto —, e o marcador de uma delas desaparecia atrás do
            # símbolo da legenda. Um ponto de dado coberto pela legenda é dado perdido, e
            # nenhum gate sobre tabelas veria isso.
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            frameon=False,
            fontsize=6,
            title="Dimensão",
            title_fontsize=6,
        )
    figure.tight_layout()
    return figure


def split_scheme_effect(
    paired: pd.DataFrame,
    *,
    metric_label: str = "AUC-ROC",
    width: str = "single",
) -> Figure:
    """Desempenho na partição aleatória contra a partição por esqueleto.

    Cada ponto é uma combinação representação × algoritmo. A distância até a diagonal é
    o custo de generalizar para quimiotipos novos — que é um resultado do trabalho, não
    um detalhe metodológico.

    Uma referência trivial tem desempenho idêntico nos dois esquemas por construção — ela
    não olha a molécula. Esses pontos entram marcados como anel vazado, e a queda mediana
    anotada é calculada **sem** eles: incluí-los mediria o controle, não o efeito.

    Parameters
    ----------
    paired : pandas.DataFrame
        Colunas ``random``, ``scaffold`` e, opcionalmente, ``dimensionality`` e
        ``referencia_trivial``.
    metric_label : str, optional
        Nome da métrica.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    figure, ax = new_figure(width, height_mm=80.0)

    trivial = (
        paired["referencia_trivial"].to_numpy(dtype=bool)
        if "referencia_trivial" in paired
        else np.zeros(len(paired), dtype=bool)
    )
    colors = np.array(
        [DIMENSION_COLORS.get(str(v), OKABE_ITO[0]) for v in paired["dimensionality"]]
        if "dimensionality" in paired
        else [OKABE_ITO[0]] * len(paired)
    )
    for mask, marker, face, label in (
        (~trivial, "o", None, "modelo avaliado"),
        (trivial, "o", "none", "referência trivial"),
    ):
        if not mask.any():
            continue
        ax.scatter(
            paired["random"].to_numpy()[mask],
            paired["scaffold"].to_numpy()[mask],
            c=None if face == "none" else colors[mask],
            facecolors=face,
            edgecolors=colors[mask] if face == "none" else "white",
            marker=marker,
            s=14,
            alpha=0.85,
            linewidths=0.6 if face == "none" else 0.3,
            zorder=3,
            label=label,
        )

    low = float(min(paired["random"].min(), paired["scaffold"].min()))
    high = float(max(paired["random"].max(), paired["scaffold"].max()))
    # Quando todos os pontos coincidem, o intervalo colapsa e o matplotlib passa a
    # rotular os eixos em notação de deslocamento (``1e-11+5e-1``), o que transforma
    # ruído de ponto flutuante em conteúdo aparente. Um piso de amplitude evita isso.
    span = max(high - low, 0.05)
    center = 0.5 * (low + high)
    low, high = center - 0.5 * span, center + 0.5 * span
    margin = 0.04 * span
    ax.plot(
        [low - margin, high + margin],
        [low - margin, high + margin],
        color="#888888",
        linestyle="--",
        linewidth=0.8,
        zorder=1,
    )

    measured = paired[~trivial] if (~trivial).any() else paired
    delta = (measured["scaffold"] - measured["random"]).median()
    nota = f"queda mediana: {abs(delta):.3f}".replace(".", ",")
    if (~trivial).any() and trivial.any():
        nota += f"\n(sobre {int((~trivial).sum())} pares não triviais)"
    ax.text(0.04, 0.94, nota, transform=ax.transAxes, fontsize=6.5, va="top")
    ax.set_xlabel(f"{metric_label} — partição aleatória")
    ax.set_ylabel(f"{metric_label} — partição por esqueleto")
    ax.set_xlim(low - margin, high + margin)
    ax.set_ylim(low - margin, high + margin)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_aspect("equal")
    if trivial.any() and (~trivial).any():
        ax.legend(loc="lower right", fontsize=6, frameon=False)
    figure.tight_layout()
    return figure


def critical_difference_diagram(
    ranks: pd.Series,
    critical_distance: float,
    *,
    width: str = "double",
    top_n: int | None = 15,
) -> Figure:
    """Diagrama de diferença crítica do pós-hoc de Nemenyi.

    Modelos ligados por uma barra horizontal **não** são distinguíveis ao nível de
    significância adotado. É o que impede a leitura ingênua de que o primeiro colocado é
    melhor que o segundo quando a diferença de ranque é menor que a incerteza.

    Parameters
    ----------
    ranks : pandas.Series
        Ranque médio por modelo, do melhor (menor) ao pior.
    critical_distance : float
        Diferença crítica calculada.
    width : str, optional
        Largura de coluna.
    top_n : int | None, optional
        Mostra apenas os ``top_n`` melhores, para o diagrama continuar legível.

    Returns
    -------
    matplotlib.figure.Figure
    """
    series = ranks.sort_values()
    if top_n:
        series = series.head(top_n)

    figure, ax = new_figure(width, height_mm=max(55.0, 5.5 * len(series) + 26.0))

    lowest = float(series.iloc[0])
    positions = np.arange(len(series))[::-1]  # melhor no topo

    # A faixa sombreada marca o intervalo de uma diferença crítica a partir do melhor
    # ranque: tudo o que cai dentro dela é indistinguível do primeiro colocado ao nível
    # de significância adotado, e é essa a leitura correta do pódio.
    ax.axvspan(lowest, lowest + critical_distance, color=OKABE_ITO[1], alpha=0.12, zorder=1)
    ax.axvline(
        lowest + critical_distance, color=OKABE_ITO[1], linestyle="--", linewidth=0.8, zorder=2
    )

    inside = series.to_numpy() <= lowest + critical_distance
    ax.scatter(
        series.to_numpy(),
        positions,
        s=16,
        c=[OKABE_ITO[0] if flag else "#999999" for flag in inside],
        zorder=3,
        edgecolors="white",
        linewidths=0.4,
    )
    ax.hlines(positions, lowest, series.to_numpy(), color="#CCCCCC", linewidth=0.6, zorder=2)

    # Os nomes vão no eixo y. Colocá-los como texto ao lado de cada ponto faria a
    # caixa da figura crescer com o comprimento do rótulo — com `bbox_inches='tight'`
    # isso já produziu uma figura de dimensão absurda.
    ax.set_yticks(positions)
    ax.set_yticklabels(series.index, fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Ranque médio entre folds (menor é melhor)")
    ax.set_ylim(-0.8, len(series) - 0.2)
    ax.text(
        lowest + critical_distance / 2,
        len(series) - 0.45,
        f"DC = {critical_distance:.2f}".replace(".", ","),
        ha="center",
        va="center",
        fontsize=6.5,
        color=OKABE_ITO[1],
    )
    figure.tight_layout()
    return figure


def docking_vs_activity(
    frame: pd.DataFrame,
    receptors: list[str],
    *,
    activity_column: str = "pIC50",
    width: str = "double",
) -> Figure:
    """Energia de docking contra potência experimental, um painel por receptor.

    Com milhares de compostos a dispersão vira mancha; aqui a densidade é lida por
    hexbin em escala logarítmica de contagem. A correlação de Spearman aparece em cada
    painel, porque é ela — e não o R² — que diz se a ordem é preservada.

    Parameters
    ----------
    frame : pandas.DataFrame
        Uma linha por composto, com ``activity_column`` e uma coluna ``dG_<receptor>``.
    receptors : list[str]
        Identificadores dos receptores.
    activity_column : str, optional
        Coluna de potência experimental.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from scipy.stats import spearmanr

    figure, axes = new_figure(width, height_mm=62.0, ncols=len(receptors), sharey=True)
    axes = np.atleast_1d(axes)

    for index, (ax, receptor) in enumerate(zip(axes, receptors, strict=True)):
        column = f"dG_{receptor}"
        subset = frame[[column, activity_column]].dropna()
        if subset.empty:
            ax.set_visible(False)
            continue

        mesh = ax.hexbin(
            subset[column],
            subset[activity_column],
            gridsize=32,
            bins="log",
            cmap="viridis",
            linewidths=0,
            mincnt=1,
        )
        rho = spearmanr(subset[column], subset[activity_column]).statistic
        ax.text(
            0.04,
            0.95,
            f"ρ = {rho:.3f}".replace(".", ",") + f"\nn = {len(subset):,}".replace(",", "."),
            transform=ax.transAxes,
            va="top",
            fontsize=6.5,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.5},
        )
        ax.set_title(receptor, fontsize=8)
        ax.set_xlabel("ΔG de docking (kcal mol⁻¹)")
        if index == 0:
            ax.set_ylabel("pIC50 experimental")
        ax.text(-0.02, 1.10, "abcdef"[index], transform=ax.transAxes, fontweight="bold", fontsize=9)

    figure.colorbar(mesh, ax=axes, label="Compostos", fraction=0.025, pad=0.02)
    return figure


def docking_distributions(
    long: pd.DataFrame, *, width: str = "single", value_column: str = "docking_energy"
) -> Figure:
    """Distribuição de ΔG por receptor, com violino e boxplot interno.

    Parameters
    ----------
    long : pandas.DataFrame
        Colunas ``receptor_id`` e ``value_column``.
    width : str, optional
        Largura de coluna.
    value_column : str, optional
        Coluna do escore.

    Returns
    -------
    matplotlib.figure.Figure
    """
    figure, ax = new_figure(width, height_mm=62.0)
    receptors = sorted(long["receptor_id"].unique())
    data = [long.loc[long["receptor_id"] == r, value_column].dropna().to_numpy() for r in receptors]

    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for index, body in enumerate(parts["bodies"]):
        body.set_facecolor(OKABE_ITO[index % len(OKABE_ITO)])
        body.set_alpha(0.45)
        body.set_linewidth(0)
    ax.boxplot(
        data,
        widths=0.12,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.0},
        boxprops={"linewidth": 0.6},
        whiskerprops={"linewidth": 0.6},
        capprops={"linewidth": 0.6},
    )

    ax.set_xticks(range(1, len(receptors) + 1))
    ax.set_xticklabels(receptors)
    ax.set_ylabel("ΔG de docking (kcal mol⁻¹)")
    ax.set_xlabel("Receptor")
    for index, values in enumerate(data, start=1):
        ax.text(
            index,
            ax.get_ylim()[1],
            f"n = {len(values):,}".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=6,
        )
    figure.tight_layout()
    return figure


def receptor_agreement(pairs: pd.DataFrame, *, width: str = "single") -> Figure:
    """Concordância entre os receptores sobre a ordenação dos ligantes.

    O trabalho avalia três alvos de energia, um por conformação do receptor, e reporta os
    três como resultados separados. Separados eles são; **independentes** é outra coisa, e
    sem esta medida o leitor não tem como saber qual das duas. Se os três ordenassem os
    ligantes da mesma forma, um só bastaria e os três R² seriam a mesma informação dita
    três vezes.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Colunas ``receptor_a``, ``receptor_b`` e ``spearman``.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    figure, ax = new_figure(width, height_mm=58.0)
    rotulos = [
        f"{a}\n{b}" for a, b in zip(pairs["receptor_a"], pairs["receptor_b"], strict=True)
    ]
    valores = pairs["spearman"].to_numpy(dtype=float)
    barras = ax.bar(rotulos, valores, color=OKABE_ITO[2], width=0.6)
    ax.bar_label(barras, fmt="%.3f", padding=2, fontsize=7)
    # A escala começa em zero: uma barra cortada exageraria visualmente a diferença entre
    # correlações que são todas altas.
    ax.set_ylim(0.0, 1.0)
    ax.axhline(1.0, color="grey", linestyle=":", linewidth=0.8)
    ax.set_ylabel("ρ de Spearman entre ΔG")
    ax.set_xlabel("Par de receptores")
    figure.tight_layout()
    return figure


def classic_vs_deep(
    summary: pd.DataFrame,
    *,
    metric_label: str = "AUC-ROC",
    width: str = "single",
) -> Figure:
    """Melhor desempenho por família de modelo e por dimensionalidade.

    Parameters
    ----------
    summary : pandas.DataFrame
        Colunas ``family``, ``dimensionality``, ``mean``.
    metric_label : str, optional
        Nome da métrica.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    figure, ax = new_figure(width, height_mm=62.0)
    pivot = (
        summary.groupby(["dimensionality", "family"])["mean"].max().unstack("family").fillna(np.nan)
    )
    order = [d for d in ("1D", "2D", "3D", "FP") if d in pivot.index]
    pivot = pivot.reindex(order)

    families = list(pivot.columns)
    positions = np.arange(len(pivot))
    bar_width = 0.8 / max(len(families), 1)

    for index, family in enumerate(families):
        ax.bar(
            positions + index * bar_width - 0.4 + bar_width / 2,
            pivot[family].to_numpy(),
            width=bar_width * 0.92,
            label={"classica": "Clássico", "deep_learning": "Profundo"}.get(
                str(family), str(family)
            ),
            color=OKABE_ITO[index],
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(pivot.index)
    ax.set_xlabel("Dimensionalidade da representação")
    ax.set_ylabel(f"Melhor {metric_label}")
    valid = pivot.to_numpy()[np.isfinite(pivot.to_numpy())]
    if valid.size:
        ax.set_ylim(max(0.0, float(valid.min()) - 0.06), min(1.0, float(valid.max()) + 0.03))
    ax.legend(fontsize=6.5)
    figure.tight_layout()
    return figure


def annotate_panel(ax: Any, letter: str) -> None:  # noqa: ANN401
    """Rotula um painel com a letra em negrito, fora da área de dados."""
    ax.text(-0.12, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=9)


def scrambling_null(frame: pd.DataFrame, *, width: str = "double") -> Figure:
    """Escore observado contra a distribuição nula de rótulos embaralhados.

    Esta é a figura da inferência que restou. Com o pós-hoc de Nemenyi inerte — a
    diferença crítica excede a amplitude de ranques — e os contrastes a priori sem poder
    para rejeitar com cinco folds, o teste de permutação é o único controle do
    delineamento que separa sinal de artefato.

    A leitura é direta: a barra é o intervalo de ±3 desvios em torno da média permutada, e
    o losango é o observado. Distância entre os dois é o sinal.

    Parameters
    ----------
    frame : pandas.DataFrame
        Saída de ``controle_yscrambling.csv``.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    dados = frame.copy()
    dados["rotulo"] = dados.apply(
        lambda r: f"{task_label(r['task'])} · {scheme_label(r['scheme'])}", axis=1
    )
    dados = dados.iloc[::-1].reset_index(drop=True)
    figure, ax = new_figure(width, height_mm=max(70.0, 8.0 * len(dados) + 24.0))

    posicoes = np.arange(len(dados))
    media = dados["escore_permutado_medio"].to_numpy(dtype=float)
    desvio = dados["escore_permutado_desvio"].to_numpy(dtype=float)
    observado = dados["escore_observado"].to_numpy(dtype=float)

    ax.barh(
        posicoes,
        width=6 * desvio,
        left=media - 3 * desvio,
        height=0.34,
        color=OKABE_ITO[4],
        alpha=0.75,
        label="nulo sob permutação (±3 desvios)",
        zorder=2,
    )
    ax.scatter(
        observado, posicoes, marker="D", s=34, color=OKABE_ITO[0], zorder=3, label="observado"
    )
    ax.set_yticks(posicoes)
    ax.set_yticklabels(dados["rotulo"], fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0.0, color="#999999", linewidth=0.7, linestyle=":", zorder=1)
    ax.set_xlabel("Escore (AUC-ROC em classificação; R² em regressão)")
    # Canto superior esquerdo: as barras do nulo em classificação começam perto de 0,5 e
    # os observados ficam à direita, de modo que só ali a legenda não cobre dado.
    ax.legend(loc="upper left", fontsize=6, frameon=False)
    figure.tight_layout()
    return figure


def incremental_gain(frame: pd.DataFrame, *, width: str = "double") -> Figure:
    """Ganho de acrescentar a energia de ancoragem, contra o seu controle embaralhado.

    Responde à segunda metade da quarta pergunta de pesquisa. Cada ponto é uma combinação
    representação × algoritmo; o eixo horizontal traz o ganho real e o vertical, o ganho
    obtido com as mesmas colunas embaralhadas entre compostos.

    Pontos sobre a diagonal significam que o ganho não depende da correspondência entre
    composto e energia — ou seja, não é informação, é grau de liberdade.

    Parameters
    ----------
    frame : pandas.DataFrame
        Colunas ``ganho``, ``ganho_emb`` e ``esquema``.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    figure, ax = new_figure(width, height_mm=78.0)
    for esquema, cor, marcador in (("random", OKABE_ITO[0], "o"), ("scaffold", OKABE_ITO[2], "^")):
        sub = frame[frame["esquema"] == esquema]
        if sub.empty:
            continue
        ax.scatter(
            sub["ganho"],
            sub["ganho_emb"],
            s=22,
            c=cor,
            marker=marcador,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.3,
            label=f"partição {scheme_label(esquema)}",
            zorder=3,
        )
    limite = float(np.nanmax(np.abs(frame[["ganho", "ganho_emb"]].to_numpy()))) * 1.15
    limite = max(limite, 0.01)
    ax.plot([-limite, limite], [-limite, limite], "--", color="#888888", linewidth=0.8, zorder=1)
    ax.axhline(0.0, color="#cccccc", linewidth=0.6, zorder=1)
    ax.axvline(0.0, color="#cccccc", linewidth=0.6, zorder=1)
    ax.set_xlim(-limite, limite)
    ax.set_ylim(-limite, limite)
    ax.set_xlabel("Ganho em R² ao acrescentar ΔG")
    ax.set_ylabel("Ganho com ΔG embaralhado")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=6, frameon=False)
    figure.tight_layout()
    return figure


def target_predictability(summary: pd.DataFrame, *, width: str = "double") -> Figure:
    """Predizibilidade comparada dos alvos, sob os dois esquemas de partição.

    Põe lado a lado o que o trabalho mede em cinco alvos: a energia de ancoragem, que é
    determinística, e a potência experimental, que carrega ruído de ensaio. A diferença
    entre as duas alturas é uma estimativa do teto que o ruído de rótulo impõe.

    Parameters
    ----------
    summary : pandas.DataFrame
        Resumo consolidado; usa-se a melhor combinação de cada alvo e esquema.
    width : str, optional
        Largura de coluna.

    Returns
    -------
    matplotlib.figure.Figure
    """
    melhores = (
        summary[summary["metric"] == "r2"]
        .sort_values("mean", ascending=False)
        .groupby(["task", "scheme"], as_index=False)
        .first()
    )
    alvos = sorted(melhores["task"].unique())
    figure, ax = new_figure(width, height_mm=72.0)
    largura = 0.36
    posicoes = np.arange(len(alvos))
    for deslocamento, esquema, cor in (
        (-largura / 2, "random", OKABE_ITO[0]),
        (largura / 2, "scaffold", OKABE_ITO[2]),
    ):
        valores = [
            float(melhores[(melhores["task"] == a) & (melhores["scheme"] == esquema)]["mean"].max())
            if not melhores[(melhores["task"] == a) & (melhores["scheme"] == esquema)].empty
            else np.nan
            for a in alvos
        ]
        barras = ax.bar(
            posicoes + deslocamento,
            valores,
            width=largura,
            color=cor,
            label=f"partição {scheme_label(esquema)}",
            zorder=3,
        )
        for barra, valor in zip(barras, valores, strict=True):
            if np.isfinite(valor):
                ax.text(
                    barra.get_x() + barra.get_width() / 2,
                    valor + 0.012,
                    f"{valor:.3f}".replace(".", ","),
                    ha="center",
                    fontsize=6,
                )
    ax.set_xticks(posicoes)
    ax.set_xticklabels([task_label(a) for a in alvos], fontsize=7)
    ax.set_ylabel("R² da melhor combinação")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", fontsize=6, frameon=False)
    figure.tight_layout()
    return figure

"""Visualizações exploratórias dos notebooks, separadas das figuras publicadas.

A separação entre este módulo e :mod:`egfr_qsar.viz.figures` é deliberada e não é de
estilo, é de destino:

``figures``
    Figuras que entram no TCC, no artigo e na apresentação. Matplotlib apenas, largura de
    coluna de periódico, paleta Okabe–Ito, saída em PDF e PNG com registro de proveniência
    ao lado. São poucas, são revisadas e cada número nelas é auditável.

``explore`` (este módulo)
    Vistas de análise, para ler no notebook. Podem ser interativas — o Plotly serve
    exatamente para isso —, podem ser densas, podem mostrar o conjunto inteiro em vez do
    recorte que cabe numa página. **Nenhuma delas entra num documento**, porque um gráfico
    interativo não existe dentro de um ``.docx``: sobraria uma imagem estática pior do que
    a que o módulo de figuras já produz.

A regra prática que decorre disso: quando uma vista exploratória revela algo que merece ser
publicado, ela **não** é exportada daqui — a figura correspondente é escrita em ``figures``,
com proveniência. Foi assim que a distribuição de potência e o espaço químico entraram no
documento.

Todas as funções recebem dados já carregados e devolvem o objeto de figura, sem gravar
nada. Quem decide o que fazer com a figura é o notebook.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.viz.style import DIMENSION_COLORS, OKABE_ITO

__all__ = [
    "apply_notebook_style",
    "chemical_space_interactive",
    "energy_vs_potency",
    "fingerprint_bit_frequency",
    "fold_variability",
    "neighbourhood_agreement",
    "performance_heatmap",
    "potency_landscape",
    "property_correlation",
    "property_panel",
    "rank_stability",
    "receptor_agreement",
    "representation_profile",
    "scaffold_pareto",
    "scheme_scatter_interactive",
    "screening_landscape",
    "show_interactive",
]

#: Paleta sequencial para mapas de calor. Diverge do Okabe–Ito de propósito: aquele é
#: qualitativo, e usá-lo para codificar grandeza contínua sugere categorias onde não há.
_SEQUENTIAL = "viridis"

#: Paleta divergente, para grandezas com zero significativo (ganhos, diferenças).
_DIVERGING = "RdBu_r"


def apply_notebook_style() -> None:
    """Aplica a identidade visual do projeto ao seaborn e ao matplotlib do notebook.

    O notebook herda a paleta e a tipografia das figuras publicadas para que o leitor não
    troque de código de cor ao passar da análise para o documento. O que muda é o tamanho:
    uma figura de notebook é vista numa tela, não numa coluna de 85 mm.
    """
    import matplotlib as mpl
    import seaborn as sns

    sns.set_theme(
        style="whitegrid",
        context="notebook",
        palette=list(OKABE_ITO),
        rc={
            "figure.figsize": (9.5, 5.5),
            "figure.dpi": 110,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
        },
    )
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=list(OKABE_ITO))


def show_interactive(figure: Any, *, width: int = 1000, height: int = 560) -> None:  # noqa: ANN401
    """Exibe uma figura do Plotly **e** uma versão estática dela.

    As duas, e não uma. A figura interativa chega ao notebook como um tipo MIME próprio do
    Plotly, que o JupyterLab, o VS Code e o nbviewer renderizam — e que o visualizador
    estático do GitHub, a exportação para HTML simples e qualquer leitor que não conheça
    esse tipo ignoram em silêncio. Quem abrir o notebook nesses ambientes veria uma célula
    executada e vazia, o que é pior do que uma figura feia: parece que a análise não
    produziu nada.

    O PNG é o piso garantido de visibilidade; o interativo é o que se usa para investigar.

    Parameters
    ----------
    figure : Any
        Figura do Plotly.
    width, height : int, optional
        Dimensões do PNG de recuo, em pixels.
    """
    from IPython.display import Image, display

    display(figure)
    try:
        display(Image(figure.to_image(format="png", width=width, height=height, scale=2)))
    except Exception as falha:  # noqa: BLE001 — a exportação estática é opcional
        # Sem o kaleido instalado não há PNG; o interativo continua valendo, e o aviso
        # explica por que a célula tem só um resultado.
        print(f"(sem versão estática: {type(falha).__name__} — instale o kaleido)")


# -- distribuição e espaço químico ----------------------------------------------------


def potency_landscape(curated: pd.DataFrame, *, threshold: float = 6.0) -> Any:  # noqa: ANN401
    """Painel da distribuição de potência, por variante de EGFR e por concordância.

    Três vistas da mesma coluna, porque três perguntas diferentes são feitas a ela: como a
    potência se distribui, se o limiar de binarização cai num vale ou no meio da massa, e
    se as variantes do alvo ocupam faixas distintas — que é a primeira limitação declarada
    do trabalho e merece ser vista, não só afirmada.

    Parameters
    ----------
    curated : pandas.DataFrame
        Conjunto curado, com ``pIC50``, ``active`` e ``egfr_variant_dominant``.
    threshold : float, optional
        Limiar de binarização da atividade.

    Returns
    -------
    matplotlib.figure.Figure
        Painel com três eixos.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    sns.histplot(curated["pIC50"], bins=45, kde=True, ax=axes[0], color=OKABE_ITO[0])
    axes[0].axvline(threshold, color=OKABE_ITO[1], linestyle="--", linewidth=1.6)
    axes[0].text(
        threshold + 0.08,
        axes[0].get_ylim()[1] * 0.92,
        f"limiar = {threshold}",
        color=OKABE_ITO[1],
        fontsize=9,
    )
    axes[0].set_title("Distribuição de potência")
    axes[0].set_xlabel("pIC50")
    axes[0].set_ylabel("Compostos")

    proporcao = curated["active"].mean()
    axes[1].bar(
        ["Inativo", "Ativo"],
        [(1 - proporcao) * len(curated), proporcao * len(curated)],
        color=[OKABE_ITO[1], OKABE_ITO[2]],
    )
    for posicao, valor in enumerate([(1 - proporcao), proporcao]):
        axes[1].text(
            posicao,
            valor * len(curated),
            f"{valor:.1%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[1].set_title("Balanceamento de classes")
    axes[1].set_ylabel("Compostos")

    if "egfr_variant_dominant" in curated:
        frequentes = curated["egfr_variant_dominant"].value_counts().head(4).index
        recorte = curated[curated["egfr_variant_dominant"].isin(frequentes)]
        sns.boxplot(
            data=recorte,
            x="egfr_variant_dominant",
            y="pIC50",
            ax=axes[2],
            palette=list(OKABE_ITO[:4]),
            hue="egfr_variant_dominant",
            legend=False,
        )
        axes[2].set_title("Potência por variante do alvo")
        axes[2].set_xlabel("")
        axes[2].tick_params(axis="x", rotation=20)
    figure.tight_layout()
    return figure


#: Propriedades procuradas por padrão nos painéis, na ordem em que fazem sentido ler.
_PROPRIEDADES_PADRAO = ("mw", "logp", "tpsa", "qed")


def _resolver_propriedades(frame: pd.DataFrame, columns: list[str] | None) -> list[str]:
    """Casa nomes de propriedade com as colunas da tabela, tolerando o prefixo do bloco.

    O bloco ADMET grava ``ADMET_LogP``, ``ADMET_TPSA`` e assim por diante. Procurar por
    ``logp`` literal encontrava só o ``mw`` que vem do conjunto curado, e o painel saía com
    um quadro em vez de quatro — sem erro, o que é pior: um painel incompleto parece um
    painel.
    """
    pedidas = list(columns or _PROPRIEDADES_PADRAO)
    por_minuscula = {str(c).lower(): str(c) for c in frame.columns}
    resolvidas: list[str] = []
    for nome in pedidas:
        chave = nome.lower()
        candidata = por_minuscula.get(chave) or por_minuscula.get(f"admet_{chave}")
        if candidata is None:
            # Última tentativa: qualquer coluna que termine no nome pedido.
            sufixo = [v for k, v in por_minuscula.items() if k.endswith(f"_{chave}")]
            candidata = sufixo[0] if sufixo else None
        if candidata is not None and candidata not in resolvidas:
            resolvidas.append(candidata)
    return resolvidas


def property_panel(frame: pd.DataFrame, columns: list[str] | None = None) -> Any:  # noqa: ANN401
    """Distribuição das propriedades físico-químicas, separadas por classe de atividade.

    A pergunta que o painel responde é se a classe de atividade já está codificada numa
    propriedade simples. Se estivesse, boa parte do desempenho dos modelos seria efeito de
    tamanho, e não reconhecimento molecular — que é a razão de o trabalho reportar a
    correlação entre tamanho e potência como controle.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    disponiveis = _resolver_propriedades(frame, columns)
    if not disponiveis:
        raise ValueError("Nenhuma das propriedades pedidas existe na tabela.")
    figure, axes = plt.subplots(1, len(disponiveis), figsize=(4.0 * len(disponiveis), 4.2))
    axes = np.atleast_1d(axes)
    for eixo, coluna in zip(axes, disponiveis, strict=True):
        if "active" in frame:
            for valor, cor, rotulo in ((0, OKABE_ITO[1], "Inativo"), (1, OKABE_ITO[2], "Ativo")):
                sns.kdeplot(
                    frame.loc[frame["active"] == valor, coluna],
                    ax=eixo,
                    color=cor,
                    fill=True,
                    alpha=0.35,
                    label=rotulo,
                )
            eixo.legend(fontsize=8, frameon=False)
        else:
            sns.kdeplot(frame[coluna], ax=eixo, color=OKABE_ITO[0], fill=True, alpha=0.4)
        eixo.set_title(coluna.upper())
        eixo.set_xlabel("")
    figure.tight_layout()
    return figure


def property_correlation(
    frame: pd.DataFrame, columns: list[str] | None = None
) -> Any:  # noqa: ANN401
    """Matriz de correlação agrupada por similaridade, entre propriedades contínuas.

    O agrupamento importa mais do que a matriz: descritores contínuos são fortemente
    redundantes, e ver os blocos explica por que a limpeza por correlação remove tanta
    coluna — e por que a atribuição de Shapley deve ser lida por família de descritor, não
    por posição individual.
    """
    import seaborn as sns

    numericas = frame.select_dtypes("number")
    if columns:
        numericas = numericas[[c for c in columns if c in numericas]]
    numericas = numericas.loc[:, numericas.std() > 0]
    if numericas.shape[1] < 2:
        raise ValueError("São necessárias ao menos duas colunas com variância.")
    grade = sns.clustermap(
        numericas.corr(method="spearman"),
        cmap=_DIVERGING,
        center=0,
        vmin=-1,
        vmax=1,
        figsize=(min(0.45 * numericas.shape[1] + 3, 14),) * 2,
        cbar_pos=(0.02, 0.83, 0.03, 0.15),
        linewidths=0.2,
    )
    grade.figure.suptitle("Correlação de Spearman entre propriedades", y=1.01, fontsize=13)
    return grade.figure


def scaffold_pareto(
    curated: pd.DataFrame, *, column: str = "murcko_scaffold"
) -> Any:  # noqa: ANN401
    """Curva de cobertura acumulada por esqueleto, ordenada do mais frequente ao menos.

    É a evidência quantitativa da premissa central do trabalho: se poucos esqueletos
    cobrem grande parte do conjunto, a partição aleatória mede interpolação dentro de série.
    A curva diz **quanto** poucos, em vez de deixar a afirmação qualitativa.
    """
    import matplotlib.pyplot as plt

    contagem = curated[column].value_counts()
    acumulado = contagem.cumsum() / contagem.sum()
    figure, (esquerda, direita) = plt.subplots(1, 2, figsize=(13, 4.6))

    esquerda.bar(range(1, 31), contagem.head(30).to_numpy(), color=OKABE_ITO[0])
    esquerda.set_title("Os 30 esqueletos mais frequentes")
    esquerda.set_xlabel("Posição do esqueleto")
    esquerda.set_ylabel("Compostos")

    direita.plot(range(1, len(acumulado) + 1), acumulado.to_numpy(), color=OKABE_ITO[3], lw=2)
    for fracao, cor in ((0.5, OKABE_ITO[1]), (0.8, OKABE_ITO[4])):
        posicao = int((acumulado < fracao).sum()) + 1
        direita.axhline(fracao, color=cor, linestyle=":", lw=1.2)
        direita.axvline(posicao, color=cor, linestyle=":", lw=1.2)
        direita.text(
            posicao,
            fracao - 0.06,
            f"{fracao:.0%} em {posicao} esqueletos",
            color=cor,
            fontsize=9,
        )
    direita.set_xscale("log")
    direita.set_title("Cobertura acumulada")
    direita.set_xlabel("Esqueletos (ordenados, escala log)")
    direita.set_ylabel("Fração acumulada de compostos")
    figure.tight_layout()
    return figure


def chemical_space_interactive(
    coordinates: np.ndarray,
    curated: pd.DataFrame,
    *,
    method: str = "PCA",
    color: str = "pIC50",
) -> Any:  # noqa: ANN401
    """Espaço químico interativo, com identificação do composto no cursor.

    A versão estática desta vista está no documento. Aqui o ponto tem identidade: passar o
    cursor mostra o composto, a potência e o esqueleto, que é o que permite investigar um
    agrupamento em vez de apenas constatá-lo.
    """
    import plotly.express as px

    dados = pd.DataFrame(
        {
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
            "pIC50": curated["pIC50"].to_numpy(),
            "atividade": np.where(curated["active"].to_numpy() == 1, "Ativo", "Inativo"),
            "composto": curated["molecule_chembl_id"].astype(str).to_numpy(),
            "esqueleto": curated["murcko_scaffold"].astype(str).str.slice(0, 40).to_numpy(),
        }
    )
    figura = px.scatter(
        dados,
        x="x",
        y="y",
        color=color,
        hover_data=["composto", "pIC50", "esqueleto"],
        opacity=0.55,
        color_continuous_scale=_SEQUENTIAL if color == "pIC50" else None,
        labels={"x": f"{method} 1", "y": f"{method} 2"},
        title=f"Espaço químico ({method} sobre ECFP4), colorido por {color}",
    )
    figura.update_traces(marker={"size": 4})
    figura.update_layout(height=620, template="plotly_white")
    return figura


# -- representações --------------------------------------------------------------------


def representation_profile(manifest: pd.DataFrame) -> Any:  # noqa: ANN401
    """Dimensionalidade e custo de cada representação, agrupados por família.

    O eixo de representações não é homogêneo: um bloco tem 45 colunas e outro, 2.048. Ver
    a escala explica por que a comparação precisa do mesmo orçamento de busca para todas —
    e por que a limpeza só se aplica às contínuas.
    """
    import matplotlib.pyplot as plt

    frame = manifest.sort_values("n_features")
    cores = [DIMENSION_COLORS.get(str(d), OKABE_ITO[7]) for d in frame["dimensionality"]]
    figure, (esquerda, direita) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    esquerda.barh(frame["representation"], frame["n_features"], color=cores)
    esquerda.set_xscale("log")
    esquerda.set_title("Atributos por representação")
    esquerda.set_xlabel("Nº de atributos (escala log)")

    if "seconds" in frame:
        direita.barh(frame["representation"], frame["seconds"], color=cores)
        direita.set_xscale("log")
        direita.set_title("Custo de cálculo")
        direita.set_xlabel("Segundos (escala log)")
    figure.tight_layout()
    return figure


def fingerprint_bit_frequency(
    matrix: pd.DataFrame, *, name: str = "fingerprint"
) -> Any:  # noqa: ANN401
    """Frequência de ativação dos bits e esparsidade do vetor binário.

    Um fingerprint em que quase todo bit está sempre apagado carrega pouca informação por
    coluna, e é isso que explica o comportamento dos modelos lineares sobre esse bloco. O
    painel mostra a distribuição e quantos bits nunca acendem.
    """
    import matplotlib.pyplot as plt

    valores = matrix.select_dtypes("number")
    frequencia = valores.mean(axis=0)
    nunca = int((frequencia == 0).sum())
    por_molecula = valores.sum(axis=1)

    figure, (esquerda, direita) = plt.subplots(1, 2, figsize=(13, 4.4))
    esquerda.hist(frequencia[frequencia > 0], bins=60, color=OKABE_ITO[3])
    esquerda.set_yscale("log")
    esquerda.set_title(f"{name}: frequência de ativação por bit")
    esquerda.set_xlabel("Fração de moléculas que acendem o bit")
    esquerda.set_ylabel("Bits (escala log)")
    esquerda.text(
        0.95,
        0.92,
        f"{nunca} de {len(frequencia)} bits nunca acendem",
        transform=esquerda.transAxes,
        ha="right",
        fontsize=9,
    )

    direita.hist(por_molecula, bins=50, color=OKABE_ITO[0])
    direita.set_title(f"{name}: bits acesos por molécula")
    direita.set_xlabel("Bits acesos")
    direita.set_ylabel("Moléculas")
    figure.tight_layout()
    return figure


def _preparar_para_vizinhanca(
    matriz: pd.DataFrame, indices: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Prepara uma matriz de representação para busca de vizinhos.

    Dois tratamentos, cada um por um motivo que não é cosmético:

    **Ausentes.** Blocos contínuos como o Mordred trazem colunas com ausentes, e o
    ``NearestNeighbors`` recusa NaN. Na varredura de modelagem a imputação acontece dentro
    do pipeline de validação cruzada; aqui, fora dela, é feita pela mediana da própria
    amostra — o que basta para uma vista exploratória e não vaza nada, porque nenhum rótulo
    participa.

    **Escala.** A distância euclidiana sobre descritores não escalonados é dominada pela
    coluna de maior amplitude: um peso molecular em centenas esmaga uma fração entre zero e
    um. Sem padronizar, a "vizinhança" de um bloco contínuo seria a vizinhança da sua maior
    coluna, e a comparação entre representações mediria escala em vez de estrutura.

    Fingerprints binários não recebem nenhum dos dois: a métrica de Jaccard já é adequada e
    padronizar destruiria o significado do bit.

    Returns
    -------
    tuple[numpy.ndarray, bool]
        Matriz pronta e um indicador de que ela é binária.
    """
    numericas = matriz.select_dtypes("number")
    # Coluna inteiramente ausente não tem mediana; ela sai antes.
    numericas = numericas.loc[:, numericas.notna().any()]
    dados = numericas.to_numpy(dtype=float)[indices]

    amostra_unica = np.unique(dados[np.isfinite(dados)][:2000])
    binario = bool(set(amostra_unica.tolist()) <= {0.0, 1.0})
    if binario:
        return np.nan_to_num(dados, nan=0.0), True

    medianas = np.nanmedian(dados, axis=0)
    medianas = np.where(np.isfinite(medianas), medianas, 0.0)
    dados = np.where(np.isfinite(dados), dados, medianas)
    desvios = dados.std(axis=0)
    dados = (dados - dados.mean(axis=0)) / np.where(desvios > 0, desvios, 1.0)
    return dados, False


def neighbourhood_agreement(
    matrices: dict[str, pd.DataFrame], *, sample: int = 600, k: int = 10, seed: int = 42
) -> Any:  # noqa: ANN401
    """Concordância entre representações sobre **quem é vizinho de quem**.

    Duas representações podem levar ao mesmo desempenho e discordar completamente sobre a
    vizinhança de cada composto. Como a partição por esqueleto e o domínio de
    aplicabilidade são definidos por vizinhança, a concordância entre representações é uma
    propriedade do delineamento, e não um detalhe.

    A medida é a sobreposição média dos ``k`` vizinhos mais próximos entre cada par de
    representações, sobre uma amostra comum de compostos.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.neighbors import NearestNeighbors

    nomes = list(matrices)
    gerador = np.random.default_rng(seed)
    primeiro = matrices[nomes[0]]
    indices = gerador.choice(len(primeiro), size=min(sample, len(primeiro)), replace=False)

    vizinhos: dict[str, np.ndarray] = {}
    for nome, matriz in matrices.items():
        dados, binario = _preparar_para_vizinhanca(matriz, indices)
        modelo = NearestNeighbors(
            n_neighbors=k + 1, metric="jaccard" if binario else "euclidean"
        )
        modelo.fit(dados)
        vizinhos[nome] = modelo.kneighbors(dados, return_distance=False)[:, 1:]

    matriz_acordo = pd.DataFrame(index=nomes, columns=nomes, dtype=float)
    for i, a in enumerate(nomes):
        for j, b in enumerate(nomes):
            if j < i:
                matriz_acordo.loc[a, b] = matriz_acordo.loc[b, a]
                continue
            sobreposicao = [
                len(set(vizinhos[a][linha]) & set(vizinhos[b][linha])) / k
                for linha in range(len(indices))
            ]
            matriz_acordo.loc[a, b] = float(np.mean(sobreposicao))

    figure, eixo = plt.subplots(figsize=(1.0 * len(nomes) + 3, 0.85 * len(nomes) + 2.5))
    sns.heatmap(
        matriz_acordo.astype(float),
        annot=True,
        fmt=".2f",
        cmap=_SEQUENTIAL,
        vmin=0,
        vmax=1,
        ax=eixo,
        linewidths=0.4,
    )
    eixo.set_title(f"Sobreposição dos {k} vizinhos mais próximos entre representações")
    figure.tight_layout()
    return figure


# -- modelagem -------------------------------------------------------------------------


def performance_heatmap(
    summary: pd.DataFrame, *, task: str, scheme: str, metric: str
) -> Any:  # noqa: ANN401
    """Mapa de calor do desempenho em representação × algoritmo.

    É a vista que o delineamento fatorial pede e que a página não comporta: 22 por 22
    células não cabem numa figura de coluna, mas cabem numa tela. As lacunas são tão
    informativas quanto os valores — elas marcam combinações que não se aplicam.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    recorte = summary[
        (summary["task"] == task) & (summary["scheme"] == scheme) & (summary["metric"] == metric)
    ]
    if recorte.empty:
        raise ValueError(f"Sem resultados para {task}/{scheme}/{metric}.")
    tabela = recorte.pivot_table(
        index="representation", columns="model", values="mean", aggfunc="max"
    )
    ordem_linha = tabela.max(axis=1).sort_values(ascending=False).index
    ordem_coluna = tabela.max(axis=0).sort_values(ascending=False).index
    tabela = tabela.loc[ordem_linha, ordem_coluna]

    figure, eixo = plt.subplots(figsize=(0.62 * tabela.shape[1] + 4, 0.42 * tabela.shape[0] + 3))
    sns.heatmap(
        tabela,
        annot=True,
        fmt=".3f",
        cmap=_SEQUENTIAL,
        ax=eixo,
        linewidths=0.4,
        cbar_kws={"label": metric},
        annot_kws={"size": 7},
    )
    eixo.set_title(f"{metric} — {task}, partição {scheme}")
    eixo.set_xlabel("")
    eixo.set_ylabel("")
    figure.tight_layout()
    return figure


def fold_variability(
    long: pd.DataFrame, *, task: str, scheme: str, metric: str, top: int = 15
) -> Any:  # noqa: ANN401
    """Dispersão entre partições externas das melhores combinações.

    A média esconde o que o pós-hoc depois não consegue separar. Ver a dispersão por fold
    ao lado da média explica, sem teste nenhum, por que a diferença crítica é larga: as
    barras se sobrepõem quase todas.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    recorte = long[(long["task"] == task) & (long["scheme"] == scheme) & (long["metric"] == metric)]
    if recorte.empty:
        raise ValueError(f"Sem resultados para {task}/{scheme}/{metric}.")
    ordem = (
        recorte.groupby("combination")["value"].mean().sort_values(ascending=False).head(top).index
    )
    dados = recorte[recorte["combination"].isin(ordem)]

    figure, eixo = plt.subplots(figsize=(10.5, 0.42 * len(ordem) + 2.4))
    sns.boxplot(
        data=dados,
        y="combination",
        x="value",
        order=ordem,
        ax=eixo,
        color=OKABE_ITO[5],
        width=0.6,
        fliersize=0,
    )
    sns.stripplot(
        data=dados,
        y="combination",
        x="value",
        order=ordem,
        ax=eixo,
        color=OKABE_ITO[7],
        size=4,
        alpha=0.8,
    )
    eixo.set_title(f"Dispersão entre folds — {task}, partição {scheme}")
    eixo.set_xlabel(metric)
    eixo.set_ylabel("")
    figure.tight_layout()
    return figure


def rank_stability(
    long: pd.DataFrame, *, task: str, scheme: str, metric: str, top: int = 12
) -> Any:  # noqa: ANN401
    """Posição de cada combinação em cada partição externa.

    Uma combinação que é a melhor em um fold e a nona em outro não é "a melhor". O gráfico
    de linhas entre folds mostra a instabilidade que a média dissolve.
    """
    import matplotlib.pyplot as plt

    recorte = long[
        (long["task"] == task) & (long["scheme"] == scheme) & (long["metric"] == metric)
    ].copy()
    recorte["posicao"] = recorte.groupby("fold")["value"].rank(ascending=False, method="min")
    melhores = (
        recorte.groupby("combination")["value"].mean().sort_values(ascending=False).head(top).index
    )

    figure, eixo = plt.subplots(figsize=(10.5, 6.0))
    for posicao, combinacao in enumerate(melhores):
        serie = recorte[recorte["combination"] == combinacao].sort_values("fold")
        eixo.plot(
            serie["fold"],
            serie["posicao"],
            marker="o",
            lw=1.6,
            color=OKABE_ITO[posicao % len(OKABE_ITO)],
            label=combinacao,
        )
    eixo.invert_yaxis()
    eixo.set_title(f"Estabilidade do ranque entre partições — {task}, {scheme}")
    eixo.set_xlabel("Partição externa")
    eixo.set_ylabel("Posição (1 = melhor)")
    eixo.legend(fontsize=7, ncol=2, frameon=False, loc="lower right")
    figure.tight_layout()
    return figure


def scheme_scatter_interactive(
    summary: pd.DataFrame, *, task: str, metric: str
) -> Any:  # noqa: ANN401
    """Desempenho aleatório contra por esqueleto, com identificação no cursor.

    A versão do documento mostra a nuvem; esta diz **qual** combinação é cada ponto, que é
    o que permite perguntar se a queda é maior em alguma família de representação.
    """
    import plotly.express as px

    recorte = summary[(summary["task"] == task) & (summary["metric"] == metric)]
    tabela = recorte.pivot_table(
        index=["representation", "model", "dimensionality"], columns="scheme", values="mean"
    ).reset_index()
    if not {"random", "scaffold"} <= set(tabela.columns):
        raise ValueError("São necessários os dois esquemas de partição.")
    tabela["queda"] = tabela["random"] - tabela["scaffold"]

    figura = px.scatter(
        tabela,
        x="random",
        y="scaffold",
        color="dimensionality",
        hover_data=["representation", "model", "queda"],
        color_discrete_map=DIMENSION_COLORS,
        labels={
            "random": f"{metric} (partição aleatória)",
            "scaffold": f"{metric} (por esqueleto)",
        },
        title=f"Custo da partição por esqueleto — {task}",
    )
    limite = [float(tabela[["random", "scaffold"]].min().min()), 1.0]
    figura.add_shape(
        type="line",
        x0=limite[0],
        y0=limite[0],
        x1=limite[1],
        y1=limite[1],
        line={"dash": "dash", "color": "grey"},
    )
    figura.update_traces(marker={"size": 9, "opacity": 0.75})
    figura.update_layout(height=620, template="plotly_white")
    return figura


# -- ancoragem -------------------------------------------------------------------------


def receptor_agreement(wide: pd.DataFrame) -> Any:  # noqa: ANN401
    """Concordância entre os três receptores sobre a energia de cada ligante.

    Se os três estados conformacionais ordenassem os ligantes da mesma forma, um só
    receptor bastaria e os três alvos de ΔG seriam redundantes entre si. O painel responde
    isso com a correlação e com a nuvem.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    colunas = [c for c in wide.columns if c.startswith("dG_")]
    dados = wide[colunas].dropna()
    figure, eixos = plt.subplots(1, 2, figsize=(13.5, 5.0))

    sns.heatmap(
        dados.corr(method="spearman"),
        annot=True,
        fmt=".3f",
        cmap=_SEQUENTIAL,
        vmin=0,
        vmax=1,
        ax=eixos[0],
        linewidths=0.5,
        cbar_kws={"label": "ρ de Spearman"},
    )
    eixos[0].set_title("Concordância entre receptores")

    if len(colunas) >= 2:
        eixos[1].hexbin(
            dados[colunas[0]], dados[colunas[1]], gridsize=45, cmap=_SEQUENTIAL, mincnt=1
        )
        eixos[1].set_xlabel(colunas[0])
        eixos[1].set_ylabel(colunas[1])
        eixos[1].set_title(f"{colunas[0]} contra {colunas[1]}")
        eixos[1].grid(visible=False)
    figure.tight_layout()
    return figure


def energy_vs_potency(
    merged: pd.DataFrame, *, energy: str, potency: str = "pIC50"
) -> Any:  # noqa: ANN401
    """Energia de ancoragem contra potência experimental, em densidade.

    Com nove mil pontos, o gráfico de dispersão vira uma mancha e esconde a estrutura. A
    densidade hexagonal mostra onde a massa está — e o resultado é a correlação modesta que
    a literatura documenta, vista em vez de citada.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    dados = merged[[energy, potency]].dropna()
    rho, valor_p = spearmanr(dados[energy], dados[potency])
    figure, eixo = plt.subplots(figsize=(7.2, 5.4))
    mapa = eixo.hexbin(dados[energy], dados[potency], gridsize=48, cmap=_SEQUENTIAL, mincnt=1)
    figure.colorbar(mapa, ax=eixo, label="Compostos")
    eixo.set_xlabel(f"{energy} (kcal/mol)")
    eixo.set_ylabel(potency)
    eixo.set_title(f"ρ de Spearman = {rho:.3f} (p = {valor_p:.2g}, n = {len(dados):,})")
    eixo.grid(visible=False)
    figure.tight_layout()
    return figure


# -- triagem ---------------------------------------------------------------------------


def screening_landscape(
    triagem: pd.DataFrame, *, sample: int = 12000, seed: int = 42
) -> Any:  # noqa: ANN401
    """Novidade contra confiabilidade, com a probabilidade prevista na cor.

    É a vista que torna visível o antagonismo que o trabalho reporta: o canto desejável —
    muito novo e dentro do domínio — está vazio por construção, porque as duas coordenadas
    medem a mesma distância com sinais opostos.
    """
    import plotly.express as px

    dados = triagem
    if len(dados) > sample:
        dados = dados.sample(sample, random_state=seed)
    figura = px.scatter(
        dados,
        x="tanimoto_max_ao_treino",
        y="similaridade_ao_treino",
        color="prob_ativo",
        hover_data=["alchemia_id", "qed", "sascore"],
        color_continuous_scale=_SEQUENTIAL,
        opacity=0.5,
        labels={
            "tanimoto_max_ao_treino": "Tanimoto máximo ao treino (↑ = menos novo)",
            "similaridade_ao_treino": "Similaridade média aos 5 vizinhos (↑ = mais confiável)",
            "prob_ativo": "P(ativo)",
        },
        title="Novidade química contra domínio de aplicabilidade",
    )
    figura.update_traces(marker={"size": 4})
    figura.update_layout(height=640, template="plotly_white")
    return figura

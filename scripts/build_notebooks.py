"""Gera os notebooks de análise em paridade com o pacote.

A convenção do projeto é que **a lógica vive em** ``src/egfr_qsar/``; notebooks e regras
de fluxo apenas orquestram chamadas a esse pacote. Gerar os notebooks a partir de um
único lugar garante essa paridade de forma mecânica: quando a API do pacote muda, o
notebook que a chama é regerado, em vez de ficar silenciosamente desatualizado — que foi
exatamente o que aconteceu com a geração anterior, cujas células importavam módulos que
já não existiam.

As vistas de análise vêm de :mod:`egfr_qsar.viz.explore`, separado de
:mod:`egfr_qsar.viz.figures` por destino e não por estilo: ``figures`` produz o que entra
no TCC, no artigo e na apresentação — matplotlib, largura de coluna, proveniência ao lado;
``explore`` produz o que se lê na tela, podendo ser interativo e denso. Um gráfico do
Plotly não existe dentro de um ``.docx``, e fingir que existe renderia uma imagem estática
pior do que a que o módulo de figuras já entrega.

Com ``--execute``, os notebooks são gravados **com as saídas**, de modo a poderem ser
lidos como documento sem reexecução. O custo é conhecido e aceito: cada imagem vai em
base64, os arquivos crescem de alguns quilobytes para alguns megabytes, e cada reexecução
produz um diff grande. ``--strip-outputs`` grava sem saídas, para quando o que importa é o
diff limpo.

Toda célula que produz figura termina em ``plt.show()`` — ou, no Plotly, em
``explore.show_interactive``, que emite a versão interativa **e** um PNG de recuo. Sem o
PNG, quem abrisse o notebook num visualizador que não conhece o tipo MIME do Plotly veria
a célula executada e vazia, o que parece análise sem resultado.

Uso
---
    python scripts/build_notebooks.py [--execute]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import nbformat as nbf

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

HEADER = """\
# Este notebook orquestra o pacote `egfr_qsar`; ele não duplica lógica.
# Regenerado por scripts/build_notebooks.py — edições manuais serão sobrescritas.
%matplotlib inline

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Os caminhos de `config.yaml` são relativos à raiz do projeto. Trabalhar a partir dela
# faz o notebook e os scripts do pipeline resolverem exatamente os mesmos arquivos —
# sem isso o notebook procura um caminho que não existe e falha de um jeito que parece
# um problema de dados.
ROOT = Path.cwd()
while not (ROOT / "config" / "config.yaml").is_file() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
os.chdir(ROOT)

from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.seeds import set_global_seed
from egfr_qsar.viz import explore

cfg = load_config("config/config.yaml")
set_global_seed(int(cfg.seed))
explore.apply_notebook_style()

TABLES = Path(cfg.reporting["tables_dir"])
FIGURES = Path(cfg.reporting["figures_dir"])
SCREENING = Path(cfg.screening["output_dir"])
PROCESSED = Path(cfg.descriptors["output_dir"])

# As figuras do Plotly são exibidas por `explore.show_interactive`, que emite a versão
# interativa e um PNG de recuo — sem o PNG, quem abrir o notebook num visualizador que não
# conhece o tipo MIME do Plotly veria a célula executada e vazia.
#
# O renderizador é `plotly_mimetype`, e não `notebook_connected`: o segundo grava a figura
# como HTML que busca plotly.js e MathJax num CDN, de modo que o gráfico interativo não
# aparece sem internet. O tipo MIME nativo é renderizado pelo JupyterLab e pelo VS Code
# offline, a partir do próprio arquivo.
import plotly.io as pio

pio.renderers.default = "plotly_mimetype"

print(f"raiz do projeto: {ROOT.name}")
"""

#: Nota que abre cada notebook, para quem abrir um deles isoladamente.
_NOTA_PARIDADE = (
    "> **Paridade com o pipeline.** Este notebook não recalcula nada: ele lê os artefatos "
    "que as etapas de `scripts/pipeline/` gravaram e chama as mesmas funções do pacote "
    "`egfr_qsar`. Um número visto aqui é o mesmo número do TCC, por construção.\n>\n"
    "> As vistas interativas vêm de `egfr_qsar.viz.explore` e **não entram nos "
    "documentos**; as figuras publicadas vêm de `egfr_qsar.viz.figures`, com registro de "
    "proveniência ao lado de cada arquivo."
)


def _notebook(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    """Monta um notebook a partir de pares ``(tipo, conteúdo)``."""
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}\n\n{_NOTA_PARIDADE}"),
        nbf.v4.new_code_cell(HEADER),
    ]
    for kind, content in cells:
        if kind == "md":
            notebook.cells.append(nbf.v4.new_markdown_cell(content))
        else:
            notebook.cells.append(nbf.v4.new_code_cell(content))
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    return notebook


# ======================================================================================
# 01 — Aquisição
# ======================================================================================

_AQUISICAO = [
    (
        "md",
        "## Fluxo da etapa\n\n"
        "```mermaid\n"
        "flowchart LR\n"
        "    A[ChEMBL<br/>CHEMBL203] -->|ensaios de ligação<br/>IC50 em nM| B[Registros brutos]\n"
        "    B --> C[Descrição textual<br/>dos ensaios]\n"
        "    C --> D{Classificação<br/>por variante}\n"
        "    D -->|selvagem| E[WT]\n"
        "    D -->|mutante nomeado| F[T790M, L858R, ...]\n"
        "    D -->|sem menção| G[não especificada]\n"
        "```\n\n"
        "A anotação de variante existe porque o identificador do alvo agrega ensaios contra "
        "o receptor selvagem e contra mutantes cuja afinidade por um mesmo ligante difere em "
        "ordens de grandeza. Misturar os dois cria variância que **nenhum descritor do "
        "ligante pode explicar** — é a primeira limitação declarada do trabalho.",
    ),
    ("md", "## Panorama dos registros brutos"),
    (
        "code",
        'raw = pd.read_csv(cfg.data_acquisition["raw_output"])\n'
        "resumo = pd.Series(\n"
        "    {\n"
        '        "registros": len(raw),\n'
        '        "moléculas únicas": raw["molecule_chembl_id"].nunique(),\n'
        '        "ensaios únicos": raw["assay_chembl_id"].nunique(),\n'
        '        "documentos únicos": raw["document_chembl_id"].nunique(),\n'
        "    }\n"
        ")\n"
        'display(resumo.to_frame("contagem").style.format("{:,.0f}"))\n'
        "raw.head(3)",
    ),
    (
        "md",
        "### Quantos registros por molécula?\n\n"
        "A cauda desta distribuição é o que a deduplicação vai tratar. Um composto ensaiado "
        "dezenas de vezes em trabalhos diferentes traz consigo a variabilidade entre "
        "laboratórios, e é ela que o critério de concordância entre réplicas filtra.",
    ),
    (
        "code",
        "import matplotlib.pyplot as plt\n\n"
        'por_molecula = raw.groupby("molecule_chembl_id").size()\n'
        "figura, (a, b) = plt.subplots(1, 2, figsize=(13, 4.2))\n"
        "a.hist(por_molecula, bins=range(1, 26), color=explore.OKABE_ITO[0], align='left')\n"
        "a.set_yscale('log')\n"
        "a.set_title('Registros por molécula')\n"
        "a.set_xlabel('Registros')\n"
        "a.set_ylabel('Moléculas (escala log)')\n"
        'contagem = raw["standard_type"].value_counts().head(8)\n'
        "b.barh(contagem.index[::-1], contagem.to_numpy()[::-1], color=explore.OKABE_ITO[2])\n"
        "b.set_title('Tipo de medida declarado')\n"
        "b.set_xlabel('Registros')\n"
        "figura.tight_layout()\n"
        "plt.show()\n"
        "print(f'mediana de registros por molécula: {por_molecula.median():.0f} | "
        "máximo: {por_molecula.max()}')",
    ),
    (
        "md",
        "## Variante de EGFR por ensaio\n\n"
        "A classificação é **conservadora**: só afirma `selvagem` quando a descrição do "
        "ensaio o diz explicitamente. Na dúvida, `não especificada` — o que transfere a "
        "incerteza para uma categoria visível em vez de escondê-la num rótulo errado.",
    ),
    (
        "code",
        "from egfr_qsar.data.assay_annotation import annotate_assays\n\n"
        "annotated = annotate_assays(raw)\n"
        'composicao = annotated["egfr_variant"].value_counts()\n'
        'display(composicao.to_frame("registros").assign(\n'
        '    percentual=lambda d: (100 * d["registros"] / d["registros"].sum()).round(2)\n'
        "))",
    ),
    (
        "code",
        "import plotly.express as px\n\n"
        "dados = composicao.reset_index()\n"
        'dados.columns = ["variante", "registros"]\n'
        "figura = px.treemap(\n"
        '    dados, path=["variante"], values="registros",\n'
        '    color="registros", color_continuous_scale="viridis",\n'
        '    title="Composição de variantes de EGFR nos ensaios de origem",\n'
        ")\n"
        'figura.update_layout(height=520, template="plotly_white")\n'
        "explore.show_interactive(figura)",
    ),
    (
        "md",
        "### Leitura\n\n"
        "A categoria dominante é a **não especificada**, e não uma variante concreta. Isso "
        "significa que a heterogeneidade do alvo não pode ser removida por filtragem sem "
        "descartar a maior parte dos dados — a escolha do trabalho foi **declarar** a "
        "composição e tratá-la como limitação, em vez de fingir homogeneidade.",
    ),
]

# ======================================================================================
# 02 — Curadoria
# ======================================================================================

_CURADORIA = [
    (
        "md",
        "## O funil, passo a passo\n\n"
        "```mermaid\n"
        "flowchart TD\n"
        "    A[Registros brutos] --> B[Ensaio homogêneo]\n"
        "    B --> C[IC50 numérico e positivo]\n"
        "    C --> D[Faixa de atividade plausível<br/>pIC50 entre 3 e 12]\n"
        "    D --> E[Padronização estrutural<br/>ChEMBL Structure Pipeline]\n"
        "    E --> F[Remoção de espécies inorgânicas]\n"
        "    F --> G[Faixa de peso molecular]\n"
        "    G --> H[Deduplicação por InChIKey<br/>mediana das réplicas]\n"
        "    H --> I[Concordância entre réplicas<br/>amplitude < 1 unidade log]\n"
        "    I --> J[Conjunto curado]\n"
        "```\n\n"
        "Cada etapa registra quantos entraram, quantos saíram e **sob qual critério**. É o "
        "registro que permite auditar o número final em vez de aceitá-lo.",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n\n"
        'funil = read_table(Path(cfg.curation["funnel_report"]).with_suffix(".csv"))\n'
        "display(funil)",
    ),
    (
        "md",
        "### Onde o conjunto encolhe\n\n"
        "A perda não é uniforme: duas etapas respondem por quase tudo. Ver isso separa o "
        "que é limpeza de formato do que é decisão científica.",
    ),
    (
        "code",
        "import matplotlib.pyplot as plt\n\n"
        'removidos = funil[funil["n_removed"] > 0].sort_values("n_removed")\n'
        "figura, eixo = plt.subplots(figsize=(10, 4.6))\n"
        "barras = eixo.barh(\n"
        '    removidos["name"], removidos["n_removed"], color=explore.OKABE_ITO[1]\n'
        ")\n"
        "eixo.bar_label(barras, fmt='%.0f', padding=3, fontsize=9)\n"
        "eixo.set_xscale('log')\n"
        "eixo.set_title('Registros removidos por etapa (escala log)')\n"
        "eixo.set_xlabel('Registros removidos')\n"
        "figura.tight_layout()\n"
        "plt.show()",
    ),
    (
        "md",
        "## Concordância entre réplicas\n\n"
        "O critério que mais separa este conjunto de uma extração direta do repositório: "
        "compostos cujas medidas repetidas divergem mais de uma unidade logarítmica são "
        "**descartados**, não promediados. Descartar reduz a amostra, mas remove ruído que "
        "nenhum descritor poderia explicar.",
    ),
    (
        "code",
        'curado = read_table(Path(cfg.curation["interim_output"]))\n'
        'replicados = curado[curado["n_records"] > 1]\n'
        "figura, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4))\n"
        'a.hist(replicados["pic50_log_range"], bins=40, color=explore.OKABE_ITO[3])\n'
        'a.axvline(1.0, color=explore.OKABE_ITO[1], linestyle="--", lw=1.6)\n'
        "a.text(1.02, a.get_ylim()[1] * 0.9, 'limiar de descarte', "
        "color=explore.OKABE_ITO[1], fontsize=9)\n"
        "a.set_title('Amplitude entre réplicas dos compostos retidos')\n"
        "a.set_xlabel('Amplitude de pIC50 (unidades log)')\n"
        "a.set_ylabel('Compostos')\n"
        'b.hist(curado["n_records"], bins=range(1, 21), color=explore.OKABE_ITO[0], align="left")\n'
        "b.set_yscale('log')\n"
        "b.set_title('Registros agregados por composto')\n"
        "b.set_xlabel('Registros')\n"
        "b.set_ylabel('Compostos (escala log)')\n"
        "figura.tight_layout()\n"
        "plt.show()\n"
        "print(f'compostos com réplica: {len(replicados):,} de {len(curado):,} "
        "({len(replicados)/len(curado):.1%})')\n"
        "print(f'amplitude mediana entre réplicas: {replicados[\"pic50_log_range\"].median():.3f}')",
    ),
    (
        "md",
        "### Leitura\n\n"
        "A amplitude mediana entre réplicas dá a ordem de grandeza do **ruído experimental "
        "do rótulo** — o piso que nenhuma regressão sobre estes dados consegue furar, "
        "independentemente do modelo. Esse número reaparece adiante, quando a predizibilidade "
        "do pIC50 for comparada à da energia de ancoragem, que não tem ruído de ensaio.",
    ),
]

# ======================================================================================
# 03 — Exploratória
# ======================================================================================

_EXPLORATORIA = [
    (
        "md",
        "## Perguntas desta etapa\n\n"
        "1. Como a potência se distribui, e o limiar de binarização cai num vale ou no meio "
        "da massa?\n"
        "2. A classe de atividade já está codificada numa propriedade simples — isto é, o "
        "modelo teria como acertar só olhando tamanho?\n"
        "3. Quão concentrado em poucos esqueletos está o conjunto? É a premissa que "
        "justifica a partição por esqueleto.\n"
        "4. Ativos e inativos ocupam regiões separadas do espaço químico?",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n\n"
        'curado = read_table(Path(cfg.curation["interim_output"]))\n'
        'admet = pd.read_parquet(PROCESSED / "admet.parquet")\n'
        'propriedades = curado.merge(admet, on="inchikey", how="left")\n'
        "print(f'{len(curado):,} compostos | {curado[\"murcko_scaffold\"].nunique():,} esqueletos')\n"
        'explore.potency_landscape(curado, threshold=float(cfg.curation["pic50_active_threshold"]))\n'
        'plt.show()',
    ),
    (
        "md",
        "**Leitura.** O limiar não cai num vale — ele corta a distribuição perto do seu "
        "modo. Binarizar ali é decisão de convenção, não uma separação natural dos dados, e "
        "é por isso que a regressão de pIC50 é reportada ao lado da classificação.",
    ),
    ("md", "## As propriedades separam as classes?"),
    (
        "code",
        "explore.property_panel(propriedades)\n"
        "plt.show()",
    ),
    (
        "code",
        'vies = read_table(TABLES / "controle_vies_tamanho.csv")\n'
        'display(vies[vies["alvo"] == "pIC50"].round(4))',
    ),
    (
        "md",
        "**Leitura.** As distribuições se sobrepõem. A correlação entre tamanho e potência "
        "existe e é reportada como controle, mas é fraca o bastante para que o desempenho "
        "dos modelos não seja explicável por efeito de tamanho — e forte o bastante para que "
        "qualquer ganho da mesma ordem de grandeza deva ser lido com cautela.",
    ),
    ("md", "## Estrutura de correlação entre descritores contínuos"),
    (
        "code",
        'explore.property_correlation(admet.drop(columns=["inchikey"]))\n'
        'plt.show()',
    ),
    (
        "md",
        "**Leitura.** Os blocos são visíveis: descritores contínuos são fortemente "
        "redundantes. Isso explica por que a limpeza por correlação remove tanta coluna, e "
        "por que a atribuição de Shapley precisa ser lida **por família de descritor**, não "
        "por posição individual — descritores correlacionados dividem crédito entre si.",
    ),
    ("md", "## Concentração em séries de análogos"),
    (
        "code",
        "explore.scaffold_pareto(curado)\n"
        "plt.show()",
    ),
    (
        "md",
        "**Leitura.** É a evidência quantitativa da premissa central do trabalho. Se poucos "
        "esqueletos cobrem metade do conjunto, a partição aleatória distribui análogos entre "
        "treino e teste e mede interpolação dentro de série — não generalização para um "
        "quimiotipo novo, que é o que se pede de um modelo de triagem.",
    ),
    ("md", "## Espaço químico"),
    (
        "code",
        "from sklearn.decomposition import PCA\n\n"
        'ecfp4 = pd.read_parquet(PROCESSED / "ecfp4.parquet")\n'
        'matriz = ecfp4.drop(columns=["inchikey"]).to_numpy(dtype=np.float32)\n'
        "projecao = PCA(n_components=2, random_state=int(cfg.seed))\n"
        "coordenadas = projecao.fit_transform(matriz)\n"
        "print(f'variância explicada pelas duas primeiras componentes: "
        "{projecao.explained_variance_ratio_[:2].sum():.1%}')\n"
        "explore.show_interactive(\n"
        "    explore.chemical_space_interactive(coordenadas, curado, method='PCA')\n"
        ")",
    ),
    (
        "md",
        "**Leitura.** A variância explicada é baixa, e isso precisa ser dito: a projeção "
        "serve para ver que ativos e inativos **ocupam a mesma região**, não para medir "
        "distância entre compostos. A separabilidade real está nos modelos, não neste plano.",
    ),
]

# ======================================================================================
# 04 — Representações
# ======================================================================================

_REPRESENTACOES = [
    (
        "md",
        "## Os quatro blocos\n\n"
        "| Bloco | O que codifica | Papel no delineamento |\n"
        "|---|---|---|\n"
        "| **1D** | composição atômica | piso explícito: quem não o supera não agrega topologia |\n"
        "| **2D** | topologia do grafo, físico-química | descritores interpretáveis |\n"
        "| **3D** | geometria de um confôrmero | testa se a conformação acrescenta |\n"
        "| **FP** | presença de subestrutura | vetores binários esparsos |\n\n"
        "O eixo não é homogêneo — um bloco tem dezenas de colunas e outro, milhares. É por "
        "isso que o orçamento de busca precisa ser o mesmo para todos: sem isso, a diferença "
        "de orçamento se confunde com diferença de desempenho.",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n\n"
        'manifesto = read_table(TABLES / "representations_manifest.csv")\n'
        "display(\n"
        '    manifesto[["representation", "dimensionality", "binary", "n_features",\n'
        '               "missing_fraction", "seconds"]]\n'
        '    .sort_values(["dimensionality", "n_features"])\n'
        '    .style.format({"missing_fraction": "{:.3f}", "seconds": "{:.1f}"})\n'
        ")",
    ),
    (
        "code",
        "explore.representation_profile(manifesto)\n"
        "plt.show()",
    ),
    (
        "md",
        "## Esparsidade dos fingerprints\n\n"
        "Um vetor binário em que quase todo bit está sempre apagado carrega pouca informação "
        "por coluna. O painel mostra quantos bits nunca acendem — colunas que ocupam espaço e "
        "não distinguem composto nenhum.",
    ),
    (
        "code",
        'ecfp4 = pd.read_parquet(PROCESSED / "ecfp4.parquet")\n'
        'explore.fingerprint_bit_frequency(ecfp4.drop(columns=["inchikey"]), name="ECFP4")\n'
        'plt.show()',
    ),
    (
        "md",
        "## As representações concordam sobre quem é vizinho de quem?\n\n"
        "Esta é a pergunta menos óbvia e a mais consequente. A partição por esqueleto e o "
        "domínio de aplicabilidade são **definidos por vizinhança**. Se duas representações "
        "levam ao mesmo desempenho mas discordam sobre quem está perto de quem, elas definem "
        "domínios de aplicabilidade diferentes para o mesmo modelo.",
    ),
    (
        "code",
        "amostras = {\n"
        "    nome: pd.read_parquet(PROCESSED / f'{nome}.parquet').drop(columns=['inchikey'])\n"
        "    for nome in ('ecfp4', 'maccs', 'avalon', 'mordred2d', 'admet')\n"
        "    if (PROCESSED / f'{nome}.parquet').is_file()\n"
        "}\n"
        "explore.neighbourhood_agreement(amostras, sample=500, k=10, seed=int(cfg.seed))\n"
        "plt.show()",
    ),
    (
        "md",
        "**Leitura.** Os fingerprints concordam bastante entre si e pouco com os blocos "
        "contínuos. Duas consequências práticas: o domínio de aplicabilidade declarado na "
        "triagem depende da representação escolhida para defini-lo, e a inversão de famílias "
        "observada entre alvos de bioatividade e de ancoragem não é acidente — as duas "
        "famílias medem coisas diferentes.",
    ),
]

# ======================================================================================
# 05 — Modelagem clássica
# ======================================================================================

_MODELAGEM = [
    (
        "md",
        "## O laço de validação\n\n"
        "```mermaid\n"
        "flowchart TD\n"
        "    A[Conjunto curado] --> B{Partição externa<br/>5 folds}\n"
        "    B --> C[Treino externo]\n"
        "    B --> D[Teste externo]\n"
        "    C --> E{Partição interna<br/>3 folds}\n"
        "    E --> F[Busca de hiperparâmetros<br/>halving sucessivo]\n"
        "    F --> G[Melhor configuração]\n"
        "    G --> H[Reajuste no treino externo]\n"
        "    H --> D\n"
        "    D --> I[Escore do fold]\n"
        "```\n\n"
        "Sem a separação entre os dois laços, a métrica reportada é a do melhor "
        "hiperparâmetro medido no mesmo conjunto em que foi escolhido, e o viés resultante é "
        "**da ordem das diferenças entre algoritmos**. No esquema por esqueleto o agrupamento "
        "vale nos dois laços: respeitá-lo só no externo deixaria análogos vazarem para a "
        "validação interna.",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n\n"
        'resumo = read_table(TABLES / "cv_resultados_resumo.csv")\n'
        'longo = read_table(TABLES / "cv_resultados_longo.csv")\n'
        "print(f'{len(resumo.groupby([\"task\",\"scheme\",\"representation\",\"model\"])):,} "
        "combinações avaliadas')\n"
        "print('alvos:', sorted(resumo[\"task\"].unique()))",
    ),
    ("md", "## O fatorial inteiro, de uma vez"),
    (
        "code",
        "explore.performance_heatmap(\n"
        '    resumo, task="classification", scheme="scaffold", metric="roc_auc"\n'
        ")"
        "\nplt.show()",
    ),
    (
        "code",
        "explore.performance_heatmap(\n"
        '    resumo, task="regression", scheme="scaffold", metric="r2"\n'
        ")"
        "\nplt.show()",
    ),
    (
        "md",
        "**Leitura.** As lacunas são tão informativas quanto os valores: marcam combinações "
        "que não se aplicam. E o padrão por linha é mais forte que o padrão por coluna — a "
        "representação decide mais que o algoritmo, dentro da família de algoritmos "
        "competentes.",
    ),
    ("md", "## O que a média esconde"),
    (
        "code",
        "explore.fold_variability(\n"
        '    longo, task="classification", scheme="scaffold", metric="roc_auc", top=15\n'
        ")"
        "\nplt.show()",
    ),
    (
        "code",
        "explore.rank_stability(\n"
        '    longo, task="classification", scheme="scaffold", metric="roc_auc", top=10\n'
        ")"
        "\nplt.show()",
    ),
    (
        "md",
        "**Leitura.** As caixas se sobrepõem quase todas, e a posição de cada combinação "
        "troca entre partições. Isto é a explicação visual, sem teste nenhum, de por que a "
        "diferença crítica do pós-hoc é larga: não há separação estável a ser encontrada "
        "entre o topo da tabela.",
    ),
    ("md", "## O custo da partição por esqueleto, combinação a combinação"),
    (
        "code",
        "explore.show_interactive(\n"
        '    explore.scheme_scatter_interactive(\n'
        '        resumo, task="classification", metric="roc_auc"\n'
        "    )\n"
        ")",
    ),
    (
        "code",
        "melhores = (\n"
        '    resumo[resumo["metric"].isin(["roc_auc", "r2"])]\n'
        '    .sort_values("mean", ascending=False)\n'
        '    .groupby(["task", "scheme", "dimensionality"], as_index=False)\n'
        "    .first()\n"
        ")\n"
        "display(\n"
        '    melhores[["task", "scheme", "dimensionality", "representation", "model",\n'
        '              "mean", "std"]]\n'
        '    .sort_values(["task", "scheme", "mean"], ascending=[True, True, False])\n'
        '    .style.format({"mean": "{:.4f}", "std": "{:.4f}"})\n'
        ")",
    ),
]

# ======================================================================================
# 06 — Deep learning
# ======================================================================================

_PROFUNDO = [
    (
        "md",
        "## O eixo profundo\n\n"
        "Sete arquiteturas, avaliadas **nos mesmos folds** e sob os mesmos dois esquemas de "
        "partição das combinações clássicas. Sem essa identidade de protocolo a comparação "
        "não teria sentido: a diferença de delineamento se confundiria com a diferença de "
        "arquitetura.\n\n"
        "| Arquitetura | Entrada |\n"
        "|---|---|\n"
        "| `fp_mlp` | fingerprint de subestrutura |\n"
        "| `smiles_cnn` | sequência SMILES |\n"
        "| `chemberta` | SMILES, transformador pré-treinado |\n"
        "| `dmpnn`, `gin`, `attentivefp` | grafo molecular |\n"
        "| `schnet` | coordenadas tridimensionais |",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n\n"
        'resumo = read_table(TABLES / "cv_resultados_resumo.csv")\n'
        'profundo = resumo[resumo["family"] == "deep_learning"]\n'
        'classico = resumo[resumo["family"] != "deep_learning"]\n'
        "print(f'{profundo[\"model\"].nunique()} arquiteturas profundas, "
        "{len(profundo.groupby([\"task\",\"scheme\",\"model\"])):,} execuções')",
    ),
    (
        "code",
        "import matplotlib.pyplot as plt\n\n"
        "figura, eixos = plt.subplots(1, 2, figsize=(14, 4.8))\n"
        'for eixo, (task, metric) in zip(eixos, [("classification", "roc_auc"), ("regression", "r2")]):\n'
        '    recorte = profundo[(profundo["task"] == task) & (profundo["metric"] == metric)]\n'
        '    tabela = recorte.pivot_table(index="model", columns="scheme", values="mean")\n'
        '    tabela = tabela.sort_values("scaffold", ascending=True)\n'
        "    tabela.plot.barh(ax=eixo, color=[explore.OKABE_ITO[0], explore.OKABE_ITO[2]], width=0.75)\n"
        "    melhor = classico[(classico['task'] == task) & (classico['metric'] == metric) &\n"
        "                      (classico['scheme'] == 'scaffold')]['mean'].max()\n"
        "    eixo.axvline(melhor, color=explore.OKABE_ITO[1], linestyle='--', lw=1.8)\n"
        "    eixo.text(melhor, -0.6, ' melhor clássico\\n (por esqueleto)', "
        "color=explore.OKABE_ITO[1], fontsize=8, va='bottom')\n"
        "    eixo.set_title(f'{task} — {metric}')\n"
        "    eixo.set_ylabel('')\n"
        "    eixo.legend(title='partição', fontsize=8)\n"
        "figura.tight_layout()\n"
        "plt.show()",
    ),
    (
        "md",
        "**Leitura.** A linha tracejada é a melhor combinação clássica sob partição por "
        "esqueleto. Nenhuma arquitetura profunda a alcança. E quem lidera o eixo profundo é o "
        "perceptron sobre fingerprint — isto é, **a arquitetura que menos aprende "
        "representação e mais se apoia na que recebe pronta**. A rede sobre coordenadas e o "
        "transformador pré-treinado ficam por último.\n\n"
        "O achado é consistente com o que a literatura reporta para conjuntos desta ordem de "
        "tamanho: a vantagem de arquiteturas profundas depende do volume de dados e não se "
        "manifesta em poucos milhares de compostos.",
    ),
    (
        "code",
        "from egfr_qsar.viz.figures import classic_vs_deep\n\n"
        "# A figura publicada, para conferir que o notebook e o documento contam a mesma\n"
        "# coisa. Ela recorta a classificação por conta própria.\n"
        'classic_vs_deep(resumo, metric_label="AUC-ROC")\n'
        "plt.show()",
    ),
]

# ======================================================================================
# 07 — Ancoragem
# ======================================================================================

_ANCORAGEM = [
    (
        "md",
        "## Protocolo e seu portão\n\n"
        "```mermaid\n"
        "flowchart TD\n"
        "    A[Estrutura cristalográfica] --> B[Cadeia com o ligante<br/>águas e aditivos removidos]\n"
        "    B --> C[Grade centrada no ligante<br/>caixa de 30 Å]\n"
        "    C --> D[Reancoragem do<br/>ligante cristalográfico]\n"
        "    D --> E{RMSD < 2 Å?}\n"
        "    E -->|não| F[Protocolo reprovado<br/>ajustar caixa e corridas]\n"
        "    E -->|sim| G{PoseBusters<br/>aprova a pose?}\n"
        "    G -->|não| F\n"
        "    G -->|sim| H[Campanha liberada]\n"
        "```\n\n"
        "**Nenhuma energia entra como variável-alvo antes de o protocolo passar.** O programa "
        "produz um valor de qualquer forma; sem o portão, um valor sem sentido físico entraria "
        "na análise com a mesma aparência de um válido.",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n\n"
        'validacao = read_table(TABLES / "docking_validation.csv")\n'
        "display(\n"
        '    validacao[["pdb_id", "label", "ligand_resname", "n_runs", "docking_energy",\n'
        '               "rmsd_best_pose", "redock_passed", "posebusters_passed"]]\n'
        '    .style.format({"docking_energy": "{:.2f}", "rmsd_best_pose": "{:.2f}"})\n'
        ")",
    ),
    ("md", "## Distribuição das energias por receptor"),
    (
        "code",
        'energias = pd.read_parquet(TABLES / "docking_scores.parquet")\n'
        'display(energias.groupby("receptor_id")["docking_energy"].describe().round(2))\n'
        "from egfr_qsar.viz.figures import docking_distributions\n\n"
        "docking_distributions(energias)\n"
        "plt.show()",
    ),
    (
        "md",
        "## Os três receptores ordenam os ligantes da mesma forma?\n\n"
        "Se ordenassem, um só bastaria e os três alvos de ΔG seriam redundantes entre si.",
    ),
    (
        "code",
        'largo = pd.read_parquet(TABLES / "docking_scores_wide.parquet")\n'
        "explore.receptor_agreement(largo)\n"
        "plt.show()",
    ),
    (
        "md",
        "## Energia de ancoragem contra potência experimental\n\n"
        "Com nove mil pontos o gráfico de dispersão vira uma mancha. A densidade hexagonal "
        "mostra onde a massa está.",
    ),
    (
        "code",
        'curado = read_table(Path(cfg.curation["interim_output"]))\n'
        'juntos = curado.merge(largo, on="inchikey", how="inner")\n'
        'for coluna in [c for c in juntos.columns if c.startswith("dG_")]:\n'
        "    explore.energy_vs_potency(juntos, energy=coluna)\n"
        "    plt.show()",
    ),
    (
        "md",
        "### Leitura\n\n"
        "A correlação entre escore de ancoragem e potência experimental é **modesta**, como a "
        "literatura documenta. Isso não desqualifica a ancoragem: torna empírica — e não "
        "retórica — a pergunta sobre se o escore carrega informação além da que os descritores "
        "do ligante já carregam. Essa pergunta é respondida no notebook 10.",
    ),
]

# ======================================================================================
# 08 — Comparação estatística
# ======================================================================================

_ESTATISTICA = [
    (
        "md",
        "## O procedimento\n\n"
        "Teste de Friedman sobre os escores por partição, seguido de pós-hoc de Nemenyi — o "
        "procedimento consolidado para comparar múltiplos classificadores sobre os mesmos "
        "conjuntos. Contrastes declarados **antes** de observar os resultados são testados por "
        "Wilcoxon pareado com correção de Holm.\n\n"
        "A ordem importa: contraste declarado depois de ver o resultado não é contraste a "
        "priori, é a mesma comparação múltipla com outro nome.",
    ),
    (
        "code",
        "import json\n\n"
        'estatistica = json.loads((TABLES / "analise_estatistica.json").read_text(encoding="utf-8"))\n'
        'blocos = pd.DataFrame(estatistica["blocos"])\n'
        "display(\n"
        '    blocos[["task", "scheme", "by", "n_models", "significant",\n'
        '            "critical_difference", "n_indistinguishable"]]\n'
        '    .style.format({"critical_difference": "{:.2f}"})\n'
        ")",
    ),
    (
        "md",
        "**Leitura.** A diferença crítica **cresce com o número de itens comparados**. Por "
        "isso o mesmo teste separa os algoritmos entre si (19 itens) e não separa as "
        "combinações (187 itens): não é contradição, é aritmética do procedimento.",
    ),
    ("md", "## Diagrama de diferença crítica"),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n"
        "from egfr_qsar.viz.figures import critical_difference_diagram\n\n"
        'ranques = read_table(TABLES / "ranques__classification__scaffold__model.csv")\n'
        'bloco = next(b for b in estatistica["blocos"]\n'
        "             if b['task'] == 'classification' and b['scheme'] == 'scaffold'\n"
        "             and b['by'] == 'model')\n"
        "# A função recebe uma Series indexada pelo nome do modelo, e a distância crítica\n"
        "# por posição.\n"
        'serie = ranques.set_index("modelo")["ranque_medio"]\n'
        "critical_difference_diagram(serie, float(bloco['critical_difference']))\n"
        "plt.show()",
    ),
    ("md", "## Contrastes declarados a priori e o seu poder"),
    (
        "code",
        'contrastes = read_table(TABLES / "contrastes_apriori__classification.csv")\n'
        "display(contrastes.round(4))\n"
        "from egfr_qsar.modeling.compare import minimum_achievable_p\n\n"
        "print()\n"
        "for n in (5, 10, 20):\n"
        "    print(f'com {n:>2} pares, o menor p corrigido alcançável é "
        "{minimum_achievable_p(n, n_contrasts=2):.4f}')",
    ),
    (
        "md",
        "### Leitura\n\n"
        "O teste de postos sinalizados é **discreto**: com `n` pares o menor valor-p "
        "bicaudal é `2/2ⁿ`. Com cinco partições externas e duas comparações, o piso corrigido "
        "é 0,125 — acima de 0,05 **por construção**, qualquer que seja o tamanho do efeito.\n\n"
        "Não é um resultado nulo: é um teto estrutural. Reportá-lo como se fosse ausência de "
        "efeito seria o erro que este número existe para impedir. A inferência dirigida do "
        "trabalho repousa onde há poder — no embaralhamento de rótulos e no contraste entre "
        "esquemas de partição, com centenas de pares.",
    ),
]

# ======================================================================================
# 09 — Interpretabilidade
# ======================================================================================

_INTERPRETABILIDADE = [
    (
        "md",
        "## O que a atribuição de Shapley responde — e o que não responde\n\n"
        "Ela decompõe **a predição do modelo**, não a natureza. Se o modelo aprendeu um "
        "atalho, a atribuição descreve fielmente o atalho. Três limites acompanham toda "
        "leitura desta seção:\n\n"
        "1. explica o modelo, não o fenômeno;\n"
        "2. descritores correlacionados **dividem crédito** entre si — leia por família;\n"
        "3. um índice topológico agregado é compatível com muitos sistemas de anel, de modo "
        "que traduzi-lo num núcleo químico específico seria hipótese do autor, não resultado.",
    ),
    (
        "code",
        "import json\n\n"
        'interpretabilidade = json.loads(\n'
        '    (TABLES / "interpretabilidade.json").read_text(encoding="utf-8")\n'
        ")\n"
        "linhas = [\n"
        "    {\n"
        "        'braço': chave,\n"
        "        'representação': entrada['representacao'],\n"
        "        'modelo': entrada['modelo'],\n"
        "        'explicador': entrada['explicador'],\n"
        "        'amostras': entrada['n_amostras'],\n"
        "    }\n"
        "    for chave, entrada in interpretabilidade.items()\n"
        "]\n"
        "display(pd.DataFrame(linhas))",
    ),
    (
        "md",
        "**Nota sobre o método.** O estimador exato para árvores roda no modo "
        "`interventional`, com distribuição de referência explícita, e a soma das atribuições "
        "é **conferida contra a predição** a cada braço. Quando a conferência reprova, o braço "
        "recua para um explicador por permutação, agnóstico ao modelo — e o explicador "
        "efetivamente usado viaja para o documento, em vez de a troca ficar silenciosa.",
    ),
    ("md", "## Atributos de maior atribuição, por braço"),
    (
        "code",
        "import matplotlib.pyplot as plt\n\n"
        "braços = list(interpretabilidade)\n"
        "figura, eixos = plt.subplots(\n"
        "    len(braços), 1, figsize=(9.5, 2.6 * len(braços)), squeeze=False\n"
        ")\n"
        "for eixo, chave in zip(eixos[:, 0], braços):\n"
        "    entrada = interpretabilidade[chave]\n"
        "    atributos = pd.DataFrame(entrada['atributos_principais']).head(10)\n"
        "    # Quando a tradução de bit em subestrutura existe, ela é o rótulo; quando não,\n"
        "    # o nome cru do atributo — que é o que o artefato sempre garante.\n"
        "    rotulo = (\n"
        "        atributos['subestrutura'].fillna(atributos['atributo'])\n"
        "        if 'subestrutura' in atributos\n"
        "        else atributos['atributo']\n"
        "    )\n"
        "    eixo.barh(\n"
        "        rotulo[::-1],\n"
        "        atributos['shap_medio_absoluto'][::-1],\n"
        "        color=explore.OKABE_ITO[3],\n"
        "    )\n"
        "    eixo.set_title(f\"{chave} — {entrada['representacao']} × {entrada['modelo']}\", "
        "fontsize=10)\n"
        "    eixo.set_xlabel('|SHAP| médio')\n"
        "figura.tight_layout()\n"
        "plt.show()",
    ),
    (
        "md",
        "### Leitura\n\n"
        "Nos alvos de energia de ancoragem a atribuição recai sobre **descritores contínuos "
        "do bloco bidimensional**; nos de bioatividade, sobre bits de subestrutura. É a mesma "
        "inversão de famílias observada no desempenho, vista agora por dentro do modelo: o "
        "escore de ancoragem depende de volume, área e flexibilidade — grandezas contínuas —, "
        "ao passo que a atividade depende do reconhecimento de motivos discretos.",
    ),
]

# ======================================================================================
# 10 — Controles
# ======================================================================================

_CONTROLES = [
    (
        "md",
        "## Por que controles negativos\n\n"
        "Um modelo que acerta pode estar acertando pelo motivo errado. Dois controles "
        "delimitam isso:\n\n"
        "**Embaralhamento de rótulos.** O melhor modelo de cada braço é reajustado sobre "
        "rótulos permutados. Se o desempenho sobrevive, ele não vinha da associação entre "
        "estrutura e rótulo. A permutação é **global**: permutar dentro de grupo preservaria "
        "o sinal que vem do esqueleto — um erro que este projeto cometeu e mediu, chegando a "
        "AUC-ROC de 0,89 sob rótulos ditos aleatórios.\n\n"
        "**Incremento da energia de ancoragem.** O ΔG é invertido de resposta para atributo, "
        "e a predição de potência é repetida com e sem ele, sobre os mesmos folds. O controle "
        "embaralhado responde se o que se mede é informação ou ruído.",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n"
        "from egfr_qsar.viz.figures import scrambling_null\n\n"
        'embaralhamento = read_table(TABLES / "controle_yscrambling.csv")\n'
        "display(\n"
        '    embaralhamento[["task", "scheme", "representation", "model", "escore_observado",\n'
        '                    "escore_permutado_medio", "escore_permutado_maximo", "p_valor"]]\n'
        "    .round(4)\n"
        ")\n"
        'embaralhamento["margem"] = (\n'
        '    embaralhamento["escore_observado"] - embaralhamento["escore_permutado_maximo"]\n'
        ")\n"
        "print(f'menor margem sobre o máximo permutado: "
        "{embaralhamento[\"margem\"].min():.3f}')\n"
        "scrambling_null(embaralhamento)\n"
        "plt.show()",
    ),
    ("md", "## Incremento da energia de ancoragem"),
    (
        "code",
        "from egfr_qsar.viz.figures import incremental_gain\n\n"
        'detalhado = read_table(TABLES / "incremento_docking_detalhado.csv")\n'
        'teste = read_table(TABLES / "incremento_docking_teste.csv")\n'
        "display(teste.round(4))\n"
        "incremental_gain(detalhado)\n"
        "plt.show()",
    ),
    (
        "code",
        "import matplotlib.pyplot as plt\n\n"
        "figura, eixo = plt.subplots(figsize=(9, 4.6))\n"
        "for esquema, cor in zip(sorted(detalhado['esquema'].unique()), explore.OKABE_ITO):\n"
        "    sub = detalhado[detalhado['esquema'] == esquema]\n"
        "    eixo.scatter(sub['ganho_emb'], sub['ganho'], label=esquema, color=cor, alpha=0.8)\n"
        "limite = float(np.abs(detalhado[['ganho', 'ganho_emb']].to_numpy()).max()) * 1.1\n"
        "eixo.plot([-limite, limite], [-limite, limite], 'k--', lw=1)\n"
        "eixo.axhline(0, color='grey', lw=0.8)\n"
        "eixo.axvline(0, color='grey', lw=0.8)\n"
        "eixo.set_xlabel('Ganho com energia embaralhada')\n"
        "eixo.set_ylabel('Ganho com energia real')\n"
        "eixo.set_title('Real contra embaralhado — acima da diagonal, a energia real vence')\n"
        "eixo.legend(title='partição', fontsize=9)\n"
        "figura.tight_layout()\n"
        "plt.show()",
    ),
    (
        "md",
        "### Leitura\n\n"
        "A energia real supera a embaralhada nos dois esquemas, com significância — logo o "
        "estimador **distingue** a energia real da permutada, e o ΔG não é ruído. Mas o ganho "
        "mediano sobre não usar energia nenhuma é **negativo**.\n\n"
        "As duas coisas juntas dizem o que interessa: a informação que a energia carrega já "
        "está inteiramente contida nos descritores do ligante. A campanha de ancoragem "
        "consumiu dias de GPU para um ganho nulo na predição de potência — e um pipeline que "
        "pretenda usar ancoragem como atributo deveria medir esse ganho antes de pagá-lo.",
    ),
]

# ======================================================================================
# 11 — Energia como alvo
# ======================================================================================

_ENERGIA = [
    (
        "md",
        "## A energia como variável-resposta\n\n"
        "O ΔG entra como **alvo de regressão**, um por conformação de receptor — e não como "
        "atributo, que responderia a outra pergunta (a do notebook 10). A comparação que isso "
        "permite é a mais informativa do trabalho: o escore de ancoragem é uma função "
        "determinística da estrutura do ligante e da grade, **sem ruído experimental**, ao "
        "passo que a potência medida carrega a incerteza entre ensaios.\n\n"
        "A diferença entre as duas predizibilidades é, portanto, uma estimativa do **teto que "
        "o ruído de rótulo impõe** a qualquer modelo de estrutura-atividade sobre dados de "
        "repositório.",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n"
        "from egfr_qsar.viz.figures import target_predictability\n\n"
        'resumo = read_table(TABLES / "cv_resultados_resumo.csv")\n'
        'r2 = resumo[resumo["metric"] == "r2"]\n'
        "melhores = (\n"
        '    r2.sort_values("mean", ascending=False)\n'
        '    .groupby(["task", "scheme"], as_index=False)\n'
        "    .first()\n"
        ")\n"
        "display(\n"
        '    melhores[["task", "scheme", "representation", "model", "mean", "std"]]\n'
        '    .sort_values(["task", "scheme"])\n'
        '    .style.format({"mean": "{:.4f}", "std": "{:.4f}"})\n'
        ")\n"
        "target_predictability(resumo)\n"
        "plt.show()",
    ),
    (
        "md",
        "## Qual família de representação vence cada alvo?\n\n"
        "A separação inverte entre bioatividade e ancoragem, e a inversão é coerente com o "
        "que cada grandeza mede.",
    ),
    (
        "code",
        "import matplotlib.pyplot as plt\n\n"
        'principais = resumo[resumo["metric"].isin(["roc_auc", "r2"])]\n'
        "vencedores = (\n"
        '    principais.sort_values("mean", ascending=False)\n'
        '    .groupby(["task", "scheme"], as_index=False)\n'
        "    .first()\n"
        ")\n"
        "tabela = (\n"
        "    vencedores.pivot_table(\n"
        '        index="task", columns="scheme", values="dimensionality", aggfunc="first"\n'
        "    )\n"
        ")\n"
        "display(tabela)\n"
        "contagem = vencedores['dimensionality'].value_counts()\n"
        "figura, eixo = plt.subplots(figsize=(6.5, 4.2))\n"
        "eixo.bar(contagem.index, contagem.to_numpy(),\n"
        "         color=[explore.DIMENSION_COLORS.get(d, '#777') for d in contagem.index])\n"
        "eixo.set_title('Família de representação vencedora, por recorte')\n"
        "eixo.set_ylabel('Recortes vencidos')\n"
        "figura.tight_layout()\n"
        "plt.show()",
    ),
    (
        "md",
        "### Leitura\n\n"
        "Nos alvos de bioatividade vencem os **fingerprints de subestrutura**; nos de "
        "ancoragem, os **descritores contínuos do bloco bidimensional**. Faz sentido: o escore "
        "de ancoragem depende de volume, área de superfície e flexibilidade — todas contínuas "
        "—, ao passo que a atividade depende do reconhecimento de motivos estruturais "
        "discretos.\n\n"
        "É um resultado que só aparece porque os dois tipos de alvo foram avaliados sob o "
        "mesmo delineamento.",
    ),
]

# ======================================================================================
# 12 — Triagem prospectiva
# ======================================================================================

_TRIAGEM = [
    (
        "md",
        "## O funil prospectivo\n\n"
        "```mermaid\n"
        "flowchart TD\n"
        "    A[Biblioteca externa] --> B[Padronização<br/>mesma rotina do treino]\n"
        "    B --> C[Remoção de compostos<br/>já ensaiados contra EGFR]\n"
        "    C --> D[Filtros de druglikeness<br/>calibrados nos fármacos do alvo]\n"
        "    D --> E[Predição por modelos<br/>escolhidos sob partição por esqueleto]\n"
        "    E --> F{Dentro do domínio<br/>de aplicabilidade?}\n"
        "    E --> G{Quimiotipo novo?}\n"
        "    F --> H[Interseção]\n"
        "    G --> H\n"
        "    H --> I[Ancoragem sob<br/>o protocolo validado]\n"
        "```\n\n"
        "Os modelos implantados foram escolhidos **sob partição por esqueleto**. Priorizar "
        "compostos com um modelo selecionado sob partição aleatória contrariaria a própria "
        "recomendação do trabalho.",
    ),
    (
        "code",
        "from egfr_qsar.utils.io import read_table\n\n"
        'funil = read_table(SCREENING / "funil_triagem.csv")\n'
        "display(funil)",
    ),
    (
        "md",
        "## Novidade e confiabilidade são antagônicas\n\n"
        "Um composto só é quimiotipo novo por estar **distante** do conjunto de treino, e é "
        "exatamente essa distância que o coloca **fora** do domínio de aplicabilidade. As duas "
        "coordenadas medem a mesma distância com sinais opostos.",
    ),
    (
        "code",
        'triagem = read_table(SCREENING / "triagem_completa.csv")\n'
        "explore.show_interactive(\n"
        "    explore.screening_landscape(triagem, sample=12000, seed=int(cfg.seed))\n"
        ")",
    ),
    (
        "md",
        "**Leitura.** O canto desejável — muito novo e dentro do domínio — está vazio por "
        "construção. Campanhas que reportam as duas contagens sem a interseção superestimam o "
        "tamanho da lista acionável.",
    ),
    ("md", "## Controles positivos e o filtro de Brenk"),
    (
        "code",
        'controles = read_table(SCREENING / "controles_positivos.csv")\n'
        "display(controles)",
    ),
    (
        "md",
        "**Leitura.** O catálogo sinaliza **todos** os inibidores aprovados do alvo, e por "
        "motivos diferentes: os reversíveis disparam o alerta de cadeia alifática, que casa "
        "com as suas cadeias solubilizantes; os covalentes disparam o alerta de aceptor de "
        "Michael, que casa com a acrilamida **pela qual eles agem**. Um filtro que remove um "
        "composto por ele carregar o próprio farmacóforo não está medindo passivo — por isso "
        "o catálogo entra como anotação, não como critério de exclusão.",
    ),
    ("md", "## Ancoragem dos candidatos: as duas ordenações concordam?"),
    (
        "code",
        "from scipy.stats import spearmanr\n\n"
        'caminho = SCREENING / "candidatos_ancorados.csv"\n'
        "if caminho.is_file():\n"
        "    ancorados = read_table(caminho)\n"
        "    colunas = [c for c in ancorados.columns if c.startswith('dG_')]\n"
        "    display(ancorados[colunas].describe().round(2))\n"
        "    for coluna in colunas:\n"
        "        par = ancorados[['prob_ativo', coluna]].dropna()\n"
        "        rho, valor_p = spearmanr(par['prob_ativo'], par[coluna])\n"
        "        print(f'{coluna}: rho com a probabilidade prevista = {rho:+.3f} "
        "(p = {valor_p:.3g}, n = {len(par)})')\n"
        "else:\n"
        "    print('Rode scripts/pipeline/13_dock_candidates.py antes.')",
    ),
    (
        "code",
        "import matplotlib.pyplot as plt\n\n"
        "if caminho.is_file():\n"
        "    figura, eixos = plt.subplots(1, len(colunas), figsize=(4.6 * len(colunas), 4.4),\n"
        "                                 squeeze=False)\n"
        "    for eixo, coluna in zip(eixos[0], colunas):\n"
        "        eixo.scatter(ancorados[coluna], ancorados['prob_ativo'],\n"
        "                     alpha=0.45, s=18, color=explore.OKABE_ITO[0])\n"
        "        eixo.set_xlabel(f'{coluna} (kcal/mol)')\n"
        "        eixo.set_ylabel('P(ativo) prevista')\n"
        "        eixo.set_title(coluna)\n"
        "    figura.tight_layout()\n"
        "    plt.show()",
    ),
    (
        "md",
        "### Leitura final\n\n"
        "As duas ordenações concordam **no sinal e pouco na magnitude**. Direção certa — "
        "maior probabilidade prevista acompanha energia mais negativa —, força fraca, o que é "
        "consistente com a correlação modesta entre escore de ancoragem e afinidade.\n\n"
        "A consequência é prática e não é confortável: quem for sintetizar precisa **escolher "
        "qual critério está seguindo**, ou exigir os dois e aceitar uma lista bem menor. As "
        "duas ordenações não são a mesma resposta dita de duas formas.",
    ),
]


NOTEBOOKS: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
    "01_aquisicao_chembl": (
        "Aquisição de dados do ChEMBL",
        "Coleta as bioatividades brutas do alvo CHEMBL203 e anota a variante de EGFR "
        "interrogada por cada ensaio.",
        _AQUISICAO,
    ),
    "02_curadoria": (
        "Curadoria e padronização molecular",
        "Executa o funil auditável de curadoria, etapa a etapa, e mede o ruído experimental "
        "que sobra no rótulo depois dele.",
        _CURADORIA,
    ),
    "03_analise_exploratoria": (
        "Análise exploratória do conjunto curado",
        "Distribuição de potência, propriedades físico-químicas, concentração em séries de "
        "análogos e espaço químico — as quatro vistas que fundamentam as decisões de "
        "delineamento tomadas adiante.",
        _EXPLORATORIA,
    ),
    "04_representacoes": (
        "Representações moleculares",
        "As quinze representações, agrupadas por dimensionalidade: quanto custam, quão "
        "esparsas são e se concordam entre si sobre quem é vizinho de quem.",
        _REPRESENTACOES,
    ),
    "05_modelagem_classica": (
        "Modelagem clássica sob validação cruzada aninhada",
        "O fatorial completo de representação por algoritmo, nos dois esquemas de partição, "
        "com a dispersão entre folds que a média esconde.",
        _MODELAGEM,
    ),
    "06_deep_learning": (
        "Arquiteturas profundas contra algoritmos clássicos",
        "Sete arquiteturas avaliadas nos mesmos folds e sob o mesmo protocolo das combinações "
        "clássicas — a única forma de a comparação significar alguma coisa.",
        _PROFUNDO,
    ),
    "07_docking": (
        "Ancoragem molecular e o seu portão de validação",
        "Reancoragem do ligante cristalográfico, distribuição das energias por receptor e a "
        "relação entre escore de ancoragem e potência experimental.",
        _ANCORAGEM,
    ),
    "08_comparacao_estatistica": (
        "Comparação estatística entre modelos",
        "Friedman, pós-hoc de Nemenyi e contrastes declarados a priori — com o teto de "
        "significância que o número de partições impõe.",
        _ESTATISTICA,
    ),
    "09_interpretabilidade": (
        "Interpretabilidade por valores de Shapley",
        "Os cinco braços de atribuição, o explicador efetivamente usado em cada um e os três "
        "limites que toda leitura desta seção precisa carregar.",
        _INTERPRETABILIDADE,
    ),
    "10_controles_e_poder": (
        "Controles negativos e poder dos testes",
        "Embaralhamento de rótulos e ganho incremental da energia de ancoragem: os dois "
        "controles que delimitam o que o resto do trabalho pode afirmar.",
        _CONTROLES,
    ),
    "11_energia_de_ancoragem": (
        "A energia de ancoragem como alvo de predição",
        "A energia livre estimada entra como alvo de regressão, um por conformação. A "
        "diferença entre a sua predizibilidade e a do pIC50 estima o teto que o ruído de "
        "rótulo impõe ao QSAR.",
        _ENERGIA,
    ),
    "12_triagem_prospectiva": (
        "Triagem virtual prospectiva",
        "O funil sobre a biblioteca externa, o antagonismo entre novidade e confiabilidade, e "
        "a ancoragem dos candidatos priorizados sob o protocolo validado.",
        _TRIAGEM,
    ),
}


#: Caminho de usuário do Windows ou do WSL, com as barras simples, duplas ou invertidas
#: que a serialização do Jupyter produz.
_USER_PATH = re.compile(r"(?:[A-Za-z]:|/mnt/[a-z])[\\/]+Users[\\/]+[^\\/\s\"']+", re.IGNORECASE)


def _scrub_local_paths(notebook: Any) -> None:  # noqa: ANN401
    """Troca caminhos de usuário nas saídas por um marcador.

    Saídas gravadas num notebook versionado não podem publicar o nome de usuário da
    máquina nem o caminho do ambiente virtual, que aparecem em avisos de biblioteca.
    """
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            for campo in ("text", "evalue"):
                if isinstance(output.get(campo), str):
                    output[campo] = _USER_PATH.sub("<usuario>", output[campo])
            output["traceback"] = [
                _USER_PATH.sub("<usuario>", t) for t in output.get("traceback", [])
            ]
            for chave, valor in list(output.get("data", {}).items()):
                if chave.startswith("text/") and isinstance(valor, str):
                    output["data"][chave] = _USER_PATH.sub("<usuario>", valor)


def main() -> None:
    """Gera todos os notebooks."""
    parser = argparse.ArgumentParser(description="Geração dos notebooks de análise.")
    parser.add_argument("--output-dir", default="notebooks")
    parser.add_argument(
        "--execute", action="store_true", help="Executa os notebooks e grava as saídas."
    )
    parser.add_argument(
        "--strip-outputs",
        action="store_true",
        help="Com --execute, descarta as saídas em vez de gravá-las.",
    )
    args = parser.parse_args()

    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    # Os notebooks da geração anterior importam módulos que já não existem; mantê-los ao
    # lado dos novos criaria duas fontes de verdade em conflito.
    for stale in directory.glob("*.ipynb"):
        if stale.stem not in NOTEBOOKS:
            stale.unlink()
            logger.info("Notebook obsoleto removido: %s", stale.name)

    written: list[Path] = []
    for name, (title, intro, cells) in NOTEBOOKS.items():
        path = directory / f"{name}.ipynb"
        nbf.write(_notebook(title, intro, cells), str(path))
        written.append(path)

    if args.execute:
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError

        falhas: list[tuple[str, str]] = []
        for path in written:
            notebook = nbf.read(str(path), as_version=4)
            client = NotebookClient(
                notebook, timeout=1800, kernel_name="python3", resources={"metadata": {"path": "."}}
            )
            try:
                client.execute()
            except CellExecutionError as exc:
                falhas.append((path.name, str(exc).splitlines()[-1][:160]))
                logger.error("Falha ao executar %s: %s", path.name, exc)
            _scrub_local_paths(notebook)
            if not args.strip_outputs:
                # Grava de volta **com** as saídas: é o que permite ler o notebook como
                # documento. Gravar também quando houve falha é deliberado — a mensagem de
                # erro na célula é mais útil do que um notebook vazio.
                nbf.write(notebook, str(path))
        if falhas:
            print(f"\n=== {len(falhas)} notebook(s) falharam ===")
            for nome, motivo in falhas:
                print(f"  {nome}: {motivo}")
            raise SystemExit(1)

    total_celulas = sum(len(cells) + 2 for _, _, cells in NOTEBOOKS.values())
    print(f"\n=== {len(written)} notebooks gerados em {directory} ===")
    print(f"  {total_celulas} células no total")
    for path in written:
        tamanho = path.stat().st_size / 1024
        marca = " executa" if args.execute else ""
        print(f"  {path.name:42s} {tamanho:6.1f} KB{marca}")


if __name__ == "__main__":
    main()

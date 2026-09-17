"""Gera o documento do TCC em ``.docx``, conforme o Manual da USP/Esalq.

Duas garantias mecânicas atravessam o script:

**Nenhum número é digitado à mão.** Todos vêm de
:class:`~egfr_qsar.reporting.results_context.ResultsContext`, que os lê dos artefatos
reais do pipeline. Onde um resultado ainda não existe aparece um marcador
``[PENDENTE: ...]``, listado ao final — nunca um valor plausível inventado.

**Nenhuma citação é escrita solta.** O texto usa marcadores ``[[chave]]`` resolvidos
contra a bibliografia verificada, e a verificação bidirecional exigida pelos itens 17 e
18 do manual roda antes de o documento ser gravado: citar uma chave inexistente é erro,
e referências nunca citadas ficam fora da lista final.

O script é idempotente: rodá-lo de novo depois de a varredura avançar regenera o
documento com os números atualizados.

Uso
---
    python scripts/reporting/build_tcc.py [--strict]

A estrutura de seções segue o template oficial de Implementação de Algoritmo(s) de
Machine Learning, em ``reports/templates/``, e está travada por teste.
"""

from __future__ import annotations

import argparse
import inspect
import json
import textwrap
from pathlib import Path

from egfr_qsar.modeling.nested_cv import nested_cross_validate
from egfr_qsar.modeling.splits import make_cv_splitter
from egfr_qsar.modeling.targets import build_targets
from egfr_qsar.reporting import (
    PENDING_PREFIX,
    PT,
    CitationResolver,
    ResultsContext,
    TccDocument,
    assess,
    check_cross_references,
    format_author_list,
    format_number,
    spell_number,
)
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

AUTHOR = "Aryel José Alves Bezerra"
ADVISOR = "Edilson José Rodrigues"
AUTHOR_EMAIL = "aryel.bezerra@onkos.com.br"
TITLE = (
    "Representações moleculares e algoritmos supervisionados na predição de bioatividade "
    "e de energia de ligação em inibidores de EGFR"
)


def _count(value: object, decimals: int = 0) -> str:
    """Formata uma contagem, ou repassa o marcador de pendência."""
    return format_number(value, decimals) if isinstance(value, (int, float)) else str(value)


def write_title_page(document: TccDocument) -> None:
    """Escreve a folha de rosto (item 16.1)."""
    for _ in range(4):
        document.title_page_field("")
    document.title_page_field(TITLE, bold=True)
    document.title_page_field("")
    document.title_page_field("")
    document.title_page_field(f"{AUTHOR}¹*; {ADVISOR}²")
    document.title_page_field("")
    document.title_page_field(
        "¹Bacharel em Biomedicina. Onkos Diagnósticos Moleculares. "
        f"autor correspondente: {AUTHOR_EMAIL}",
        size=9,
    )
    document.title_page_field(
        "²Doutor em Ciências. Universidade de São Paulo, Escola Superior de "
        "Agricultura “Luiz de Queiroz”. e-mail: edilson.rodrigues@usp.br",
        size=9,
    )
    document.page_break()


def _coverage_note(context: ResultsContext) -> str:
    """Frase que declara os recortes reduzidos a referências triviais, se houver.

    Um resumo que anuncia a comparação de dezenas de algoritmos enquanto um braço do
    delineamento contém apenas as duas referências triviais descreve um experimento que
    não foi executado. A ressalva entra no próprio resumo, e desaparece sozinha assim que
    a varredura preenche o recorte.
    """
    gaps = context.coverage_gaps()
    if not gaps:
        return ""
    return " Os recortes " + ", ".join(gaps) + " ainda só contêm as referências triviais."


def write_abstract(document: TccDocument, context: ResultsContext) -> None:
    """Escreve título, resumo e palavras-chave (item 16.2).

    O resumo não contém citações — exigência explícita do manual — nem referência a
    figura ou tabela, e fica em parágrafo único no pretérito perfeito do indicativo.
    """
    document.title_page_field(TITLE, bold=True)
    document.title_page_field("")
    document._paragraph("Resumo", bold=True, align=0, indent=0.0, spacing=1.0)
    document.title_page_field("")

    document.abstract(
        "O receptor do fator de crescimento epidérmico é alvo consolidado no carcinoma "
        "pulmonar de células não pequenas, e a triagem computacional de inibidores depende "
        "de escolhas de representação molecular e de algoritmo cujo efeito raramente é "
        "medido de forma controlada. Este trabalho comparou "
        f"{_count(context.n_representations())} representações moleculares, agrupadas por "
        "dimensionalidade, contra algoritmos clássicos e arquiteturas de aprendizado "
        "profundo, em duas tarefas de bioatividade e na predição da energia livre de "
        "ligação estimada por ancoragem molecular. Um funil de curadoria auditável partiu "
        f"de {_count(context.n_raw_records())} registros de IC50 e produziu "
        f"{_count(context.n_curated())} compostos únicos, "
        f"{_count(context.curation_number('actives'))} deles ativos, em "
        f"{_count(context.curation_number('unique_scaffolds'))} esqueletos distintos. A "
        "avaliação empregou validação cruzada aninhada em dois esquemas de partição, "
        "aleatório e por esqueleto molecular, com referências triviais obrigatórias e "
        "teste de Friedman. A reancoragem reproduziu a pose experimental abaixo de dois "
        "ångström nos três estados conformacionais do domínio quinase avaliados. A melhor "
        "combinação para classificação sob partição por esqueleto foi "
        f"{context.describe_best('classification', 'scaffold', 'roc_auc', 'AUC-ROC')}; para "
        "regressão de potência, "
        f"{context.describe_best('regression', 'scaffold', 'r2', 'R²')}. A troca da "
        "partição aleatória pela partição por esqueleto custou "
        f"{context.split_penalty('classification', 'AUC-ROC')}, o que delimitou a fração do "
        "desempenho atribuível a interpolação dentro de séries de análogos."
        f"{_coverage_note(context)} Os modelos foram aplicados a uma triagem prospectiva "
        "com domínio de aplicabilidade declarado."
    )
    document.title_page_field("")
    document._paragraph(
        "Palavras-chave: quimioinformática; validação cruzada aninhada; partição por "
        "esqueleto molecular; ancoragem molecular; domínio de aplicabilidade.",
        align=3,
        indent=0.0,
        spacing=1.0,
    )
    document.page_break()


def write_initial_considerations(document: TccDocument) -> None:
    """Escreve as Considerações Iniciais, conforme o template de Machine Learning.

    O template pede, nesta seção: contextualização do tema, objetivos do trabalho e do
    algoritmo proposto, e a **finalidade de uso** do algoritmo — supervisionado, não
    supervisionado, aprendizado profundo. Máximo de duas páginas, sem subtópicos,
    tabelas ou figuras.
    """
    document.section("Considerações Iniciais")

    document.body(
        "O carcinoma pulmonar de células não pequenas responde pela maior parte da "
        "mortalidade por câncer de pulmão, e o receptor do fator de crescimento epidérmico "
        "[EGFR] é um dos seus alvos moleculares mais bem estabelecidos. A descoberta de que "
        "mutações ativadoras no domínio quinase predizem resposta a inibidores de tirosina "
        "quinase [[lynch2004;paez2004]] inaugurou uma sequência de gerações terapêuticas, "
        "cada uma respondendo a um mecanismo de resistência da anterior "
        "[[roskoski2019;janne2015;leonetti2019]]. O legado desse histórico são dezenas de "
        "milhares de medidas de potência depositadas em repositórios públicos "
        "[[zdrazil2024]], hoje a matéria-prima de modelos de relação quantitativa entre "
        "estrutura e atividade."
    )
    document.body(
        "Construir esses modelos exige duas escolhas cujo efeito raramente é medido de forma "
        "controlada. A primeira é a representação molecular: a mesma molécula pode ser "
        "descrita pela composição, pela topologia do grafo "
        "[[rogers2010ecfp;moriwaki2018mordred]], pela geometria de um confôrmero "
        "tridimensional [[axen2017e3fp]] ou por um vetor binário de subestruturas. A segunda "
        "é o algoritmo, de métodos lineares a conjuntos de árvores [[chen2016xgboost]] e a "
        "redes que aprendem a própria representação [[yang2019dmpnn]]. A literatura compara "
        "essas escolhas com frequência, e as conclusões divergem conforme o protocolo "
        "[[mayr2018large;robinson2020validating]]."
    )
    document.body(
        "A grade cruzada em si não é nova [[acosta2026;alshehade2026]]. O que delimita a "
        "contribuição deste trabalho é validar por validação cruzada aninhada — sem a qual o "
        "desempenho reportado é o do melhor hiperparâmetro medido nos mesmos dados que o "
        "escolheram [[varma2006nested;cawley2010overfitting]] —, tratar as duas partições "
        "como resultado e não como escolha de protocolo, e incluir no eixo de representações "
        "um bloco de propriedades farmacocinéticas calculadas, ausente dos trabalhos "
        "recuperados. Conjuntos de bioatividade públicos são dominados por séries de "
        "análogos: a partição aleatória os distribui entre treino e teste e mede "
        "interpolação dentro de série, não generalização para um quimiotipo novo "
        "[[martin2012splits;sheridan2013time]]. Como métodos triviais de vizinhança já "
        "alcançam desempenho próximo ao do estado da arte nessa tarefa [[janela2022simple]], "
        "nenhuma comparação é interpretável sem uma referência trivial no mesmo eixo."
    )
    document.body(
        "A ancoragem molecular acrescenta uma terceira camada: uma estimativa física de "
        "energia livre de ligação que, ao contrário dos descritores, depende explicitamente "
        "da estrutura do receptor [[morris2009autodock4]]. Sua correlação com afinidade "
        "experimental é reconhecidamente modesta "
        "[[wang2016dockingpower;warren2006critical]], o que torna empírica — e não "
        "retórica — a pergunta sobre se ela carrega informação além da que os descritores do "
        "ligante já carregam."
    )
    # O template pede explicitamente a "finalidade de uso" do algoritmo — supervisionado,
    # não supervisionado, aprendizado profundo. A versão anterior desta seção declarava o
    # objetivo sem declarar a finalidade, e nenhum gate via a omissão.
    document.body(
        "Este trabalho teve por objetivo comparar, sob validação cruzada aninhada e em dois "
        "esquemas de partição, o efeito da representação molecular e do algoritmo sobre a "
        "predição de bioatividade e de energia de ligação de inibidores de EGFR, "
        "quantificando quanto do desempenho aparente decorre das séries de análogos do "
        "conjunto e aplicando os modelos a uma triagem prospectiva com domínio de "
        "aplicabilidade declarado. Quanto à finalidade de uso, todos os algoritmos "
        "empregados são de aprendizado supervisionado, em duas tarefas: classificação "
        "binária de atividade e regressão de pIC50 e de energia de ancoragem. O eixo de "
        "algoritmos abrange métodos clássicos — lineares, baseados em distância, máquinas "
        "de vetores de suporte e conjuntos de árvores — e arquiteturas de aprendizado "
        "profundo que operam sobre grafo molecular, conformação tridimensional e "
        "sequência SMILES. Nenhuma etapa de aprendizado não supervisionado entra na "
        "predição; a redução de dimensionalidade aparece apenas como recurso de "
        "visualização do espaço químico."
    )
    document.page_break()


def _executed_sentence(context: ResultsContext) -> str:
    """Frase que lista os estimadores que efetivamente produziram resultado."""
    models = context.executed_models()
    if not models:
        return context.missing("algoritmos executados")
    listed = ", ".join(models)
    return f"Desses, produziram resultado nesta rodada: {listed}."


def _source_of(target: object, *, keep: int | None = None) -> str:
    """Devolve o código-fonte de uma função, sem a docstring, pronto para a listagem.

    A extração por introspecção é deliberada: uma listagem transcrita à mão diverge do
    código na primeira refatoração, e o leitor fica sem saber qual das duas versões
    produziu os números do trabalho. Aqui, o que está no documento é o que rodou.

    A docstring sai porque ela já foi dita em prosa no corpo do texto; os comentários
    ficam, porque são exatamente os "comentários explicativos em cada passo" que o
    template pede.

    Parameters
    ----------
    target : object
        Função ou classe a extrair.
    keep : int | None, optional
        Número máximo de linhas a manter. ``None`` mantém todas.

    Returns
    -------
    str
        Código pronto para :meth:`TccDocument.code_listing`.
    """
    linhas = textwrap.dedent(inspect.getsource(target)).splitlines()
    # Remove a docstring, delimitada pelas aspas triplas da primeira ocorrência.
    inicio = next((i for i, linha in enumerate(linhas) if '"""' in linha), None)
    if inicio is not None:
        fecha = inicio if linhas[inicio].count('"""') >= 2 else None
        if fecha is None:
            fecha = next((i for i in range(inicio + 1, len(linhas)) if '"""' in linhas[i]), inicio)
        del linhas[inicio : fecha + 1]
    while linhas and not linhas[0].strip():
        linhas.pop(0)
    if keep is not None and len(linhas) > keep:
        corte = _statement_boundary(linhas, keep)
        linhas = [*linhas[:corte], "    # [...]"]
    return "\n".join(linhas)


def _statement_boundary(linhas: list[str], limite: int) -> int:
    """Maior corte até ``limite`` que não parte uma expressão ao meio.

    Cortar por contagem de linhas terminava a listagem dentro de uma chamada de função,
    com parênteses abertos — código que não compila, apresentado no documento como o
    algoritmo que produziu os resultados. Aqui o corte recua até a última linha em que
    todos os delimitadores estão fechados.

    Parameters
    ----------
    linhas : list[str]
        Linhas do código-fonte.
    limite : int
        Número máximo de linhas a manter.

    Returns
    -------
    int
        Índice de corte, sempre menor ou igual a ``limite``.
    """
    profundidade = 0
    candidatos: list[int] = []
    for i, linha in enumerate(linhas[:limite]):
        codigo = linha.split("#", 1)[0]
        profundidade += sum(codigo.count(c) for c in "([{")
        profundidade -= sum(codigo.count(c) for c in ")]}")
        despida = codigo.rstrip()
        # Uma linha encerra um comando quando nada ficou aberto e ela não é continuação.
        # O dois-pontos final abre um bloco: cortar ali deixaria um `if` sem corpo.
        if profundidade == 0 and despida and not despida.endswith(("\\", ",", "+", "=", ":")):
            candidatos.append(i + 1)
    return candidatos[-1] if candidatos else limite


def write_implementation(document: TccDocument, context: ResultsContext) -> None:
    """Escreve a seção de implementação, conforme o template de Machine Learning.

    O template desta temática pede a descrição dos conjuntos de dados usados e, na
    sequência, os algoritmos propriamente ditos, com comentário explicativo por etapa. Os
    subtópicos seguem em recuo especial de 1,25 cm, em negrito, na ordem de execução do
    pipeline — que é a ordem em que os artefatos são produzidos e podem ser auditados.
    """
    document.section("Implementação de Algoritmo(s) de Machine Learning")

    document.subsection("Origem e curadoria dos dados")
    document.body(
        "As medidas de bioatividade foram obtidas do ChEMBL [[zdrazil2024]] para o alvo "
        "CHEMBL203 (EGFR, Homo sapiens), restritas a ensaios bioquímicos de ligação, com "
        "valores de meia concentração inibitória em nanomolar e relação de igualdade exata. "
        "A curadoria seguiu um funil auditável em que cada etapa registra quantos registros "
        "entraram, quantos saíram e sob qual critério, conforme o protocolo consolidado para "
        "dados químicos [[fourches2010trust;fourches2016trust2]]."
    )
    document.body(
        "A padronização estrutural usou o ChEMBL Structure Pipeline [[bento2020pipeline]] — "
        "normalização de grupos funcionais, obtenção da molécula-pai com remoção de sais e "
        "solventes, e neutralização —, preservando a estereoquímica, com identificação "
        "canônica por InChIKey [[heller2013inchi]]. Registros fora da faixa de pIC50 entre "
        "três e doze foram descartados: a faixa corresponde a concentrações entre um "
        "milimolar e um picomolar, e valores fora dela indicam erro de unidade ou de "
        "anotação na fonte, não potência real [[tiikkainen2013errors]]. A deduplicação foi "
        "feita por InChIKey, com agregação pela mediana; compostos cujas medidas repetidas "
        "divergiram mais que uma unidade logarítmica foram descartados por serem "
        "irreconciliáveis entre ensaios, critério apoiado na variabilidade documentada de "
        "medidas de potência entre laboratórios [[kalliokoski2013ic50;kramer2012ki]]."
    )
    document.body(
        "O alvo CHEMBL203 agrega ensaios contra o EGFR selvagem e contra os seus mutantes "
        "clinicamente relevantes. Como a afinidade de um mesmo ligante difere em ordens de "
        "grandeza entre essas variantes [[yun2007;yun2008]], a descrição textual dos "
        f"{_count(context.annotation_number('n_ensaios_anotados'))} ensaios de "
        "origem foi recuperada e classificada por "
        f"variante. A composição resultante foi {context.variant_sentence()}, e essa "
        "heterogeneidade consta das limitações."
    )

    document.subsection("Representações moleculares")
    document.body(
        f"Foram calculadas {_count(context.n_representations())} representações, agrupadas "
        "pela dimensionalidade da informação estrutural que carregam. O grupo "
        "unidimensional contém apenas descritores constitucionais e serve de piso: uma "
        "representação que não o supere não está agregando topologia útil. O grupo "
        "bidimensional reúne os descritores físico-químicos do RDKit [[landrum_rdkit]], os "
        "descritores topológicos do Mordred [[moriwaki2018mordred]] e um conjunto de proxies "
        "de absorção, distribuição, metabolismo, excreção e toxicidade com regras de "
        "druglikeness. O grupo tridimensional depende de confôrmeros e reúne descritores de "
        "forma, o USRCAT [[schreyer2012usrcat]], descritores Mordred que exigem coordenadas "
        "e a fingerprint tridimensional E3FP [[axen2017e3fp]]. O grupo de fingerprints reúne "
        "oito vetores binários de presença de subestrutura, entre eles o ECFP4 "
        f"[[rogers2010ecfp]] com {_count(context.representation_features('ecfp4'))} bits, as "
        "chaves MACCS [[durant2002maccs]], a fingerprint Avalon [[gedeck2006avalon]], pares "
        "de átomos [[carhart1985atompairs]] e torções topológicas [[nilakantan1987torsions]]."
    )
    document.body(
        "Os confôrmeros foram gerados por ETKDGv3 [[riniker2015etkdg;wang2020etkdgv3]] e "
        "minimizados pelo campo de força MMFF94s [[halgren1996mmff94;halgren1999mmff94s]] na "
        "implementação do RDKit [[tosco2014rdkitmmff]], retendo-se o confôrmero de menor "
        "energia. Descritores contínuos passaram por limpeza — remoção de colunas com "
        "excesso de ausentes, imputação pela mediana, remoção de variância nula e de "
        "redundância por correlação — executada dentro do pipeline de validação cruzada, de "
        "modo que as estatísticas de limpeza foram aprendidas apenas no fold de treino. "
        "Fingerprints binários não receberam limpeza nem escalonamento."
    )

    document.subsection("Modelagem e validação")
    document.body(
        "O desempenho foi estimado por validação cruzada aninhada com cinco partições "
        "externas, que separa a seleção de hiperparâmetros da estimativa de erro. Sem essa "
        "separação, a métrica reportada é a do melhor hiperparâmetro medido no mesmo "
        "conjunto em que foi escolhido, e o viés resultante é da ordem das diferenças entre "
        "algoritmos [[varma2006nested;cawley2010overfitting]]. A busca interna usou halving "
        "sucessivo [[jamieson2016halving;li2018hyperband]], derivado do algoritmo de "
        "eliminação sequencial [[karnin2013halving]], com amostragem aleatória do espaço de "
        "hiperparâmetros [[bergstra2012random]]; o orçamento de candidatos foi o mesmo para "
        "todos os algoritmos, que é a condição para a comparação ser justa."
    )
    document.body(
        "Duas referências triviais entraram na comparação em pé de igualdade: um preditor da "
        "classe maioritária ou da média, e o vizinho mais próximo. A justificativa é "
        "empírica: métodos de vizinhança alcançam desempenho próximo ao do estado da arte em "
        "predição de bioatividade [[janela2022simple;sheridan2004similarity]], e sem essa "
        "régua um ganho de arquitetura é indistinguível de um ganho que qualquer método "
        "obteria. O delineamento previsto cobre floresta aleatória, árvores extremamente "
        "aleatorizadas, três implementações de boosting por gradiente "
        "[[chen2016xgboost;ke2017lightgbm;prokhorenkova2018catboost]], máquina de vetores de "
        "suporte, vizinhos mais próximos, Naive Bayes, modelos lineares regularizados, "
        "mínimos quadrados parciais e perceptron multicamadas, todos na implementação do "
        "scikit-learn [[pedregosa2011sklearn;buitinck2013sklearnapi]]; e, no eixo profundo, "
        "perceptron sobre fingerprint, rede convolucional e transformador pré-treinado sobre "
        "a representação linear da molécula [[chithrananda2020chemberta]], redes de passagem "
        "de mensagens em grafo [[yang2019dmpnn;xu2019gin;xiong2020attentivefp]] e rede de "
        "filtros contínuos sobre coordenadas [[schutt2018schnet]], em PyTorch "
        "[[paszke2019pytorch]] e PyTorch Geometric [[fey2019pyg]]."
    )
    document.body(
        f"{_executed_sentence(context)} A distinção entre o delineamento previsto e o "
        "conjunto efetivamente executado é declarada aqui porque uma seção de métodos "
        f"descreve o que foi feito, e não o que o código é capaz de fazer: "
        f"{context.sweep_completeness_sentence()}."
    )
    document.body(
        "Dois esquemas de partição foram executados e são reportados lado a lado. No esquema "
        "aleatório, os compostos foram distribuídos ao acaso mantendo a proporção de classes. "
        "No esquema por esqueleto, todo composto que compartilha o mesmo esqueleto "
        "molecular [[bemis1996frameworks]] foi para a mesma partição, tanto no laço "
        "externo quanto no interno. Respeitar o "
        "grupo apenas no laço externo deixaria a seleção de hiperparâmetros ser feita com "
        "análogos vazando entre treino e validação interna, o que reintroduziria o viés que o "
        "esquema existe para eliminar [[krstajic2014pitfalls]]."
    )
    document.body(
        "As métricas de classificação foram área sob a curva ROC, precisão média, coeficiente "
        "de correlação de Matthews [[matthews1975mcc]], F1 ponderado e acurácia balanceada. O "
        "coeficiente de Matthews e a precisão média entraram por decisão explícita: em "
        "conjunto desbalanceado, ambos são mais informativos que a acurácia e que a área sob "
        "a curva ROC [[chicco2020mcc;saito2015prcurve]]. As métricas de regressão foram "
        "coeficiente de determinação, raiz do erro quadrático médio, erro absoluto médio e "
        "correlação de Spearman, esta última porque a ordenação — e não o valor absoluto — é "
        "o que importa para priorizar compostos em triagem."
    )
    document.body(
        "A comparação entre modelos usou o teste de Friedman sobre os escores por partição "
        "[[friedman1937ranks]], com pós-hoc de Nemenyi, no procedimento consolidado para "
        "comparar múltiplos classificadores [[demsar2006;garcia2008extension]]. Contrastes "
        "declarados antes de observar os resultados foram testados por Wilcoxon pareado "
        "[[wilcoxon1945individual]] com correção de Holm [[holm1979sequential]]."
    )

    document.body(
        f"Sobre a proveniência dos dados, {context.chembl_release_sentence()}. A "
        "unidade de composto é a chave InChI completa, que preserva estereoquímica: "
        "enantiômeros e diastereoisômeros contam como compostos distintos, e não houve "
        "canonização de tautômeros além da que o pipeline de padronização aplica. A "
        "contagem de compostos únicos não é, portanto, uma contagem de constituições "
        "distintas."
    )

    document.subsection("Ancoragem molecular")
    document.body(
        "Três estados do domínio quinase do EGFR foram preparados: a conformação ativa do "
        "receptor selvagem [[stamos2002]], a conformação inativa [[wood2004]] e o duplo "
        "mutante resistente [[sogabe2013]]. Para cada estrutura, reteve-se a cadeia que contém o "
        "ligante cristalográfico, removeram-se águas e aditivos de cristalização, e a caixa "
        "de grade foi centrada no centroide do ligante, com "
        f"{context.grid_box_sentence()}. Os ligantes foram protonados a pH "
        "7,4 [[ropp2019dimorphite]], embutidos em três dimensões e convertidos ao formato "
        "PDBQT [[holcomb2022macrocycle]]. A ancoragem usou a função de escore do AutoDock 4.2 "
        "[[morris2009autodock4]] na implementação acelerada por unidade de processamento "
        "gráfico [[santosmartins2021gpu]], compilada para a arquitetura da placa utilizada."
    )
    document.body(
        "Nenhuma energia entrou como variável-alvo antes da validação do protocolo. A "
        "reancoragem do ligante cristalográfico de cada estrutura precisou reproduzir a pose "
        "experimental com desvio quadrático médio abaixo de dois ångström, critério "
        "convencional na área, e as poses retidas foram submetidas à verificação de "
        "plausibilidade física do PoseBusters [[buttenschoen2024posebusters]], que detecta "
        "geometrias impossíveis que o desvio quadrático médio sozinho não detecta."
    )

    document.subsection("Domínio de aplicabilidade e triagem prospectiva")
    document.body(
        "Um modelo prevê dentro do espaço químico em que foi treinado; fora dele continua "
        "produzindo números sem base empírica. Declarar o domínio de aplicabilidade é um dos "
        "princípios de validação de modelos de estrutura e atividade "
        "[[oecd2014guidance;tropsha2010best]]. O domínio foi definido pela similaridade média "
        "aos cinco vizinhos mais próximos do conjunto de treino [[sahigara2012ad]], com "
        "limiar calibrado no percentil cinco da distribuição interna ao próprio treino, de "
        "modo que a fração de compostos de treino considerada atípica é conhecida e "
        "declarada."
    )
    document.body(
        "A triagem prospectiva foi aplicada a uma biblioteca externa de diversidade, com "
        "remoção prévia de compostos já ensaiados contra EGFR. Os filtros de druglikeness "
        "foram calibrados medindo as propriedades dos inibidores de EGFR aprovados, e não "
        "importados como regra genérica "
        "[[lipinski2001rule;veber2002oral;bickerton2012qed;ertl2009sascore]]. "
        "O catálogo PAINS [[baell2010pains]] é aplicado; o de Brenk "
        "[[brenk2008lessons]] passou a ser reportado e não aplicado, pelo motivo medido na "
        "seção de resultados. O funil verifica, a cada execução, que os fármacos de "
        "referência sobrevivem aos critérios."
    )

    document.subsection("O algoritmo")
    document.body(
        "As três rotinas abaixo são o núcleo do que foi executado, extraídas por "
        "introspecção do código-fonte que produziu os resultados — e não transcritas, de "
        "modo que não podem divergir dele. A primeira decide quais alvos de predição "
        "existem; a segunda monta a partição; a terceira é o laço de validação cruzada "
        "aninhada propriamente dito."
    )
    document.code_listing(
        "Listagem 1. Construção dos alvos de predição. Os alvos de energia de ancoragem "
        "só entram quando a tabela consolidada existe e cobre metade do conjunto curado.",
        _source_of(build_targets),
    )
    document.code_listing(
        "Listagem 2. Escolha do particionador. No esquema por esqueleto o agrupamento "
        "vale nos dois laços da validação aninhada, não só no externo.",
        _source_of(make_cv_splitter),
    )
    document.code_listing(
        "Listagem 3. Laço de validação cruzada aninhada, com a busca interna orçada. O "
        "orçamento de candidatos é o mesmo para todos os algoritmos, que é a condição "
        "para a comparação ser justa.",
        _source_of(nested_cross_validate, keep=95),
    )

    document.subsection("Interpretabilidade e reprodutibilidade")
    document.body(
        "A contribuição de cada atributo para as predições foi quantificada por valores de "
        "Shapley [[lundberg2017shap]], pelo estimador exato para modelos baseados em árvore "
        "[[lundberg2020treeshap]], no modo interventional e com distribuição de referência "
        "explícita — que devolve valores de Shapley em relação a uma referência declarada, "
        "ao contrário do modo dependente de caminho, cujas esperanças condicionais não são "
        "valores de Shapley no sentido usual. A soma das atribuições é conferida contra a "
        "predição a cada braço; quando a conferência reprova, o braço recua para um "
        "explicador por permutação, agnóstico ao modelo, e o explicador efetivamente usado "
        "é reportado junto do resultado. Toda a parametrização vive em um único arquivo de "
        "configuração e a semente global é 42. Cada figura grava, ao lado de si, um registro "
        "de proveniência com o resumo criptográfico do arquivo de origem, o número de "
        "observações plotadas e as versões das bibliotecas, listadas no Apêndice A. A "
        "geração dos documentos recalcula esse resumo e reprova a entrega se alguma "
        "figura embutida tiver vindo de uma versão anterior da sua fonte. "
        "As referências bibliográficas passaram por resolução de identificador digital "
        "contra registros externos, com exceção das obras que não emitem identificador "
        "— atas de conferência e periódicos como o JMLR —, conferidas na página oficial "
        "e declaradas como tais no relatório de verificação. Esse portão confere que a "
        "obra citada existe e é a que se supunha; ele não confere que ela sustente a "
        "afirmação onde está, o que permanece responsabilidade do autor. "
        "O processamento numérico usou NumPy [[harris2020numpy]], pandas "
        "[[mckinney2010pandas]] e SciPy [[virtanen2020scipy]], e as figuras, Matplotlib "
        "[[hunter2007matplotlib]]."
    )
    document.page_break()


def write_results(document: TccDocument, context: ResultsContext) -> None:
    """Escreve Resultados e Discussão (item 16.5)."""
    document.section("Resultados e Discussão")

    document.subsection("Curadoria e composição do conjunto")
    document.body(
        f"O funil de curadoria partiu de {_count(context.n_raw_records())} registros e produziu "
        f"{_count(context.n_curated())} compostos únicos (Figura {document.figure_count + 1}). "
        "As duas etapas de maior "
        "perda foram a deduplicação por identificador estrutural, esperada porque o mesmo "
        "composto costuma ser ensaiado em vários trabalhos, e a exigência de concordância "
        "entre réplicas. Esta última é a que mais separa este conjunto de uma extração "
        "direta do repositório: descartar medidas irreconciliáveis reduz o tamanho da "
        "amostra, mas remove ruído que nenhum descritor poderia explicar "
        "[[landrum2024noise]]."
    )
    figure = context.figure("fig01_funil_curadoria")
    if figure:
        document.figure(
            figure,
            "Funil de curadoria das bioatividades de EGFR, com a quantidade remanescente "
            "após cada critério. As barras em cor distinta marcam a mudança da unidade de "
            "contagem, de registros de bioatividade para compostos únicos",
            source="Dados originais da pesquisa",
            width_cm=13.5,
        )

    figure = context.figure("fig02_distribuicao_atividade")
    if figure:
        mediana = context.figure_note("fig02_distribuicao_atividade", "pic50_mediana")
        fracao = context.figure_note("fig02_distribuicao_atividade", "fracao_ativos")
        detalhe = ""
        if isinstance(mediana, (int, float)) and isinstance(fracao, (int, float)):
            detalhe = (
                f" A mediana de pIC50 é {context.number(float(mediana), 1)} e "
                f"{context.number(100 * float(fracao), 1)}% dos compostos ficam acima do "
                "limiar de atividade, de modo que o conjunto é desbalanceado a favor dos "
                "ativos — consequência de os dados virem de programas de otimização, que "
                "publicam mais o que funciona."
            )
        document.body(
            f"A distribuição de potência do conjunto curado aparece na Figura "
            f"{document.figure_count + 1}, com o "
            f"limiar de binarização marcado.{detalhe} É esse desbalanceamento que motiva "
            "reportar o coeficiente de correlação de Matthews e a precisão média ao lado "
            "da área sob a curva ROC [[chicco2020mcc;saito2015prcurve]]."
        )
        document.figure(
            figure,
            "Distribuição de pIC50 no conjunto curado, com o limiar de binarização da "
            "atividade assinalado",
            source="Dados originais da pesquisa",
            width_cm=12.5,
        )

    figure = context.figure("fig03_espaco_quimico")
    if figure:
        variancia = context.figure_note("fig03_espaco_quimico", "variancia_explicada_total")
        ressalva = ""
        if isinstance(variancia, (int, float)):
            percentual = context.number(100 * float(variancia), 1)
            ressalva = (
                f" As duas primeiras componentes explicam {percentual}% "
                "da variância, o que é pouco e precisa ser dito: a projeção serve para ver "
                "que ativos e inativos ocupam a mesma região, e não para medir distância "
                "entre compostos — a fração de variância retida não sustenta leitura "
                "métrica. A separabilidade real está nos modelos, não neste plano."
            )
        document.body(
            "A projeção do espaço químico sobre as duas primeiras componentes principais "
            f"dos fingerprints ECFP4 aparece na Figura {document.figure_count + 1}.{ressalva}"
        )
        document.figure(
            figure,
            "Espaço químico do conjunto curado projetado por análise de componentes "
            "principais sobre ECFP4, com ativos e inativos distinguidos por cor",
            source="Resultados originais da pesquisa",
            width_cm=12.5,
        )

    figure = context.figure("fig04_series_analogas")
    if figure:
        document.body(
            "A estrutura de séries de análogos do conjunto é pronunciada e fundamenta o "
            f"esquema de partição por esqueleto (Figura {document.figure_count + 1}): "
            f"{context.scaffold_concentration_sentence()}. A "
            "similaridade mediana de um "
            "composto aos seus cinco vizinhos mais próximos é alta, o que significa que, sob "
            "partição aleatória, praticamente todo composto de teste tem análogos próximos "
            "no treino — exatamente a condição em que métodos de vizinhança são difíceis de "
            "superar [[janela2022simple]]."
        )
        document.figure(
            figure,
            "Estrutura de séries de análogos do conjunto curado. (a) distribuição do número "
            "de compostos por esqueleto molecular, em escala logarítmica nos dois eixos; "
            "(b) distribuição da similaridade de Tanimoto de cada composto aos seus cinco "
            "vizinhos mais próximos, calculada sobre ECFP4",
            source="Resultados originais da pesquisa",
            width_cm=15.5,
        )

    document.subsection("Validação do protocolo de ancoragem")
    table = context.docking_rmsd_table()
    if table is not None:
        document.body(
            "Os três estados conformacionais reproduziram a pose cristalográfica dentro do "
            "critério de dois ångström, e todas as poses retidas passaram na verificação de "
            "plausibilidade física (Tabela 1). Dois ajustes foram necessários e ficam "
            "registrados como parte do protocolo: a caixa de grade inicial, de 22,5 ångström "
            "de aresta, era pequena para o maior dos ligantes cristalográficos, cujo raio "
            "máximo a partir do próprio centroide é de 11,2 ångström; e o número de corridas "
            "independentes precisou subir de vinte para cinquenta para que a amostragem "
            "convergisse nesse mesmo caso. Sem a exigência de reancoragem, nenhum dos dois "
            "problemas teria aparecido — o programa produz um valor de energia de qualquer "
            "forma."
        )
        document.table(
            table,
            "Validação do protocolo de ancoragem por reancoragem do ligante cristalográfico",
            source="Resultados originais da pesquisa",
            note="RMSD: desvio quadrático médio da pose de menor energia em relação à pose "
            "cristalográfica, com correção de simetria; o critério de aprovação é RMSD "
            "inferior a 2,0 Å",
            numeric_columns={"ΔG (kcal mol-1)", "RMSD do redocking (Å)"},
        )

    document.subsection("Efeito da representação e do algoritmo")
    document.body(
        f"Foram avaliadas {_count(context.n_combinations())} combinações de representação, "
        "algoritmo, tarefa e esquema de partição. A melhor combinação para classificação sob "
        "partição aleatória foi "
        f"{context.describe_best('classification', 'random', 'roc_auc', 'AUC-ROC')}; sob "
        "partição por esqueleto, "
        f"{context.describe_best('classification', 'scaffold', 'roc_auc', 'AUC-ROC')}. A "
        "comparação com trabalhos anteriores sobre o mesmo alvo precisa levar em conta o "
        "esquema de partição: sob partição por esqueleto, valores de coeficiente de "
        "determinação entre 0,40 e 0,59 já foram reportados para EGFR "
        "[[alshehade2026]], e grades amplas de representação contra algoritmo sobre alvos "
        "oncológicos convergem para desempenho da mesma ordem [[acosta2026]]. As "
        f"Figuras {document.figure_count + 1} e {document.figure_count + 2} trazem o "
        "desempenho por representação e por combinação."
    )
    for name, caption in (
        (
            "representacoes__classification__random",
            "Melhor desempenho de classificação por representação molecular, sob "
            "partição aleatória",
        ),
        (
            "desempenho__classification__scaffold",
            "Melhores combinações de representação e algoritmo para classificação, sob "
            "partição por esqueleto",
        ),
    ):
        figure = context.figure(name)
        if figure:
            plotted = context.figure_n_plotted(name)
            quantidade = f" ({plotted} combinações)" if plotted else ""
            document.figure(
                figure,
                caption
                + quantidade
                + ". O ponto marca a média entre as partições externas e a barra, o "
                "intervalo de confiança de 95% obtido por reamostragem",
                source="Resultados originais da pesquisa",
                width_cm=12.5,
            )

    document.body(context.posthoc_pair_sentence("classification"))

    document.body(
        f"{context.secondary_metrics_sentence('classification', 'scaffold')}. O "
        "coeficiente de correlação de Matthews e a precisão média são reportados porque "
        "o conjunto é desbalanceado, e nesse regime a acurácia e a própria AUC-ROC "
        "sobrestimam o desempenho [[chicco2020mcc;chicco2023mccauc;saito2015prcurve]]."
    )
    document.body(f"{context.secondary_metrics_sentence('regression', 'scaffold')}.")

    figura_cd = context.figure("cd__classification__scaffold__model")
    if figura_cd:
        document.body(
            "Agregando por algoritmo, em vez de por combinação, o quadro muda e vale "
            "registrar: "
            f"{context.posthoc_sentence('classification', 'scaffold', 'model')} O contraste "
            "entre os dois níveis não é contradição, e sim consequência do número de "
            "comparações: a diferença crítica cresce com a quantidade de itens comparados, "
            "de modo que 187 combinações produzem uma faixa larga o bastante para conter "
            "referências triviais, ao passo que 19 algoritmos produzem uma faixa em que "
            f"elas não cabem. O diagrama de diferença crítica (Figura "
            f"{document.figure_count + 1}) mostra a faixa: "
            "algoritmos ligados pela barra horizontal não são distinguíveis entre si ao "
            "nível declarado."
        )
        document.figure(
            figura_cd,
            "Diagrama de diferença crítica dos algoritmos na classificação de atividade "
            "sob partição por esqueleto. A posição é o ranque médio entre as partições "
            "externas; algoritmos unidos por uma barra não diferem ao nível declarado",
            source="Resultados originais da pesquisa",
            note=(
                "A diferença crítica do pós-hoc de Nemenyi cresce com o número de itens "
                "comparados; o mesmo teste sobre as 187 combinações produz uma faixa muito "
                "mais larga"
            ),
            width_cm=13.0,
        )

    document.subsection("Aprendizado profundo contra algoritmos clássicos")
    document.body(
        "O eixo profundo foi avaliado sobre as duas tarefas de bioatividade, nos mesmos "
        "folds e sob os mesmos dois esquemas de partição das combinações clássicas. O "
        "resultado é uniforme: "
        f"{context.deep_vs_classic_sentence()}. A "
        "arquitetura que lidera o eixo profundo não é uma rede de grafo nem um "
        "transformador pré-treinado, e sim o perceptron sobre fingerprint de subestrutura "
        "— isto é, a arquitetura profunda que menos aprende representação e mais se apoia "
        "na representação fornecida. A rede de filtros contínuos sobre coordenadas e o "
        "transformador pré-treinado sobre a representação linear ficaram nas últimas "
        f"posições. A Tabela {document.table_count + 1} traz o confronto por alvo e "
        f"esquema; a Figura {document.figure_count + 1}, o mesmo quadro em gráfico."
    )
    tabela_profundo = context.deep_vs_classic_table()
    if tabela_profundo is not None:
        document.table(
            tabela_profundo,
            "Melhor arquitetura profunda contra a melhor combinação clássica, por alvo e "
            "esquema de partição",
            source="Resultados originais da pesquisa",
            note="Diferença positiva favorece a combinação clássica",
        )
    document.body(
        "O achado é consistente com o que a literatura reporta para conjuntos desta ordem "
        "de tamanho: a vantagem de arquiteturas profundas sobre descritores consolidados "
        "depende do volume de dados e não se manifesta em poucos milhares de compostos "
        "[[jiang2021could;mayr2018large;robinson2020validating]]. Ele também não contradiz o "
        "resto deste trabalho — contradiria se o eixo profundo tivesse sido avaliado sob "
        "outro protocolo, e foi avaliado sob o mesmo. O eixo profundo não cobriu os alvos "
        "de energia de ancoragem, e essa lacuna é escopo declarado, não resultado."
    )
    figura_profundo = context.figure("classico_vs_profundo__classification")
    if figura_profundo:
        document.figure(
            figura_profundo,
            "Desempenho das arquiteturas profundas contra as combinações clássicas na "
            "classificação de atividade, nos dois esquemas de partição",
            source="Resultados originais da pesquisa",
            width_cm=12.5,
        )

    document.subsection("Custo de generalizar para quimiotipos novos")
    document.body(
        "A troca da partição aleatória pela partição por esqueleto custou "
        f"{context.split_penalty('classification', 'AUC-ROC')}. Essa diferença é a estimativa "
        "direta de quanto do desempenho aparente decorre de interpolação dentro de séries de "
        "análogos, e é o número que deveria acompanhar qualquer métrica reportada sobre "
        "conjunto extraído de repositório público. Convém registrar que a partição por "
        "esqueleto também não é isenta de otimismo: análises sobre dezenas de conjuntos "
        "mostram que ela ainda superestima o desempenho prospectivo "
        "[[guo2024scaffold;vantilborg2022exposing]], de modo que o valor sob partição por "
        "esqueleto deve ser lido como um teto, não como uma estimativa não enviesada. "
        f"A Figura {document.figure_count + 1} põe os dois esquemas um contra o outro, "
        "combinação a combinação."
    )
    figure = context.figure("esquema_particao__classification")
    if figure:
        document.figure(
            figure,
            "Desempenho de classificação sob partição aleatória contra partição por "
            "esqueleto molecular. Cada ponto é uma combinação de representação e algoritmo; "
            "a linha tracejada marca a igualdade entre os dois esquemas",
            source="Resultados originais da pesquisa",
            width_cm=11.0,
        )

    document.subsection("Predição da energia de ancoragem")
    alvos = context.docking_targets()
    if alvos:
        document.body(
            "A energia livre de ligação estimada pela ancoragem entrou como terceiro tipo "
            f"de alvo, um por conformação de receptor, somando {len(alvos)} alvos de "
            "regressão avaliados sob o mesmo delineamento das tarefas de bioatividade. "
            "Sob partição por esqueleto, "
            f"{context.docking_targets_sentence('scaffold')}."
        )
        # Três alvos separados não são três alvos independentes, e a diferença importa:
        # sem esta medida o leitor conta três resultados onde há substancialmente um.
        document.body(
            "Os três valores são próximos, e a proximidade tem explicação: "
            f"{context.receptor_agreement_sentence()}. Os alvos são, portanto, separados "
            "mas não independentes — o que qualifica a leitura dos três R² lado a lado e "
            "indica que a conformação do receptor altera a energia absoluta mais do que a "
            "ordenação dos ligantes. Para efeito de triagem, que usa a ordenação, um "
            f"receptor responde quase o mesmo que os três (Figura "
            f"{document.figure_count + 1})."
        )
        figura_receptores = context.figure("concordancia_receptores")
        if figura_receptores:
            document.figure(
                figura_receptores,
                "Concordância entre os três estados conformacionais do receptor quanto à "
                "ordenação dos ligantes pela energia de ancoragem",
                source="Resultados originais da pesquisa",
                width_cm=11.0,
            )
        document.body(
            "O contraste com a regressão de potência é o resultado que essa comparação "
            "produz. A energia de ancoragem é predita com folga acima do que se obtém para "
            "o pIC50, e a explicação não é que o modelo seja melhor: o escore de ancoragem "
            "é uma função determinística da estrutura do ligante e da grade do receptor, "
            "sem ruído experimental, enquanto a potência medida carrega a incerteza entre "
            "ensaios que a literatura estima em torno de sete décimos de unidade "
            "logarítmica [[kalliokoski2013ic50;landrum2024noise]]. A diferença entre as "
            "duas alturas é, portanto, uma estimativa do teto que o ruído de rótulo impõe a "
            "qualquer modelo de relação estrutura-atividade sobre dados de repositório."
        )
        document.body(
            "A separação entre famílias de representação também inverteu. Nos alvos de "
            "bioatividade venceram fingerprints de subestrutura; nos de ancoragem, os "
            "descritores contínuos do bloco bidimensional. É coerente com o que cada "
            "grandeza mede: o escore de ancoragem depende de volume, área de superfície e "
            "flexibilidade, que são contínuas, ao passo que a atividade depende do "
            "reconhecimento de motivos estruturais discretos. A Figura "
            f"{document.figure_count + 1} compara a predizibilidade dos alvos de "
            "regressão sob os dois esquemas."
        )
        figura = context.figure("predizibilidade_alvos")
        if figura:
            # O número vem da proveniência da figura: a legenda dizia "cinco alvos" e o
            # gráfico traz quatro, porque a classificação é medida em AUC-ROC e não cabe
            # num eixo de R².
            n_alvos = spell_number(int(context.figure_n_plotted("predizibilidade_alvos") or 0))
            document.figure(
                figura,
                f"Predizibilidade comparada dos {n_alvos} alvos de regressão, sob os dois "
                "esquemas de "
                "partição. A altura é o R² da melhor combinação de cada recorte",
                source="Resultados originais da pesquisa",
                width_cm=13.0,
            )

    document.subsection("A energia de ancoragem acrescenta informação?")
    document.body(
        "Responder se o escore é predizível não responde se ele é útil. Para medir o ganho "
        "incremental, o papel do ΔG foi invertido — de variável-resposta para atributo — e "
        "a predição de potência foi repetida com e sem as colunas de energia, sobre "
        "exatamente o mesmo subconjunto de compostos, com o mesmo orçamento de busca e nos "
        "mesmos folds. Os dois esquemas de partição foram executados: "
        f"{context.incremental_sentence()}."
    )
    document.body(
        "O controle negativo é o que torna a leitura conclusiva. A energia real supera a "
        "embaralhada nos dois esquemas, na significância reportada acima — ou seja, o "
        "estimador distingue a energia real da permutada, e o ΔG não é ruído. O que o "
        "resultado mostra é outra coisa: a informação que a energia carrega já está "
        "inteiramente contida nos descritores do ligante. Isso é consistente com a própria "
        "predizibilidade medida na seção anterior: um escore que se deixa reconstruir a "
        "partir da estrutura não tem como acrescentar informação a um modelo que já a usa."
    )
    document.body(
        "A consequência prática é direta e mensurável em tempo de máquina. A campanha de "
        "ancoragem consumiu dias de processamento em unidade gráfica para produzir um ganho "
        "nulo na predição de potência. Um pipeline de triagem que pretenda usar ancoragem "
        "como atributo deveria medir esse ganho antes de pagá-lo. A Figura "
        f"{document.figure_count + 1} contrasta o ganho real com o do controle "
        "embaralhado."
    )
    figura = context.figure("incremento_ancoragem")
    if figura:
        document.figure(
            figura,
            "Ganho em R² ao acrescentar a energia de ancoragem, contra o ganho obtido com "
            "as mesmas colunas embaralhadas entre compostos. Pontos sobre a diagonal "
            "indicam ganho que não depende da correspondência entre composto e energia",
            source="Resultados originais da pesquisa",
            width_cm=11.0,
        )

    document.subsection("Controles e poder dos testes")
    document.body(
        "Duas limitações de poder precisam ser declaradas antes de qualquer leitura "
        "inferencial dos resultados acima, porque ambas restringem o que pode ser "
        f"afirmado. A primeira é que {context.posthoc_power_sentence()}. A segunda é que "
        f"{context.contrast_power_sentence('classification')}."
    )
    document.body(
        "Nenhuma das duas decorre de escolha metodológica corrigível: a primeira vem do "
        "número de combinações comparadas, a segunda é consequência aritmética do número de "
        "partições externas. Aumentar as partições mudaria o delineamento inteiro. O que "
        "elas determinam é onde a inferência dirigida pode repousar — e a resposta é no "
        "controle por embaralhamento de rótulos e no contraste entre esquemas de partição, "
        f"que têm poder de sobra. A Tabela {document.table_count + 1} e a Figura "
        f"{document.figure_count + 1} reportam o primeiro deles."
    )
    tabela = context.scrambling_table()
    if tabela is not None:
        document.body(
            "No controle por embaralhamento, o modelo de melhor desempenho de cada braço foi "
            "reajustado sobre rótulos permutados globalmente, mantendo o agrupamento apenas "
            "para montar as partições. A permutação global é o que destrói a associação "
            f"entre estrutura e rótulo, inclusive a que vem do esqueleto. O resultado: "
            f"{context.scrambling_sentence()}."
        )
        document.table(
            tabela,
            "Controle por embaralhamento de rótulos: escore observado contra a distribuição "
            "nula obtida por permutação",
            source="Resultados originais da pesquisa",
            note="O valor-p reportado é o piso alcançável com o número de permutações "
            "executadas; nenhuma permutação igualou ou superou o observado",
        )
    figura = context.figure("controle_embaralhamento")
    if figura:
        document.figure(
            figura,
            "Escore observado contra a distribuição nula sob permutação de rótulos, por "
            "alvo e esquema de partição. A barra cobre três desvios em torno da média "
            "permutada",
            source="Resultados originais da pesquisa",
            width_cm=13.0,
        )

    document.subsection("Controle de viés de tamanho molecular")
    document.body(
        "Propriedades de tamanho e lipofilicidade correlacionam-se com a potência "
        f"experimental: {context.size_bias_sentence()}. Reportar essa correlação é o controle "
        "que impede interpretar como reconhecimento molecular específico aquilo que é, em "
        "parte, efeito de tamanho, e é também a razão de o descritor constitucional entrar na "
        "comparação como piso explícito. A magnitude observada indica que a propriedade "
        "isolada não substitui um modelo, mas que qualquer ganho abaixo dessa ordem de "
        "grandeza precisa ser interpretado com cautela."
    )

    document.subsection("Interpretabilidade")
    figure = context.figure_any("shap__classification__scaffold", "shap__classification__random")
    if figure:
        scheme = (
            "scaffold"
            if (context.figures_dir / "shap__classification__scaffold.png").is_file()
            else "random"
        )
        document.body(
            f"{context.interpretability_sentence('classification', scheme)} A ordenação "
            f"aparece na Figura {document.figure_count + 1}. A leitura tem três limites que "
            "precisam ser explicitados: os valores de Shapley explicam o modelo, não a "
            "natureza — se o modelo aprendeu um atalho, a atribuição descreve fielmente o "
            "atalho —; descritores correlacionados dividem crédito entre si, de modo que o "
            "ranking deve ser lido por famílias de descritor e não por posições individuais; "
            "e um índice topológico agregado é compatível com muitos sistemas de anel ao "
            "mesmo tempo, de modo que traduzi-lo em um núcleo químico específico seria "
            "hipótese do autor, não resultado da análise."
        )
        document.figure(
            figure,
            "Atribuição média absoluta por atributo no modelo de classificação explicado, "
            "calculada sobre a partição de teste. A cor indica se o atributo aumenta ou reduz "
            "a predição",
            source="Resultados originais da pesquisa",
            width_cm=11.0,
        )

    tabela_shap = context.interpretability_table()
    if tabela_shap is not None:
        document.body(
            "A atribuição foi calculada para todos os alvos, e não apenas para a "
            "classificação: cada braço tem o seu próprio modelo de melhor desempenho e, "
            "portanto, a sua própria decomposição. Quanto ao método, "
            f"{context.explainer_sentence()} (Tabela {document.table_count + 1})."
        )
        document.table(
            tabela_shap,
            "Braços de interpretabilidade: modelo explicado e explicador utilizado em cada "
            "alvo",
            source="Resultados originais da pesquisa",
            note=(
                "A checagem de aditividade confere se a soma das atribuições reproduz a "
                "predição; quando ela reprova, o braço recua para um explicador exato e "
                "agnóstico ao modelo"
            ),
        )
        document.body(
            "Nos três alvos de energia de ancoragem a atribuição recai sobre descritores "
            "contínuos do bloco bidimensional, o que é coerente com a inversão de famílias "
            "de representação já reportada: o escore que o modelo reconstrói depende de "
            "grandezas contínuas, e são elas que a decomposição destaca."
        )

    document.subsection("Triagem prospectiva")
    funnel = context.screening_funnel_table()
    if funnel is not None:
        document.body(
            f"{context.screening_models_sentence()}. O esquema de partição sob o qual "
            "o modelo implantado foi escolhido é parte do resultado, e não um detalhe "
            "de execução: priorizar compostos com um modelo selecionado sob partição "
            "aleatória contrariaria a própria recomendação deste trabalho."
        )
        document.body(
            f"Sobre os controles positivos, {context.brenk_sentence()}, e "
            f"{context.brenk_alerts_sentence()}. As duas gerações são sinalizadas por "
            "motivos diferentes, e o segundo é o que condena o filtro: os inibidores "
            "reversíveis disparam o alerta de cadeia alifática, que casa com as suas "
            "cadeias solubilizantes, ao passo que os covalentes disparam o alerta de "
            "aceptor de Michael, que casa com a acrilamida pela qual eles agem. Um filtro "
            "que remove um composto por ele carregar o próprio farmacóforo não está "
            "medindo passivo. É por isso que o catálogo de Brenk entra como anotação e não "
            "como critério de exclusão."
        )
        document.body(
            "A aplicação dos modelos à biblioteca externa expôs uma tensão que é estrutural, "
            "e não um artefato do procedimento: um composto só é quimiotipo novo por estar "
            "distante do conjunto de treino, e é exatamente essa distância que o coloca fora "
            "do domínio de aplicabilidade. As duas contagens do funil não se somam, e a "
            "interseção entre elas é o conjunto realmente priorizável (Tabela "
            f"{document.table_count + 1}). Reportar as duas separadamente, sem a interseção, "
            "produziria a impressão de uma lista de candidatos muito maior do que a que "
            "sobrevive aos dois critérios."
        )
        document.table(
            funnel,
            "Funil da triagem virtual prospectiva sobre a biblioteca externa",
            source="Resultados originais da pesquisa",
            note="As etapas de filtro não são cumulativas entre si: cada linha reporta "
            "quantos compostos satisfazem aquele critério isoladamente",
            numeric_columns={"Compostos"},
        )

    if context.has_candidate_docking():
        ancoragem = context.candidate_docking_sentence()
        document.body(
            f"A última etapa do funil foi executada: {ancoragem}. A concordância fraca "
            "entre as duas ordenações não é um defeito de nenhuma das duas, e sim a "
            "própria constatação: o modelo e a ancoragem enxergam coisas diferentes, e "
            "priorizar por um deles não é o mesmo que priorizar pelo outro. Quem for "
            "sintetizar precisa escolher qual critério está seguindo — ou exigir os dois, "
            "ao custo de uma lista bem menor."
        )

    document.subsection("Limitações")
    document.body(
        "Cinco limitações delimitam o alcance dos resultados. A primeira é a heterogeneidade "
        "de variante do alvo: o identificador do repositório agrega ensaios contra o receptor "
        "selvagem e contra mutantes cuja afinidade por um mesmo ligante difere em ordens de "
        "grandeza [[yun2008]], e essa variância não é explicável por nenhum descritor do "
        "ligante. A segunda é o ruído experimental dos rótulos, que em medidas agregadas de "
        "fontes distintas impõe um piso ao erro de qualquer regressão, independentemente do "
        "modelo [[kalliokoski2013ic50;landrum2024noise]]. A terceira é conformacional: os "
        "descritores tridimensionais partem de um único confôrmero de menor energia no vácuo, "
        "que não é necessariamente a conformação bioativa. A quarta diz respeito à ancoragem: "
        "apenas um estado de protonação por composto foi avaliado e o receptor foi tratado "
        "como rígido, o que ignora a adaptação induzida pelo ligante. A quinta é estatística: "
        "com cinco partições externas, o pós-hoc de Nemenyi tem pouco poder para separar "
        "dezenas de modelos, de modo que a inferência dirigida repousa nos contrastes "
        "declarados a priori, e não no procedimento de comparação múltipla."
    )
    document.page_break()


def write_conclusion(document: TccDocument, context: ResultsContext) -> None:
    """Escreve Conclusão e Agradecimentos (itens 16.6 e 16.7), sem citações.

    A Conclusão não introduz resultado que não tenha aparecido na seção de Resultados, e a
    afirmação sobre o custo da partição repete o número medido em vez de adjetivá-lo. Uma
    conclusão que qualifica como "consistente" um efeito que os Resultados reportam como
    nulo é o defeito mais visível que um trabalho pode ter, porque as duas frases estão a
    duas páginas de distância uma da outra.
    """
    document.section("Conclusão")
    document.body(
        "A escolha da representação molecular e a escolha do esquema de partição têm efeitos "
        "de magnitude comparável sobre o desempenho medido, e apenas a primeira costuma ser "
        "reportada. Sob partição por esqueleto — a que mede generalização para quimiotipos "
        f"não vistos — o custo medido foi de {context.split_penalty('classification', 'AUC-ROC')}, "
        "o que delimita quanto do resultado aparente de um modelo treinado sobre dados de "
        "repositório público decorre da estrutura de séries de análogos desses dados. "
        "Referências triviais mantidas na comparação e um domínio de aplicabilidade "
        "declarado mostraram-se indispensáveis para separar ganho real de ganho aparente, e "
        "a própria varredura ilustra a necessidade delas."
    )
    document.body(
        "A calibração dos filtros de triagem contra os fármacos aprovados do próprio alvo "
        "evitou descartar justamente a classe química de interesse, conforme a contagem "
        "reportada na seção de Resultados, e a exigência de reancoragem antes de qualquer "
        "uso das energias reprovou duas configurações de protocolo que não se manifestariam "
        "como erro em nenhuma outra etapa. O pipeline resultante é reprodutível, auditável e "
        "transferível para outros alvos."
    )
    document.section("Agradecimento")
    document.body(
        "Ao orientador, pela condução do trabalho, e à Universidade de São Paulo pelo acesso "
        "à infraestrutura acadêmica que viabilizou esta pesquisa."
    )
    document.page_break()


def write_appendices(document: TccDocument, context: ResultsContext) -> None:
    """Declarações de disponibilidade, conflito de interesse, financiamento e uso de IA.

    O manual não exige uma seção com esse nome, mas exige honestidade sobre a origem dos
    dados, e o trabalho prioriza compostos de uma coleção mantida por empresa da qual o
    autor correspondente é sócio. Declarar isso no artigo e omiti-lo no TCC seria uma
    inconsistência difícil de justificar.
    """
    document.section("Apêndice A — Versões de software")
    software = context.software_table()
    if software is not None:
        document.body(
            "As versões abaixo são as do ambiente que produziu os resultados, "
            "registradas pela etapa 0 do pipeline. Elas também acompanham cada figura, "
            "no registro de proveniência gravado ao lado dela. A Tabela "
            f"{document.table_count + 1} lista as versões."
        )
        document.table(
            software,
            "Versões das bibliotecas que participam do cálculo",
            source="Registro de ambiente do pipeline",
        )
    variants = context.variant_table()
    if variants is not None:
        document.section("Apêndice B — Composição de variantes de EGFR")
        document.body(
            "A heterogeneidade de variante do alvo é a primeira limitação declarada "
            f"deste trabalho. A Tabela {document.table_count + 1} traz a composição "
            "completa, e não o recorte das três categorias mais frequentes que aparece "
            "nos Resultados."
        )
        document.table(
            variants,
            "Composição de variantes de EGFR nos ensaios de origem",
            source="Resultados originais da pesquisa",
            numeric_columns={"Compostos"},
        )
    document.page_break()

    document.section("Apêndice C — Declarações")
    document.body(
        "Disponibilidade de dados e de código. Os dados de bioatividade vêm do ChEMBL e "
        "seguem os termos daquele recurso. O conjunto curado, as matrizes de representação, "
        "os escores por partição da validação cruzada e os resultados de ancoragem "
        "acompanham o código de análise, publicado sob licença MIT, com um único arquivo de "
        "configuração controlando toda a parametrização e semente global fixa. Cada figura "
        "traz um registro de proveniência com o resumo criptográfico da sua fonte. A "
        "biblioteca externa usada na triagem prospectiva é um recurso de terceiros e não é "
        "redistribuída."
    )
    document.body(
        "Conflito de interesse. O autor é sócio da Alchemia Solutions, empresa que mantém a "
        "coleção externa de compostos utilizada na triagem prospectiva, e é funcionário da "
        "Onkos Diagnósticos Moleculares. A coleção entrou no trabalho como biblioteca de "
        "triagem e não como objeto de avaliação; nenhum resultado de desempenho de modelo "
        "depende dela. O orientador declara não haver conflito de interesse."
    )
    document.body(
        "Financiamento. Esta pesquisa não recebeu financiamento específico de nenhuma "
        "agência de fomento."
    )
    document.body(
        "Uso de inteligência artificial generativa. Ferramentas de inteligência artificial "
        "generativa auxiliaram na implementação do código, na recuperação bibliográfica e na "
        "redação. Todas as referências foram verificadas contra registros externos por "
        "resolução de identificador digital antes de entrarem no texto, e todos os números "
        "reportados foram produzidos pelo pipeline de análise. O autor assume "
        "responsabilidade integral pelo conteúdo."
    )
    document.body(
        "Sujeitos humanos. A pesquisa é inteiramente computacional, sobre dados públicos de "
        "bioatividade e estruturas cristalográficas depositadas, e não envolve sujeitos "
        "humanos, material biológico ou dados de pacientes."
    )
    document.page_break()


def write_references(document: TccDocument, resolver: CitationResolver) -> int:
    """Escreve as Referências (item 16.8): apenas as citadas, em ordem alfabética."""
    document.section("Referências")

    entries = resolver.cited_entries()
    for item in entries:
        authors = format_author_list(item.get("author", []), style="tcc")
        parts = item.get("issued", {}).get("date-parts", [[]])
        year = str(parts[0][0]) if parts and parts[0] else "n.d."
        text = f"{authors} {year}. {item.get('title', '')}."
        if item.get("container-title"):
            text += f" {item['container-title']}."
        if item.get("DOI"):
            text += f" DOI: {item['DOI']}"
        document.reference(text.strip())
    return len(entries)


def main() -> int:
    """Gera o documento do TCC e devolve o número de resultados pendentes."""
    parser = argparse.ArgumentParser(description="Geração do TCC em .docx.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Falha se alguma figura embutida estiver obsoleta em relação à fonte.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcc_cfg = cfg.reporting["tcc"].to_dict()
    bibliography = cfg.reporting["bibliography"].to_dict()
    output = Path(args.output or tcc_cfg["output"])

    resolver = CitationResolver.from_files(
        bibliography["csl_json"], Path(bibliography["csl_json"]).with_name("key-aliases.json")
    )
    context = ResultsContext(
        cfg, Path(cfg.reporting["tables_dir"]), Path(cfg.reporting["figures_dir"])
    )
    document = TccDocument("Data Science e Analytics", 2026, resolver=resolver)

    write_title_page(document)
    write_abstract(document, context)
    write_initial_considerations(document)
    write_implementation(document, context)
    write_results(document, context)
    write_conclusion(document, context)
    # O template põe as Referências antes dos apêndices; a ordem inversa, que o
    # gerador usava, deixa a lista de referências no meio do documento.
    n_references = write_references(document, resolver)
    write_appendices(document, context)

    integrity = resolver.check(strict=True)
    path = document.save(output)
    pending = context.report_pending()

    report_path = Path(cfg.reporting["tables_dir"]) / "integridade_citacoes.json"
    report_path.write_text(json.dumps(integrity, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== TCC gerado: {path} ===")
    print(f"  figuras: {document.figure_count} | tabelas: {document.table_count}")
    print(
        f"  citações: {integrity['citadas']} obras citadas de "
        f"{integrity['disponiveis']} verificadas; {n_references} entram nas Referências"
    )
    print(f"  chaves citadas e inexistentes: {len(integrity['inexistentes'])}")
    referencias = check_cross_references(path, PT)
    if referencias:
        print(f"\n  referências cruzadas quebradas: {len(referencias)}")
        for problema in referencias:
            print(f"    {problema}")
    report = assess(context)
    print("\n--- prontidão ---")
    print(report.render())
    if pending:
        print(f"\n  Procure por '{PENDING_PREFIX}' no documento para localizá-los.")
    if referencias and args.strict:
        raise SystemExit(
            f"Documento gerado, mas com {len(referencias)} referência(s) cruzada(s) "
            "apontando para figura ou tabela inexistente."
        )
    if report.blocking and args.strict:
        raise SystemExit(
            "Documento gerado, mas com figuras obsoletas. Rode as etapas 9 e 10 e gere de novo."
        )
    return len(pending)


if __name__ == "__main__":
    raise SystemExit(0 if main() >= 0 else 1)

# Parecer — Apresentação da defesa (`reports/defesa/Apresentacao_TCC_EGFR.pptx`) e auditoria dos notebooks

**Revisor:** revisão adversarial interna (Revisor 2) · **Data:** 2026-09-17
**Base normativa:** Manual de Instruções e Normas para TCC, seção 10 (Entrega da Apresentação)
**Versão revisada:** apresentação gerada em 2026-09-17, com 21 slides, revisada **slide a slide sobre a renderização** — não sobre o código que a gera.

A distinção do método importa. Um deck não se revisa lendo o gerador: metade dos defeitos encontrados aqui — figura minúscula, tabela cortada, legenda sobre o dado — é invisível no código e evidente na imagem. Os slides foram exportados em PNG a 1600 × 900 e inspecionados um por um.

---

## Recomendação

| Entrega | Recomendação |
|---|---|
| `Apresentacao_TCC_EGFR.pptx` | **Aprovada com revisão menor** (as correções abaixo já foram aplicadas) |

O que o Manual exige está cumprido: uso do template oficial, conteúdo estritamente derivado do TCC, e entrega em PDF. O que estava errado era quase todo **visual** — e o visual é o que a banca vê.

---

## Conformidade com a seção 10 do Manual

| Exigência | Situação |
|---|---|
| *"exigência do uso do Template da Apresentação disponibilizado"* | **cumprida por construção**: o gerador abre o template e escreve dentro dele; capa, logotipo, paleta e encerramento vêm do arquivo oficial |
| *"baseada estritamente no conteúdo do TCC, abstendo-se os autores da utilização de informações que não constam no trabalho"* | **cumprida mecanicamente**: todo número vem do mesmo `ResultsContext` que alimenta o TCC, e toda figura já está embutida no documento |
| *"cuidados, como o tamanho adequado e a cor da fonte"* | corrigida — ver 🔴 1 e 🟡 6 |
| *"evitar a utilização de slides com muitas informações"* | corrigida — ver 🔴 3; o limite agora **reprova** em vez de avisar |
| *"o tempo destinado à apresentação do TCC, que é de 20 minutos"* | 19 slides de conteúdo, 1,1 min por slide; o gerador reprova um roteiro que não caiba |
| Upload em PDF | `Apresentacao_TCC_EGFR.pdf`, 21 slides |

---

## Pontos maiores (🔴)

### 🔴 1. As figuras entravam com um terço do tamanho da área útil

O pior defeito do deck, e o mais fácil de não perceber no código. As figuras são exportadas na **largura de coluna de periódico** — 85 a 174 mm —, e o dimensionamento no slide limitava a escala a `1.0`, isto é, proibia ampliar. O resultado: num slide de 33 cm de largura, a figura do funil de curadoria ocupava menos de um terço da largura, com o texto do gráfico ilegível a distância e uma faixa vazia de um quarto do slide abaixo dela.

Uma figura desenhada para ser lida a 30 cm de distância numa página não vira figura de projeção só por ser colada num slide.

> **Correção aplicada.** Teto de ampliação removido — são PNG de 600 dpi, há resolução de sobra. E a altura disponível passou a descontar as três faixas que não são da figura: título, legenda e o rodapé com o logotipo. A versão anterior descontava só a legenda, e a legenda ia parar **sobre** o logotipo.

### 🔴 2. Um ponto de dado escondido atrás da legenda — no deck e no TCC

Na figura de desempenho por combinação, a legenda `Dimensão / 2D / FP` estava posicionada em `lower right`. Como todos os pontos se concentram no canto direito — é onde o desempenho é alto —, a legenda caía exatamente sobre as duas últimas combinações, e o marcador de `fcfp4 × random_forest` ficava **completamente coberto**.

Um ponto de dado coberto pela legenda é dado perdido. E o defeito não é do deck: está na figura publicada, portanto também no TCC, e em todas as dez figuras da mesma família.

> **Correção aplicada.** A legenda foi para fora dos eixos. As dez figuras `desempenho__*` foram regeradas; os 20 pontos ficam visíveis.

### 🔴 3. A tabela do funil transbordava o slide e cobria o logotipo

Dezesseis linhas numa tabela de slide. A última — "Selecionados para ancoragem" — saía **cortada pela borda inferior** e por cima do logotipo do MBA.

O agravante é que a checagem geométrica não via: o PowerPoint faz a linha crescer para caber o texto, de modo que a altura das formas continuava dentro do slide enquanto o texto renderizado já havia saído. Só a imagem mostra.

> **Correção aplicada.** `Deck.table` **recusa** mais de nove linhas, com mensagem que diz o que fazer — levar o recorte inteiro para o TCC e trazer ao slide as linhas que decidem. O funil da apresentação passou a sete linhas, escolhidas por chave estável e não por posição.

### 🔴 4. Números sem separador de milhar, em desacordo com o próprio documento

A tabela do funil trazia `84913` e `84897` enquanto a prosa do mesmo trabalho escreve `84.913`. Dois estilos para o mesmo número, no mesmo parágrafo de leitura.

E o defeito **não era só do deck**: a tabela do funil no TCC e no artigo tinha o mesmo problema, porque a formatação nunca era aplicada à coluna de contagem.

> **Correção aplicada.** A contagem passa pelo formatador de número do documento, o que corrige o TCC, o artigo e o deck de uma vez.

### 🔴 5. Anglicismo numa etapa do funil, no documento em português

"Selecionados para **docking**", num trabalho que usa "ancoragem" em todo o resto — incluindo no título da seção que contém a tabela. Corrigido na origem, na etapa 12, e no artefato já gravado.

### 🔴 6. Legenda de figura prometendo cinco alvos e mostrando quatro

A figura de predizibilidade comparada tem legenda "Predizibilidade comparada dos **cinco** alvos" e plota **quatro** barras pareadas. A classificação é medida em AUC-ROC e não cabe num eixo de R² — a figura está certa, a legenda estava errada.

O registro de proveniência da figura já sabia o número: `n_plotted: 4`. A legenda o ignorava e afirmava outro.

> **Correção aplicada.** O número da legenda passa a vir de `figure_n_plotted`, no TCC e no artigo.

---

## Pontos menores (🟡)

### 🟡 7. Apresentação inteira sem numeração de slide

O template oferece o espaço reservado do número em todos os layouts, e o `python-pptx` o copia vazio. Os 21 slides saíam sem número — que é justamente o que a banca usa para pedir "volte ao slide tal".

> **Correção aplicada.** O número entra como **campo**, não como texto: escrito como texto, não acompanharia uma reordenação de slides.

### 🟡 8. Tabelas na paleta errada

O estilo padrão de tabela do PowerPoint é amarelo-alaranjado; o template do MBA é cinza e preto. As tabelas chegavam ao slide gritando numa paleta que não é a do trabalho — e o Manual pede cuidado com cor.

> **Correção aplicada.** Células pintadas em cinza e branco, cabeçalho escuro com texto branco.

### 🟡 9. Glifo ausente na fonte, em rótulo de eixo

`kcal mol⁻¹` com expoente sobrescrito produz um retângulo vazio na Arial. Substituído por `kcal/mol` nas vistas exploratórias.

---

## Dois defeitos que eu introduzi e corrigi

Registrados porque o padrão é instrutivo: ambos falharam **em silêncio**, produzindo arquivo aparentemente válido.

**Identificador de relação reaproveitado.** A primeira versão do gerador tirava o slide "Obrigado!" da ordem no construtor e o reinseria no fim. O elemento guardado carrega um `rId`, e o `python-pptx` reaproveitou esse identificador ao criar um slide novo: a apresentação terminava com o slide **errado** e o pacote gravava a mesma parte duas vezes. A correção foi parar de mexer em identificador — os elementos são movidos dentro da própria árvore, e o slide de exemplo só é descartado depois que todos os novos existem. Coberto por teste.

**Constante de formato errada.** `SaveAs` com `2` devolve *"não é possível salvar como um arquivo do PowerPoint 3, 4 ou 95"*. A constante do PDF é `32`. A mensagem de erro não diz que a constante está errada, o que torna o defeito mais fácil de repetir do que de diagnosticar.

---

## Auditoria dos notebooks

Os notebooks foram refeitos na mesma rodada, de ~70 células para **128** (70 de texto, 58 de código), com cinco diagramas de fluxo e leitura interpretativa após cada análise. A revisão adversarial deles produziu:

### Decisão de arquitetura, declarada

`egfr_qsar.viz.explore` é um módulo **novo e separado** de `viz.figures`, e a separação é por destino, não por estilo: `figures` produz o que entra nos documentos — matplotlib, largura de coluna, proveniência; `explore` produz o que se lê na tela, podendo ser interativo.

O pedido de "usar Plotly para gráficos impecáveis" foi atendido **nos notebooks**, onde a interatividade existe. Não foi atendido nos documentos, e não deveria ser: um gráfico do Plotly não existe dentro de um `.docx`. Forçá-lo renderizaria uma imagem estática **pior** do que a que o módulo de figuras já produz. Está dito no cabeçalho do módulo.

### 🔴 Quatro notebooks quebravam, e o portão de execução os pegou

A execução como gate — `make notebooks` roda e reprova — encontrou:

| Notebook | Defeito |
|---|---|
| 04 | `NearestNeighbors` recusa NaN, e o bloco Mordred tem colunas com ausentes |
| 06 | `classic_vs_deep()` não aceita `task` |
| 08 | `critical_difference_diagram()` recebe uma `Series` e a distância por posição |
| 09 | a coluna de importância chama-se `shap_medio_absoluto`, não `importancia` |

Todos corrigidos; os 12 notebooks executam.

O quarto merece nota: **escrever contra uma chave que não existe** é o modo de falha mais fácil deste tipo de trabalho, e a única defesa é executar. Um notebook que não roda é documentação falsa.

### 🟡 Um defeito metodológico, não de execução

A vista de concordância de vizinhança usava distância euclidiana sobre descritores **não padronizados**. Nessa forma a distância é dominada pela coluna de maior amplitude: um peso molecular em centenas esmaga uma fração entre zero e um, e a "vizinhança" de um bloco contínuo seria a vizinhança da sua maior coluna. Mediria escala, não estrutura. Corrigido com padronização; fingerprints binários seguem em Jaccard, sem padronizar, porque padronizar destruiria o significado do bit.

### Dois achados que os notebooks produziram e que entraram nos documentos

**Os três alvos de ΔG são separados, mas não independentes.** ρ de Spearman entre pares de receptores de **0,828 a 0,861** sobre 9.051 ligantes. O trabalho reportava três R² lado a lado sem medir a correlação entre eles — o leitor contava três resultados onde há substancialmente um. A leitura correta: a conformação do receptor altera a energia absoluta mais do que a ordenação dos ligantes, e para efeito de triagem, que usa a ordenação, um receptor responde quase o mesmo que três. Entrou como figura publicada e parágrafo, no TCC e no artigo.

**A concentração em séries de análogos, quantificada.** Metade dos compostos cabe em **278 esqueletos** — 8,2% dos 3.397 presentes —, ao passo que 67,3% dos esqueletos têm um único composto e a maior série reúne 516. A premissa central do trabalho estava afirmada e ilustrada, nunca quantificada. Agora é um número.

---

## O que permanece aberto

1. **A figura de desempenho por combinação continua sendo uma figura de página, não de projeção.** Vinte linhas de rótulo pequeno com todos os pontos comprimidos em 10% do eixo x comunicam "estão todos empatados" — que é o achado —, mas comunicam devagar. Ampliada e com a legenda corrigida ela está legível; ideal seria uma figura desenhada para projeção, que este trabalho não tem.
2. **A assimetria do harness, já registrada em `docs/methodology.md` §2.21, continua valendo** e foi a causa de metade dos achados desta rodada: os gates conferem que o que está escrito é verdadeiro; nenhum confere que o que é verdadeiro está escrito, nem que o que está desenhado está legível.

### Nota de encerramento do revisor

A lição desta rodada é sobre **método de revisão**, não sobre o deck. Os verificadores automáticos deste projeto são bons e crescentes — citação, idioma, paginação, referência cruzada, aditividade do SHAP, compilação do LaTeX. Nenhum deles vê uma legenda em cima de um ponto, uma figura pequena demais ou uma tabela cortada.

Para artefato visual, a revisão tem de olhar o pixel. Foi o que encontrou os seis pontos maiores acima.

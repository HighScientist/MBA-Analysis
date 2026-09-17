# Metodologia

**Projeto:** Representações moleculares e algoritmos supervisionados na predição de
bioatividade e de energia de ligação em inibidores de EGFR
**Autor:** Aryel José Alves Bezerra · **Orientador:** Edilson José Rodrigues
**Curso:** MBA em Data Science & Analytics (USP/Esalq)

Este documento é a descrição técnica completa do que o pipeline faz e por quê. Ele é a
ponte entre a seção *Implementação de Algoritmo(s) de Machine Learning* do TCC — que é
necessariamente concisa, e cujo nome vem do template oficial da temática — e a
implementação em `src/egfr_qsar/`. O plano de execução está em
[`plano_consolidacao.md`](plano_consolidacao.md); a convenção da árvore de saídas, em
[`../reports/README.md`](../reports/README.md).

---

## 1. Delineamento

Pesquisa **experimental aplicada**, quantitativa e computacional, sob a abordagem de
desenho de fármacos baseado em ligante. Usa dados secundários públicos (ChEMBL); não
envolve sujeitos humanos ou animais, e portanto dispensa submissão a Comitê de Ética.

O delineamento cruza quatro fatores:

| Fator | Níveis |
|---|---|
| Representação molecular | 15, agrupadas em 1D, 2D, 3D e fingerprints |
| Algoritmo | 15 clássicos ao todo — 12 aplicáveis a classificação, 13 a regressão, duas delas referências triviais — e 7 arquiteturas profundas |
| Esquema de partição | aleatório estratificado; por esqueleto de Murcko |
| Alvo de predição | classificação de atividade; regressão de pIC50; regressão de ΔG, um alvo por conformação de receptor |

### Perguntas de pesquisa

1. Qual representação molecular maximiza o poder preditivo em cada tarefa, e o ganho
   sobre um piso constitucional explícito justifica o custo de computá-la?
2. Qual algoritmo é mais robusto por combinação representação × tarefa, e algum deles
   supera de forma distinguível as referências triviais?
3. Quanto do desempenho aparente decorre da estrutura de séries de análogos do conjunto,
   medido pela diferença entre os dois esquemas de partição?
4. A energia de ancoragem é predizível a partir da estrutura do ligante, e ela carrega
   informação além da que os descritores já carregam?
5. Quais descritores e subestruturas o melhor modelo usa, e isso é compatível com o
   farmacóforo conhecido do sítio ATP do EGFR?

---

## 2. Decisões metodológicas e o que as motivou

Esta seção existe porque várias decisões deste pipeline divergem do que é praticado com
mais frequência, e cada divergência tem uma razão empírica.

### 2.1 Faixa de atividade plausível

O conjunto bruto contém registros com pIC50 até 17,3 — uma concentração inibitória de
5 aM, fisicamente impossível para um ensaio bioquímico. Registros fora de
`pIC50 ∈ [3, 12]` (de 1 mM a 1 pM) são erro de unidade ou de anotação na fonte, e são
descartados com contagem. **Efeito medido: 50 registros de 18.363.**

### 2.2 Concordância entre réplicas

Duplicatas por InChIKey são agregadas pela mediana, mas apenas quando concordam.
Compostos cujas medidas repetidas divergem mais que uma unidade de log são descartados
inteiros: a mediana de medidas irreconciliáveis não é uma estimativa melhor, é um número
que esconde o problema. **Efeito medido: 1.262 compostos de 10.336.**

### 2.3 Anotação de variante do alvo

O identificador `CHEMBL203` agrega ensaios contra o EGFR selvagem e contra os seus
mutantes. Como a afinidade de um mesmo ligante difere em ordens de grandeza entre
variantes, essa heterogeneidade introduz variância que nenhum descritor do ligante pode
explicar. A descrição textual dos 1.910 ensaios de origem foi recuperada e classificada
por variante; a composição é reportada e a limitação, declarada.

### 2.4 Limpeza dentro da validação cruzada

A limpeza de descritores contínuos — remoção por ausência, imputação, variância nula,
redundância por correlação — é implementada como um transformador scikit-learn
(`DescriptorCleaner`) que aprende no fold de treino e aplica ao de teste. Aplicá-la à
matriz inteira antes de particionar vaza informação: a mediana de imputação e a matriz
de correlação passariam a conhecer as amostras de teste.

### 2.5 Fingerprints binários não são tratados como contínuos

Fingerprints não recebem limpeza (não há ausentes; variância nula é informação legítima
sobre raridade de subestrutura) nem escalonamento com desvio-padrão. E trocam a família
de Naive Bayes: `BernoulliNB` modela variáveis de Bernoulli, que é exatamente o que um
bit é. Usar `GaussianNB` ali é erro de especificação que passa despercebido porque ainda
produz um número.

### 2.6 Referências triviais obrigatórias

Um preditor da classe maioritária (`dummy`) e o vizinho mais próximo (`knn1`) entram na
comparação em pé de igualdade e são executados **primeiro**. A justificativa é empírica:
a literatura documenta que métodos de vizinhança alcançam desempenho próximo ao do
estado da arte em predição de bioatividade, e o conjunto aqui tem similaridade mediana de
0,75 aos cinco vizinhos mais próximos — precisamente o regime em que isso acontece.

### 2.7 Halving sucessivo em vez de busca exaustiva

A busca aleatória exaustiva no laço interno foi **medida** em 3,4 h por combinação para o
SVM sobre ECFP4 (9.074 × 2.048) — inviável para centenas de combinações. O halving
sucessivo avalia muitos candidatos em uma fração da amostra e promove só os melhores,
custando cerca de 14 ajustes completos por fold externo em vez de 61. O orçamento de
candidatos é idêntico entre algoritmos, que é a condição para a comparação ser justa.

Consequência prática registrada: resultados obtidos com os dois procedimentos **não são
comparáveis entre si**, porque a diferença de orçamento de busca se confunde com
diferença de desempenho. Os cinco resultados produzidos com busca exaustiva antes desta
mudança foram descartados.

### 2.8 SVM sem calibração de Platt

`SVC(probability=True)` roda uma validação cruzada interna de cinco folds a cada ajuste,
multiplicando por cinco o custo do algoritmo mais caro do delineamento. As métricas de
ranqueamento usadas — AUC-ROC e AUC-PR — precisam apenas de um escore monotônico, e a
`decision_function` fornece isso.

### 2.9 Fila ordenada por custo

As 743 combinações são executadas em ordem crescente de custo por algoritmo. Assim, a
cada algoritmo concluído existe um **bloco completo** — todas as representações, os dois
esquemas, as duas tarefas — que é exatamente o que o teste de Friedman exige. Uma
varredura interrompida no meio ainda produz análise válida.

### 2.10 Comparação estatística com poder declarado

O valor crítico do pós-hoc de Nemenyi é **calculado** da distribuição da amplitude
studentizada, e não lido de tabela: as tabelas publicadas param em torno de trinta
modelos, e este delineamento compara mais que isso. O cálculo foi validado contra a
tabela publicada onde as duas existem (concordância na quarta casa decimal).

Com cinco folds e dezenas de modelos, a diferença crítica pode superar a própria
amplitude de ranques — situação em que o pós-hoc não distingue nada. O relatório declara
isso explicitamente em vez de apresentar um diagrama silencioso sobre a limitação, e a
inferência dirigida fica com os contrastes declarados a priori.

### 2.11 Filtros de triagem calibrados contra os fármacos do alvo

O alerta estrutural de Brenk dispara em erlotinibe, gefitinibe e lapatinibe, pelo padrão
`Aliphatic_long_chain`, que casa com as cadeias solubilizantes desses compostos — um
elemento de projeto, não uma responsabilidade. Um filtro que elimina 100% dos fármacos
aprovados do alvo mede o quimiotipo, não risco. Ele passou a ser reportado, não aplicado.

Os limiares de druglikeness foram calibrados medindo os seis inibidores aprovados
(MW 393–581, LogP 3,4–6,1, QED 0,18–0,52, rotáveis 7–11, TPSA 69–106, até duas violações
de Lipinski). O funil verifica a cada execução que os seis sobrevivem; se algum não
sobreviver, a triagem não prossegue.

### 2.12 Ancoragem: gate antes do uso

Nenhum ΔG entra como variável-alvo antes de quatro checagens: reancoragem com RMSD
inferior a 2 Å, verificação de plausibilidade física, correspondência entre arquivo e
banco, e reprodutibilidade entre corridas independentes. O gate revelou dois problemas
que **não se manifestariam como erro**: a caixa de grade de 22,5 Å era pequena para o
lapatinibe (raio máximo de 11,2 Å a partir do centroide) e vinte corridas não amostravam
o suficiente. O AutoDock produz um valor de energia de qualquer forma.

Elementos sem parametrização no campo de força AutoDock 4.2 — boro, selênio, silício —
excluem o composto do docking, com contagem registrada (23 de 9.074).

---

### 2.13 A energia de ancoragem é alvo, e não atributo

O ΔG estimado pela ancoragem entra no delineamento como **variável-resposta**, com um alvo
por conformação de receptor (`docking_1M17`, `docking_1XKK`, `docking_3W2O`). A alternativa
— usá-lo como atributo adicional dos modelos de bioatividade — responderia a outra
pergunta: "o escore de ancoragem melhora a predição de potência?". A pergunta deste
trabalho é "a estrutura do ligante prediz o escore de ancoragem?", que é comparável às
outras duas porque mantém o mesmo espaço de atributos em todos os alvos.

Um alvo de ancoragem só entra na varredura quando a tabela consolidada existe e cobre ao
menos metade do conjunto curado (`modeling.targets.MIN_DOCKING_COVERAGE`). Compostos sem
energia — os excluídos por conterem elemento sem parametrização no campo de força — ficam
de fora **daquele alvo**, sem afetar os demais. O `n` efetivo de cada alvo é registrado no
resultado e na tabela de tempos.

### 2.14 Controle negativo por embaralhamento de rótulos

As referências triviais estabelecem o piso do **algoritmo**: quanto se obtém sem aprender
nada de estrutura. Elas não estabelecem o piso do **delineamento**: quanto se obtém com um
modelo real sobre rótulos sem relação alguma com a molécula. A segunda pergunta é a do
embaralhamento, e ela importa num conjunto dominado por séries de análogos, em que a
estrutura de grupos por si só carrega informação.

Uma armadilha de implementação merece registro porque quase produziu um resultado falso.
O `permutation_test_score` do scikit-learn aceita `groups` e o usa para **duas** coisas:
restringir a partição e restringir a permutação ao interior de cada grupo. A segunda
esvazia o teste sobre séries de análogos — permutar rótulos dentro de um esqueleto cujos
membros têm atividade parecida devolve quase o mesmo vetor. Medido antes da correção:
AUC-ROC de **0,89** sob rótulos supostamente aleatórios. A implementação da etapa 6b faz a
permutação **global** e passa o agrupamento apenas ao particionador; com isso o controle
devolve 0,501 ± 0,008 contra 0,907 observado.

O valor-p segue a convenção de Ojala e Garriga, com o observado incluído na contagem, o
que impede um p igual a zero. Os hiperparâmetros são os já escolhidos pela varredura, e
não uma busca por permutação: um modelo que não encontra sinal em rótulos aleatórios não o
encontra com outro hiperparâmetro, e refazer a busca multiplicaria o custo sem mudar a
conclusão.

### 2.15 Conformidade com o template oficial

A estrutura do TCC não é escolha editorial: ela vem do template do MBA para a temática de
**Implementação de Algoritmo(s) de Machine Learning**, guardado em `reports/templates/`.
Ele difere do template genérico em três pontos, e o gerador seguia os do genérico até que
os arquivos oficiais entrassem no repositório:

| | Template genérico | Template de Machine Learning |
|---|---|---|
| 1ª seção | Introdução | **Considerações Iniciais** |
| 2ª seção | Metodologia / Material e Métodos | **Implementação de Algoritmo(s) de Machine Learning** |
| Apêndices | — | **depois** das Referências |
| Limite de páginas | 30 | **50** (concedido a Data Science & Analytics nesta temática) |

Restrições adicionais que o template impõe e que o gerador respeita: Considerações
Iniciais em no máximo duas páginas, sem subtópicos, tabelas ou figuras; Conclusão em no
máximo **dois parágrafos**, sem tabela nem figura; Agradecimento em no máximo três linhas;
resumo em parágrafo único de até 250 palavras, no pretérito perfeito do indicativo, com
até cinco palavras-chave distintas das do título.

A sequência está declarada em `config.yaml` (`reporting.tcc.sections`) e verificada por
teste sobre o `.docx` gravado, não sobre o código que o gera — um documento entregue com
"Introdução" no lugar de "Considerações Iniciais" é reprovado na conferência de formato
antes de qualquer juízo de mérito.

---

### 2.16 Onde a inferência dirigida pode repousar

A execução completa do delineamento expôs que **duas das três vias de inferência previstas
não têm poder**, e a descoberta só foi possível porque o delineamento foi executado até o
fim. Registrá-la importa mais do que o resultado que ela restringe.

**O pós-hoc de Nemenyi separa os extremos, não o pódio.** Com 187 a 202 combinações
comparadas e cinco partições externas, a diferença crítica fica entre 156 e 170 postos. Ela
é menor que a amplitude de ranques observada, de modo que o teste não é inerte — ele
distingue a melhor combinação da pior. Mas deixa de 160 a 180 combinações indistinguíveis
da melhor, e essa faixa contém referências triviais nos dez blocos. A manchete, portanto,
não é sustentada pelo pós-hoc.

**Os contrastes declarados a priori não podem rejeitar.** O teste de Wilcoxon de postos
sinalizados é discreto: com `n` pares, o menor valor-p bilateral é `2/2ⁿ`. Com cinco folds
isso dá 0,0625 — já acima de 0,05 antes de qualquer correção — e 0,125 após Holm para dois
contrastes. O maior efeito observado entre eles, de 0,224 em R², sai como "não
significativo" por construção.

| Folds | 1 contraste | 2 contrastes (Holm) | |
|---:|---:|---:|---|
| 5 | 0,0625 | 0,1250 | sem poder |
| 6 | 0,0312 | 0,0625 | sem poder |
| 8 | 0,0078 | 0,0156 | com poder |

Nenhuma correção estatística resolve: é aritmética do número de folds, e aumentá-lo mudaria
todo o delineamento. O que se faz é parar de depender do valor-p ali. A função
`minimum_achievable_p` calcula o teto, e ele viaja junto com cada contraste nas colunas
`p_minimo_alcancavel` e `teste_tem_poder`. Sem isso, um `significativo = falso` sobre cinco
folds é indistinguível de ausência de efeito, e as duas leituras são opostas.

**O que sobra tem poder de sobra.** O contraste entre esquemas de partição pareia 135 a 172
combinações e devolve valores-p da ordem de 10⁻¹⁷ a 10⁻²⁷. O controle por embaralhamento
devolve o piso alcançável com cem permutações em todos os dez braços, com margem mínima de
0,393 sobre o máximo permutado. A inferência dirigida deste trabalho repousa nesses dois.

### 2.17 Uma armadilha do teste de permutação em conjuntos de análogos

O `permutation_test_score` do scikit-learn aceita um argumento de agrupamento e o usa para
**duas** coisas ao mesmo tempo: restringir a partição e restringir a permutação ao interior
de cada grupo. Num conjunto dominado por séries de análogos, a segunda esvazia o teste —
permutar rótulos dentro de um esqueleto cujos membros têm atividade parecida devolve quase
o mesmo vetor, e a hipótese nula fica quase idêntica à observação.

Medido neste projeto antes da correção: **AUC-ROC de 0,89 sob rótulos supostamente
aleatórios**, o que teria sido reportado como evidência de que o modelo não aprende nada.

A permutação correta é **global**: ela desfaz a associação entre estrutura e rótulo,
inclusive a parcela que vem do esqueleto, enquanto o agrupamento continua valendo apenas
para montar as partições. Com a correção, o mesmo braço devolve 0,501 ± 0,008 contra 0,907
observado.

---

### 2.18 Portões da geração dos documentos

Três condições reprovam a entrega de um documento como definitivo, verificadas por
`reporting.readiness.assess`:

**Figura obsoleta.** A checagem recalcula o SHA-256 de cada fonte declarada no registro de
proveniência e compara com o gravado. Uma figura gerada de uma versão anterior da tabela
de resultados abre normalmente, tem legenda plausível e mostra outra rodada — é o defeito
mais difícil de perceber lendo o documento e o mais fácil de detectar por resumo
criptográfico. Com `--strict`, a geração falha.

**Recorte reduzido a referências triviais.** Um braço do delineamento em que só `dummy` e
`knn1` produziram resultado não sustenta afirmação sobre representações nem sobre
algoritmos. Ele é declarado no resumo do próprio documento, e a declaração desaparece
sozinha quando a varredura preenche o recorte.

**Resultado pendente.** Um número que ainda não existe vira um marcador `[PENDENTE: ...]`
visível, nunca um valor plausível. O caso que motivou a regra: um teste de Wilcoxon
indefinido — todas as diferenças pareadas nulas — chegou impresso como `p = nan` no resumo
de um TCC.

### 2.19 Fechamento do funil: ancoragem dos candidatos priorizados

O funil da triagem terminava numa linha que anunciava uma etapa não executada —
"selecionados para ancoragem" —, e os candidatos priorizados não tinham energia alguma.
A etapa 13 fecha essa lacuna ancorando os 500 candidatos **sob o mesmo protocolo
validado** da etapa 7: mesmos três receptores, mesma grade, mesmas 50 corridas
independentes, mesma protonação a pH 7,4. Energia obtida sob outro protocolo não seria
comparável com a do conjunto curado, e a comparação é o motivo de a etapa existir.

O resultado que interessa não é a energia média dos candidatos. É a **concordância entre
as duas ordenações**: a priorização por modelo e a estimativa física são independentes —
o modelo vê a estrutura do ligante, a ancoragem vê o receptor —, de modo que a correlação
entre elas é um achado, e não uma verificação de consistência interna. Ela é calculada
por Spearman entre a probabilidade prevista de atividade e o ΔG de cada receptor.

### 2.20 Limites de página, medidos em renderizador real

O limite de 50 páginas do Manual era, até a última rodada, a única norma que nenhum gate
media. A paginação não existe no `.docx`: ela é decidida por quem renderiza o arquivo, e
`python-docx` enxerga parágrafos, não páginas.

`scripts/reporting/check_pagination.py` abre o documento num renderizador de verdade —
Microsoft Word por automação local, ou LibreOffice convertendo para PDF — e compara o
total com `reporting.tcc.max_pages`, além de medir a extensão das Considerações Iniciais
contra `initial_considerations_max_pages`. Sem renderizador o script **falha**, em vez de
passar: "não verificado" não é "aprovado".

O comprimento de uma seção é medido do seu título até o último parágrafo **com texto**
antes do título seguinte. A quebra de página com que cada seção se encerra é um parágrafo
vazio que já cai na página seguinte; contá-la faz toda seção parecer uma página mais longa
do que é, e foi exatamente esse o defeito da primeira versão do verificador — que acusou
uma seção conforme de estar fora da norma. A aritmética está coberta por teste.

### 2.21 O que os gates ainda não medem

Os verificadores deste trabalho conferem que **o que está escrito é verdadeiro**: números
vindos de artefato, citações resolvidas, figuras atuais, idioma consistente, páginas
dentro do limite. Nenhum deles confere a direção oposta — que **o que é verdadeiro está
escrito**.

A assimetria não é teórica. O parecer de 2026-09-16 encontrou um eixo inteiro do
delineamento executado e ausente do texto, quatro de cinco braços de interpretabilidade
calculados e não reportados, e metade de um experimento de incremento omitida. Nenhum
gate reclamou, porque nenhuma afirmação falsa havia sido feita — apenas afirmações
verdadeiras não haviam sido feitas.

Fica registrado como limitação do harness, e não como defeito corrigido: medir cobertura
de artefato pelo texto exigiria declarar, para cada artefato produzido, onde ele deve
aparecer — um acoplamento entre pipeline e redação que este trabalho não tem.

### 2.22 Compilar é o único teste definitivo do LaTeX

`check_latex.py` confere ambiente desbalanceado, chave solta, figura inexistente e símbolo
fora do ASCII. Nada disso alcança o que só aparece no compilador, e o primeiro defeito real
encontrado quando a compilação passou a rodar foi exatamente desses: o pacote `listings`
copia os bytes do arquivo sem decodificá-los, de modo que a primeira letra acentuada dentro
de uma listagem de código derruba a compilação inteira. O código deste trabalho tem
comentários em português; não era risco, era certeza. A correção é a tabela `literate` do
`\lstset`, que diz ao `listings` como imprimir cada caractere.

Por isso `scripts/reporting/export_pdf.py` é etapa do harness e não comando avulso: um
defeito que só o compilador vê precisa de um portão que chame o compilador. O script roda
duas passadas do `pdflatex` — a segunda estabiliza as referências internas — e o veredito
vem do PDF ter sido escrito **e** de o log não conter linha de erro, porque o código de
saída do `pdflatex` também é zero com aviso.

O mesmo script exporta os PDF do `.docx` do TCC e do artigo pelo Word, e confere o limite
de 50 páginas **sobre o PDF entregue**. `check_pagination.py` mede a repaginação de tela;
as duas contagens coincidiram na versão conferida, mas o arquivo que vai para a banca é o
PDF, e é sobre ele que a norma tem de valer.

Uma armadilha de contagem, registrada porque custou um número errado: varrer o PDF por
`/Type /Page` funciona no arquivo do pdfTeX e **falha em silêncio** no do Word, que guarda
os objetos de página dentro de fluxos comprimidos — a contagem dava zero. A fonte confiável
é o `/Count` da raiz da árvore de páginas, que os dois produtores escrevem em claro.

### 2.23 Referências cruzadas calculadas, não digitadas

O número de uma figura é atribuído na ordem de inserção, e o texto que a cita é escrito
antes dela. Um número digitado à mão sobrevive à inserção de uma figura acima dele e passa
a apontar para outra coisa: foi o que aconteceu com o diagrama de diferença crítica,
escrito como "Figura 5" e gravado como Figura 7.

As referências passaram a vir de `document.figure_count + 1`, e `check_cross_references`
confere, sobre o `.docx` gravado, que cada "Figura N" e "Tabela N" citada existe como
legenda. Sob `--strict`, uma referência quebrada reprova a geração. O mesmo defeito já
tinha ocorrido na numeração de seções do artigo, corrigido da mesma forma — o gerador
calcula, ninguém digita.

### 2.24 A apresentação da defesa

O Manual trata esta entrega em uma frase que define o projeto do gerador: *"não há norma
específica, apenas a exigência do uso do Template da Apresentação disponibilizado"*. Daí a
decisão central de `reporting.deck_pptx`: a apresentação **abre o template e escreve dentro
dele**, em vez de criar um `.pptx` do zero e imitar a identidade visual. Recriar
significaria reproduzir à mão o slide-mestre, o logotipo, a paleta e a tipografia — e
qualquer divergência violaria a única exigência que existe.

Duas outras frases do Manual viram restrição de código, não conselho:

**"A elaboração da apresentação deve ser baseada estritamente no conteúdo do TCC,
abstendo-se os autores da utilização de informações que não constam no trabalho."** O
conteúdo vem do mesmo `ResultsContext` que alimenta o TCC e as figuras são as mesmas já
embutidas no documento. Um valor que mudar no TCC muda na apresentação na próxima geração,
e um valor que não existe no TCC não tem como aparecer.

**"Recomenda-se evitar a utilização de slides com muitas informações."** `Deck.bullets`
**recusa** mais marcadores do que `MAX_BULLETS` e texto acima de `MAX_BULLET_CHARS`. E o
gerador confere o ritmo contra os 20 minutos de defesa, descontando capa e encerramento, que
não consomem tempo de fala: um roteiro com mais slides de conteúdo do que minutos reprova.

Duas armadilhas do formato, registradas porque as duas falharam em silêncio:

**Identificador de relação reaproveitado.** A primeira versão tirava o slide de
encerramento da ordem no construtor e o reinseria no fim. O elemento guardado carrega um
`rId`, e o `python-pptx` reaproveitou esse identificador ao criar um slide novo — a
apresentação terminava com o slide errado e o pacote gravava a mesma parte duas vezes.
A correção é não mexer em identificador: os elementos são reordenados dentro da própria
árvore, e o slide de exemplo do template só é descartado depois que todos os slides novos
existem.

**Constante de formato errada.** `SaveAs` com `2` devolve "não é possível salvar como um
arquivo do PowerPoint 3, 4 ou 95" — a constante do PDF é `32`. A mensagem não diz que a
constante está errada, o que torna o erro mais fácil de repetir do que de diagnosticar.

### 2.25 Notebooks: análise na tela, figura no documento

Os notebooks são gerados por `scripts/build_notebooks.py` e executados como portão — um
notebook que não roda é documentação falsa, e a única defesa contra escrever célula contra
chave inexistente é executar. A refatoração de 2026-09-17 levou o conjunto de cerca de 70
para 128 células, com diagramas de fluxo em Mermaid e leitura interpretativa após cada
análise.

As vistas vêm de `egfr_qsar.viz.explore`, módulo separado de `viz.figures`. A separação é
**por destino, e não por estilo**:

`figures`
: o que entra no TCC, no artigo e na apresentação. Matplotlib apenas, largura de coluna de
  periódico, paleta Okabe–Ito, PDF e PNG com proveniência ao lado.

`explore`
: o que se lê na tela. Pode ser interativo — é para isso que o Plotly serve —, pode ser
  denso, pode mostrar o conjunto inteiro em vez do recorte que cabe numa página.

Nenhuma vista de `explore` entra num documento, porque um gráfico interativo não existe
dentro de um `.docx`: sobraria uma imagem estática pior do que a que o módulo de figuras já
produz. Quando uma vista exploratória revela algo publicável, a figura correspondente é
**escrita em `figures`**, com proveniência — foi assim que a concordância entre receptores
entrou no documento.

Uma armadilha metodológica registrada: distância euclidiana sobre descritores não
padronizados é dominada pela coluna de maior amplitude, de modo que a "vizinhança" de um
bloco contínuo seria a vizinhança do seu peso molecular. As vistas que medem vizinhança
padronizam os blocos contínuos e mantêm Jaccard nos binários, onde padronizar destruiria o
significado do bit.

### 2.26 Revisão de artefato visual olha o pixel

Os verificadores deste trabalho conferem citação, idioma, paginação, referência cruzada,
aditividade do SHAP e compilação do LaTeX. **Nenhum deles vê uma legenda em cima de um
ponto de dado, uma figura pequena demais ou uma tabela cortada pela borda.**

O parecer da apresentação foi feito sobre os slides exportados em PNG, um por um, e
encontrou seis defeitos maiores que não aparecem em revisão de código — inclusive um ponto
de dado coberto pela legenda numa figura que está publicada no TCC. Para artefato visual, a
revisão tem de renderizar e olhar.

### 2.27 Notebooks gravados com as saídas, e a auditoria que isso exige

A decisão anterior era gravar os notebooks **sem** saídas: saídas em base64 incham o
repositório e cada reexecução produz um diff grande. O autor pediu o contrário — quer abrir
o notebook e ler o resultado sem reexecutar —, e o custo foi aceito: os doze notebooks
passaram de cerca de 80 KB para **7,7 MB**. `--strip-outputs` grava sem saídas para quando
o que importa é o diff.

Isso cria um modo de falha novo, e é preciso dizer qual: **uma célula que constrói uma
figura e não a exibe não falha**. Ela executa, não levanta exceção, e deixa o notebook com
uma célula silenciosa onde deveria haver um gráfico. O portão de execução não pega, porque
não há erro a pegar.

`scripts/reporting/check_notebooks.py` pega. Ele cruza, por célula: se a célula produz
figura, se ela chama `plt.show()` — ou `explore.show_interactive`, no Plotly —, e se há
saída de imagem gravada no arquivo. Na primeira execução encontrou quatro células mudas,
em três notebooks diferentes.

**Dois tipos de saída para o Plotly, por motivos diferentes.** O tipo MIME nativo do Plotly
é renderizado offline pelo JupyterLab e pelo VS Code, a partir do próprio arquivo; o PNG é
o que aparece em visualizador que não conhece esse tipo — o do GitHub, por exemplo. Faltando
o primeiro, o gráfico deixa de ser interativo; faltando o segundo, desaparece para metade
dos leitores. `show_interactive` emite os dois, e a auditoria exige os dois.

Uma armadilha do renderizador, registrada: `pio.renderers.default = "notebook_connected"`
grava a figura como HTML que busca `plotly.js` e MathJax num **CDN**. Sem internet, a célula
aparece vazia. O renderizador correto para notebook gravado é `plotly_mimetype`.

### 2.28 Referência cruzada tem duas direções

A checagem de referências cruzadas nasceu de um defeito concreto — o diagrama de diferença
crítica escrito como "Figura 5" e gravado como Figura 7 — e resolveu **metade** do
problema: verificava que toda citação tinha destino, nunca que toda legenda tinha citação.

O documento passou por ela com **oito das catorze figuras órfãs**, e o portão reportava
"sem problemas". A lição não é sobre figura: é que um verificador escrito a partir de um
defeito concreto tende a cobrir exatamente aquele defeito e a sua direção, e a direção
inversa precisa ser perguntada explicitamente.

`reporting.crossrefs` vive no pacote porque os dois geradores o usam — o artigo não tinha
portão nenhum —, verifica as duas direções e aceita a forma plural da citação, que é
legítima e que a primeira versão do padrão não reconhecia. Tabelas com rótulo próprio
(`Table S1`) ficam fora da contagem sequencial: as suplementares do artigo eram citadas
como *Supplementary Table S1* e legendadas como *Table 6*, de modo que quem procurasse a S1
encontrava outra tabela.

---

## 3. Pipeline, etapa a etapa

| # | Etapa | Módulo | Script |
|---|---|---|---|
| 0 | Registro de ambiente | `utils.environment` | `00_environment.py` |
| 1 | Curadoria auditável | `curation.funnel` | `01_curate.py` |
| 1b | Anotação de variante | `data.assay_annotation` | `01b_annotate_variants.py` |
| 2 | Confôrmeros 3D | `descriptors.conformers` | `02_conformers.py` |
| 3 | 15 representações | `descriptors.featurizers` | `03_descriptors.py` |
| 4 | Receptores + grades | `docking.receptor`, `docking.grids` | `04_prepare_receptors.py` |
| 5 | Gate de reancoragem | `docking.runner` | `05_validate_docking.py` |
| 6 | Nested CV | `modeling.nested_cv`, `modeling.targets` | `06_modeling.py` |
| 6b | Controle negativo (embaralhamento) | `modeling.splits` | `06b_yscrambling.py` |
| 6c | Ganho incremental do ΔG | `modeling.nested_cv` | `06c_docking_increment.py` |
| 7 | Campanha de ancoragem | `docking.runner` | `07_dock_ligands.py` |
| 8 | Arquiteturas profundas | `deep.*` | `08_deep_learning.py` |
| 9 | Figuras descritivas | `viz.figures` | `09_figures_eda.py` |
| 10 | Testes estatísticos | `analysis`, `modeling.compare` | `10_analysis.py` |
| 10b | Figuras dos controles | `viz.figures` | `10b_figures_controls.py` |
| 11 | Interpretabilidade | `interpretability.shap_analysis` | `11_interpretability.py` |
| 12 | Triagem prospectiva | `screening.*` | `12_screening.py` |
| 13 | Ancoragem dos candidatos | `docking.runner` | `13_dock_candidates.py` |

### 3.1 Representações

| Grupo | Representações | Atributos |
|---|---|---|
| 1D | constitutional | 45 |
| 2D | rdkit, mordred2d, admet | 217, 1.613, 15 |
| 3D | mordred3d, shape3d, e3fp | 213, 71, 1.024 |
| FP | ecfp4, ecfp6, fcfp4, maccs, rdkitfp, atompair, torsion, avalon | 167–2.048 |

O grupo 1D existe como **piso explícito**: uma representação que não o supere não está
agregando topologia útil.

### 3.2 Receptores

| PDB | Estado | Ligante | Papel |
|---|---|---|---|
| 1M17 | WT, conformação ativa | erlotinibe (AQ4) | inibidor tipo I na dobradiça |
| 1XKK | WT, conformação inativa | lapatinibe (FMM) | αC-out, bolso posterior aberto |
| 3W2O | T790M/L858R | TAK-285 (03P) | duplo mutante resistente |

Caixa de 30 Å de aresta (80 pontos × 0,375 Å), 50 corridas independentes de algoritmo
genético lamarckiano por ligante.

---

## 4. Reprodutibilidade

- Semente global 42, propagada por `utils.seeds.set_global_seed`.
- Configuração central; sem valores mágicos no código.
- A etapa 0 grava `reports/tables/ambiente.json` com a versão de cada biblioteca que
  participa do cálculo e a release do ChEMBL corrente na consulta. A tabela entra como
  apêndice dos dois documentos.
- Cada figura grava `<figura>.provenance.json` com SHA-256 da fonte, `n` plotado e as
  mesmas versões de biblioteca.
- A geração dos documentos **consulta** esse registro e reprova, sob `--strict`, se alguma
  figura embutida vier de uma versão anterior da sua fonte.
- Cada referência passa por resolução de identificador antes de ser citada; o build da
  bibliografia reprova se alguma não resolver. As obras que não emitem identificador —
  atas de conferência, JMLR — são conferidas na fonte oficial e declaradas como tais. O
  portão estabelece que a obra citada existe e é a que se supunha; **não** estabelece que
  ela sustente a afirmação onde está, o que permanece responsabilidade do autor.
- As normas de formatação do TCC são verificadas por 30 testes automatizados.
- A integridade de citação é checada nas duas direções antes de o documento ser gravado.
- Notebooks são regerados a partir de um único gerador e **executados** como prova de
  paridade com a API do pacote.

---

## 5. Ameaças à validade e mitigações

| Ameaça | Mitigação |
|---|---|
| Vazamento por análogos entre treino e teste | Partição por esqueleto nos dois laços da nested CV |
| Vazamento pela limpeza de descritores | Limpeza como transformador ajustado só no treino |
| Viés de seleção de hiperparâmetro | Nested CV com orçamento de busca igual entre algoritmos |
| Ganho aparente indistinguível de trivial | Referências triviais na mesma comparação |
| Desbalanceamento de classes | MCC e AUC-PR ao lado da AUC-ROC |
| Extrapolação não declarada na triagem | Domínio de aplicabilidade com limiar calibrado |
| Escore de ancoragem sem validação | Gate de reancoragem antes de qualquer uso |
| Efeito de tamanho confundido com reconhecimento | Correlação MW/LogP × alvo reportada como controle |
| Citação fabricada | Gate de resolução de identificador que reprova o build |

---

## 6. Limitações

1. **Heterogeneidade de variante.** O alvo agrega ensaios contra receptor selvagem e
   mutantes; a variância resultante não é explicável por descritor de ligante.
2. **Ruído de rótulo.** Medidas de IC50 agregadas de fontes distintas impõem um piso ao
   erro de qualquer regressão, da ordem de 0,5 a 0,7 unidades de log.
3. **Conformação única.** Descritores 3D partem do confôrmero de menor energia no vácuo,
   que não é necessariamente a conformação bioativa.
4. **Ancoragem simplificada.** Um protômero por composto, receptor rígido.
5. **Poder do pós-hoc.** Com cinco folds, o Nemenyi tem pouco poder para separar dezenas
   de modelos; a inferência dirigida repousa nos contrastes declarados a priori.
6. **A partição por esqueleto também é otimista.** A literatura documenta que ela ainda
   superestima o desempenho prospectivo; os valores devem ser lidos como teto.

# Changelog

## [Consolidação para entrega] — 2026-10-04

Auditoria completa do TCC contra o Manual e contra as tabelas do pipeline, e fechamento dos
achados. 176 testes; `ruff` e `mypy` limpos.

### TCC
- Título reduzido a 15 palavras (limite do Manual); logo do programa no cabeçalho, extraída
  do template oficial; metadados do documento com o nome do autor, e não o do `python-docx`.
- Referências no padrão do item 19.1 (volume, número, páginas, periódico por extenso,
  título em caixa de frase), a partir de `docs/bibliography/crossref-metadata.json`, gerado
  por `scripts/bibliography/enrich_crossref.py`.
- Texto em pretérito perfeito e forma impessoal; siglas definidas; numeração de tabelas dos
  apêndices reiniciada; decimais com vírgula; Resumo com a conclusão.
- Afirmação corrigida: o eixo profundo **não** foi avaliado sob o mesmo protocolo (sem busca
  de hiperparâmetros). Contagem de esqueletos: 3.397, e não 3.398 (o `NaN` era contado).
- Limitações ampliadas: estereoisômeros na partição por esqueleto, parada antecipada do eixo
  profundo, hiperparâmetros-padrão em SHAP e triagem, margem do 1XKK, escala de ΔG e tamanho.
- Nova versão sobre o template genérico, condensada (30 páginas): `make tcc-generic`.

### Correções do relatório de formatação do MBA
- Referências no modelo do Manual: periódico sem sufixo de DOI, preprints e software com "Disponível em" e data de acesso, trabalhos de eventos no modelo de Anais, todos os autores sem "et al." e título em caixa de frase. Dados que o Crossref não traz ficam em `docs/bibliography/reference-overrides.json`.
- Título sem sigla em inglês, "Agradecimentos", resumo sem "concluiu-se que", "fator três", OECD por extenso na primeira citação, painéis de figura em maiúscula, apêndice único sem letra e citado no texto.
- Novo gate `scripts/reporting/check_float_calls.py`: toda figura e tabela é chamada no parágrafo anterior.

### Estilo
- Prosa do TCC, do manuscrito e da apresentação reescrita em registro acadêmico: sem travessões como recurso de estilo (zero nos documentos de entrega), sem construções retóricas e com frases curtas. Ressalvas de metodologia declaradas uma vez, em tom factual. O manuscrito passou a declarar as mesmas ressalvas do TCC.
- Referências do manuscrito com título em caixa de frase, volume e páginas.

### Identidade
- Nenhum documento de entrega, tabela derivada, notebook ou código cita nome de empresa ou CPF. A biblioteca externa de triagem é chamada de "biblioteca externa de diversidade", o identificador dela vira `library_id` (a coluna de origem vem de `EGFR_SCREENING_ID_COL`), e o e-mail do autor vem de `EGFR_AUTHOR_EMAIL`, fora do repositório. O conflito de interesse segue declarado, sem nomear a empresa.
- Relato corrigido onde divergia dos dados: legenda da Figura 5 (representações, não combinações), maior diferença dos contrastes (é a da classificação), nota da tabela de controles, contagem dos controles positivos e redação de duas frases do deck e do artigo.

### Código e repositório
- `egfr_qsar.docking.gate`: a reancoragem passa a ser verificada pelo **conteúdo** de
  `docking_validation.json`, e não pela existência do arquivo, nas etapas 7 e 13 e na
  construção dos alvos de ΔG. A etapa 5 sai com código 1 se algum receptor reprovar.
- Notebooks: saídas sem o nome de usuário nem o caminho do ambiente.
- CI reescrito para `uv`; removidos `requirements.txt` e `scripts/setup_env.sh`, que
  apontavam para o `environment.yml` extinto. `.gitattributes` fixa LF.
- E-mail de contato do Crossref vem de `CROSSREF_MAILTO`, não do código.

## [Documentação alinhada ao estado real] — 2026-09-17

Auditoria de todos os markdown contra o que o repositório faz hoje. Quatro arquivos
estavam desatualizados, um deles de forma perigosa.

### `AGENTS.md` — reescrito
- Mandava criar o ambiente com `conda env create -f environment.yml`. O ambiente é um venv
  gerenciado por `uv`, criado por `make env`: um agente que seguisse o arquivo montaria um
  stack diferente do que gerou os resultados.
- **Não dizia nada sobre `utils/`.** Um agente que rodasse `git add -A` re-adicionaria os
  PDF institucionais que trazem o CPF do estudante em todas as páginas. Agora a proibição
  está escrita, com o motivo e com o alerta sobre a varredura que pula nomes acentuados.
- Acrescentados: a variável `EGFR_SCREENING_CSV`, os pré-requisitos externos (WSL2, Word,
  PowerPoint, TeX), a tabela dos sete portões com o que cada um pega, a distinção entre
  `viz.figures` e `viz.explore`, e a regra de nunca digitar número de figura.

### `notebooks/README.md` — reescrito
- Dizia "os dez notebooks" (são doze) e tinha uma seção inteira explicando por que eles
  eram gravados **sem** saídas, somando 56 KB. São gravados **com** as saídas e somam 8 MB,
  desde a rodada anterior.
- A tabela listava dez notebooks com nomes e ordem antigos.
- Documentado o modo de falha que a troca cria — célula que constrói figura e não a exibe
  não falha, só fica muda — e a armadilha do renderizador `notebook_connected`, que grava
  HTML dependente de CDN.

### `docs/data_dictionary.md` — reescrito
- Documentava três tabelas que **não existem**: `model_comparison.csv`,
  `wilcoxon_classification.csv` e `wilcoxon_regression.csv`.
- As colunas do conjunto curado estavam erradas: listava `standard_value`, que não existe,
  e faltavam oito colunas reais, incluindo `murcko_scaffold` — o grupo da partição.
- Afirmava que as matrizes de representação carregam `smiles`, `pIC50` e `active`; elas
  têm **só** `inchikey`. Os prefixos de coluna também estavam errados.
- Listava cinco representações; são quinze, agora tabeladas com dimensão, contagem e tipo.
- Acrescentado o inventário completo de `reports/tables/`, incluindo os artefatos de
  controle, ancoragem, interpretabilidade e triagem que não existiam quando o dicionário
  foi escrito.

### Demais arquivos
- `config/README.md`: acrescentada a variável de ambiente, a nota sobre os templates não
  versionados e a restrição de orçamento de busca.
- `data/README.md`: `make data` não existe; os confôrmeros estão em
  `data/interim/conformers.sdf` e não numa pasta de `processed/`.
- **Resíduos removidos** a pedido do autor: `data/processed/_legacy_10372/` (50 MB, as
  matrizes do conjunto de 10.372 compostos anterior à curadoria atual, com o
  `mordred.parquet` único que hoje é `mordred2d`/`mordred3d`) e
  `data/processed/docking/_smoke/` (saída do teste de fumaça do AQ4). Nada no código os
  referenciava. Não são regeneráveis por `make descriptors`: foram calculados sobre um
  conjunto que já não existe como artefato — o que é consistente com vir de um orçamento
  descartado.
- **`environment.yml` removido** do disco e do índice (`git rm`). Era resíduo rastreado da
  fase conda, referenciado por nada, e contradizia o `make env` documentado.
- `README.md`: pré-requisitos externos, variável de ambiente, nota sobre `utils/`, e a
  contagem de notebooks.
- `reports/README.md`: declarado explicitamente que **nada** em `reports/` é versionado
  além do próprio README, e como publicar as entregas se o autor quiser.
- `CLAUDE.md`: comandos novos, as 18 etapas, a separação `figures`/`explore`, a regra de
  `utils/` e a etapa 13 entre as longas retomáveis.
- `environment.yml`: resíduo da fase conda, rastreado e referenciado por nada. Recebeu
  aviso de obsolescência no topo em vez de ser apagado — é arquivo do autor.

### Correção de um número meu
Escrevi "51 testes automatizados" no README e na metodologia; a contagem verificada é
**48** de formatação e documento, de um total de 121. Corrigido antes de fechar — o tipo de
defeito sobre o qual o parecer final reclama.

## [Parecer final: o portão que olhava para um lado só] — 2026-09-17

Rodada de encerramento, com o quarto e último parecer — o primeiro a cobrir o conjunto:
TCC nos dois formatos, artigo, apresentação, notebooks e o harness que produz os quatro.
Nenhum ponto maior dos três pareceres anteriores reincidiu.

### O achado
- **Oito das catorze figuras do TCC nunca eram citadas no texto.** E oito das nove do
  artigo, mais cinco tabelas no primeiro e três no segundo: vinte e quatro legendas órfãs.
  Uma figura que o texto não chama é uma figura que o leitor não sabe quando olhar.
- A causa importa mais que o defeito. O projeto **tinha** portão de referências cruzadas,
  criado dois dias antes, e ele verificava **uma direção só**: que toda "Figura N" citada
  existisse como legenda. A inversa — que toda legenda fosse citada — nunca foi verificada,
  e o portão reportava "sem problemas" num documento com maioria de figuras órfãs.

### Correções
- `reporting.crossrefs`: a checagem saiu do script e foi para o pacote, passou a verificar
  **as duas direções**, e é usada pelos dois geradores — o artigo não tinha portão nenhum.
  Sob `--strict`, legenda órfã reprova a geração.
- Vinte e quatro chamadas de texto acrescentadas, cada uma no parágrafo que discute a
  figura, com o número vindo de `figure_count` e nunca digitado.
- **As tabelas suplementares do artigo eram citadas por um nome e legendadas por outro:**
  o texto remetia a *Supplementary Table S1* e a legenda dizia *Table 6*. `ArticleDocument.
  table` aceita rótulo próprio, e elas passaram a ser *Table S1* e *Table S2*, fora da
  contagem sequencial.
- O plural não contava como citação: "as Figuras 5 e 6" não casava com um padrão que
  exigia singular seguido de dígito. Corrigido, inclusive para o conector `and`.

### Auditoria do conjunto
- **Consistência numérica entre TCC e artigo:** onze números-chave conferidos, zero
  divergência.
- **Higiene:** 73 figuras, todas com PDF e proveniência, nenhuma órfã; nenhum módulo do
  pacote sem referência; nenhuma proveniência sem figura.
- Removido o carregador de módulo que existia nos testes só para alcançar a função que
  passou a viver no pacote.

### Estado final
- TCC **42 de 50 páginas** (14 figuras, 7 tabelas), artigo 30 páginas, apresentação 21
  slides, quatro PDF de entrega, doze notebooks com as saídas gravadas.
- 1.920 combinações clássicas sem falha, 28 profundas, 27.153 ancoragens do conjunto curado
  e 1.500 dos candidatos priorizados.
- **121 funções de teste**; `ruff` e `mypy` limpos em 55 arquivos.
- Quatro pareceres em `docs/peer_review/`, o último em `parecer_final_2026-09-17.md`.

### O que fica aberto, declarado
- A assimetria de §2.21 e §2.26: os portões conferem que o escrito é verdadeiro, nenhum
  confere que o verdadeiro está escrito, nem que o desenhado está legível. Foi a causa de
  quase todo achado das últimas três rodadas.

## [Notebooks com saídas gravadas e auditoria de exibição] — 2026-09-17

Rodada curta e de uma decisão só, pedida pelo autor: os notebooks passam a ser gravados
**com as saídas**, para poderem ser lidos como documento sem reexecução.

### A decisão e o seu custo
- `--execute` grava as saídas de volta no `.ipynb`. Os doze notebooks foram de cerca de
  80 KB para **7,7 MB** — cada imagem vai em base64 —, e cada reexecução produz diff
  grande. `--strip-outputs` grava sem saídas para quando o diff limpo é o que importa.
- Toda célula que produz figura termina em `plt.show()`; no Plotly, em
  `explore.show_interactive`, que emite a versão interativa **e** um PNG de recuo.

### O modo de falha que a decisão cria
- **Uma célula que constrói figura e não a exibe não falha.** Executa, não levanta exceção,
  e deixa uma célula muda onde deveria haver gráfico. Nenhum portão de execução pega isso,
  porque não há erro a pegar.
- `scripts/reporting/check_notebooks.py` cruza, por célula: produz figura? exibe? tem saída
  de imagem gravada? Na primeira passada encontrou **quatro células mudas** em três
  notebooks — as três em que a figura era seguida de `print`, e o treemap que terminava
  numa expressão nua.
- Seis testes cobrem o auditor, inclusive o caso de a chamada aparecer só em comentário, que
  não deve resolver a célula.

### Uma armadilha do Plotly, corrigida
- `pio.renderers.default = "notebook_connected"` grava a figura como HTML que busca
  `plotly.js` e MathJax num **CDN**: sem internet, a célula aparece vazia. Trocado por
  `plotly_mimetype`, renderizado offline pelo JupyterLab e pelo VS Code a partir do próprio
  arquivo. A auditoria passou a exigir o tipo nativo **e** o PNG — faltando um, metade dos
  leitores não vê a figura.

### Estado
- 128 células, **33 imagens, 4 figuras Plotly interativas, 19 tabelas, zero erros** gravados.
- 166 testes passando; `ruff` e `mypy` limpos em 54 arquivos.
- Documentos regerados e conferidos: TCC 42 de 50 páginas, artigo 29, apresentação 21
  slides, quatro PDF de entrega.

## [Notebooks refeitos, apresentação da defesa e revisão de pixel] — 2026-09-17

Duas frentes nesta rodada, e um método de revisão novo: para artefato visual, a revisão
passou a **olhar a renderização**, não o código que a gera. Metade dos defeitos abaixo é
invisível numa revisão de código e evidente numa imagem exportada.

### Apresentação da defesa
- `reporting.deck_pptx` e `scripts/reporting/build_deck.py`: a apresentação **abre o
  template oficial e escreve dentro dele**, em vez de imitar a identidade visual. O Manual
  não impõe formatação — impõe o uso do template, e recriá-lo seria violar a única
  exigência que existe.
- Duas frases do Manual viraram código: o conteúdo vem do mesmo `ResultsContext` que
  alimenta o TCC (*"estritamente baseada no conteúdo do TCC"*), e `bullets` **recusa** mais
  de seis marcadores ou marcador acima de 160 caracteres (*"evitar slides com muitas
  informações"*). O ritmo é conferido contra os 20 minutos de defesa: 19 slides de
  conteúdo, 1,1 min cada.
- `export_pdf.py` exporta os quatro PDF de entrega — TCC pelo Word, TCC pelo LaTeX, artigo
  e apresentação —, com o limite de páginas conferido **sobre o arquivo entregue**.

### Defeitos visuais que só a imagem mostrou
- **Figuras com um terço do tamanho útil.** O dimensionamento limitava a escala a 1,0, isto
  é, proibia ampliar — e as figuras são exportadas na largura de coluna de periódico. Num
  slide de 33 cm a figura do funil ocupava menos de um terço da largura. Teto removido, e a
  altura disponível passou a descontar título, legenda e rodapé; antes descontava só a
  legenda, e a legenda ia parar sobre o logotipo.
- **Um ponto de dado escondido atrás da legenda.** Na figura de desempenho por combinação a
  legenda ficava em `lower right`, exatamente onde os pontos se concentram, e cobria o
  marcador de `fcfp4 × random_forest`. Defeito da figura publicada, portanto presente no
  TCC e nas dez figuras da mesma família. A legenda foi para fora dos eixos.
- **Tabela do funil transbordando o slide**, cortada pela borda e por cima do logotipo. A
  checagem geométrica não via: o PowerPoint cresce a linha para caber o texto, e a altura
  das formas seguia dentro do slide. `Deck.table` passa a recusar mais de nove linhas.
- **Apresentação inteira sem numeração.** O template oferece o espaço reservado e o
  `python-pptx` o copia vazio. O número entra como campo, não como texto.
- **Tabelas na paleta errada:** o amarelo padrão do PowerPoint contra o cinza e preto do
  template. Células repintadas.

### Defeitos que o deck revelou no TCC e no artigo
- **Contagens sem separador de milhar** na tabela do funil — `84913` na tabela contra
  `84.913` na prosa do mesmo documento. A formatação nunca era aplicada à coluna; agora é,
  o que corrige os três artefatos de uma vez.
- **Legenda prometendo cinco alvos e mostrando quatro.** A classificação é medida em AUC-ROC
  e não cabe num eixo de R². O registro de proveniência da figura já sabia (`n_plotted: 4`)
  e a legenda o ignorava; passou a lê-lo.
- **Anglicismo** "Selecionados para docking" num documento que usa "ancoragem" em todo o
  resto.

### Notebooks refeitos
- De ~70 para **128 células** (70 de texto, 58 de código), com cinco diagramas de fluxo em
  Mermaid e leitura interpretativa após cada análise, em vez de célula solta com `display`.
- `egfr_qsar.viz.explore`: quinze vistas novas em seaborn e Plotly — panorama de potência,
  painel de propriedades, correlação agrupada, Pareto de esqueletos, espaço químico
  interativo, perfil e esparsidade das representações, concordância de vizinhança, mapa de
  calor do fatorial, dispersão entre folds, estabilidade de ranque, concordância entre
  receptores, densidade energia × potência e paisagem da triagem.
- A separação entre `explore` e `figures` é **por destino, não por estilo**: `figures`
  produz o que entra nos documentos, com proveniência; `explore` produz o que se lê na
  tela. O Plotly ficou nos notebooks porque um gráfico interativo não existe dentro de um
  `.docx` — forçá-lo renderizaria uma imagem pior do que a que já existe.
- **O portão de execução pegou quatro notebooks quebrados**: NaN em `NearestNeighbors`,
  dois argumentos de figura errados e uma chave de artefato inexistente (`importancia` em
  vez de `shap_medio_absoluto`). Escrever contra chave que não existe é o modo de falha mais
  fácil deste trabalho, e a única defesa é executar.
- Um defeito metodológico corrigido: a concordância de vizinhança usava distância euclidiana
  sobre descritores **não padronizados**, em que a coluna de maior amplitude domina — a
  vizinhança de um bloco contínuo seria a vizinhança do seu peso molecular. Mediria escala,
  não estrutura.

### Dois achados novos, que entraram nos documentos
- **Os três alvos de ΔG são separados, mas não independentes:** ρ de Spearman entre pares de
  receptores de **0,828 a 0,861** sobre 9.051 ligantes. O trabalho reportava três R² lado a
  lado sem medir a correlação entre eles. A leitura correta é que a conformação altera a
  energia absoluta mais do que a ordenação — e para triagem, que usa a ordenação, um
  receptor responde quase o mesmo que três. Entrou como figura publicada e parágrafo.
- **A concentração em séries de análogos, quantificada:** metade dos compostos em **278
  esqueletos** (8,2% dos 3.397), 67,3% dos esqueletos com um único composto, maior série com
  516. A premissa central estava afirmada e ilustrada, nunca medida.

### Estado
- TCC com **14 figuras e 7 tabelas, 42 de 50 páginas**; artigo com 9 figuras e 7 tabelas;
  apresentação com 21 slides. Quatro PDF de entrega gerados e conferidos.
- 160 testes passando; `ruff` e `mypy` limpos em 54 arquivos; 12 notebooks executados.
- Pareceres em `docs/peer_review/parecer_2026-09-16.md` e
  `parecer_apresentacao_2026-09-17.md`.
- **Continua em aberto:** a assimetria do §2.21 — os gates conferem que o escrito é
  verdadeiro, nenhum confere que o verdadeiro está escrito, nem que o desenhado está
  legível. Foi a causa de metade dos achados desta rodada.

## [Parecer de encerramento: o que foi executado e não chegou ao texto] — 2026-09-16

Rodada motivada pelo parecer adversarial em `docs/peer_review/parecer_2026-09-16.md`, o
primeiro sobre a versão consolidada. O padrão dos defeitos é diferente do da rodada
anterior: em setembro de 10 havia número errado, figura vazia e afirmação sem artefato.
Aqui, quase tudo é **experimento executado que não chegou ao texto**.

### Eixos executados e não reportados
- **Aprendizado profundo.** Sete arquiteturas, 28 execuções e cinco figuras existiam em
  disco; a seção de Resultados não mencionava nenhuma delas. Subseção nova nos dois
  documentos, com tabela e figura. O resultado é limpo: a melhor combinação clássica supera
  a melhor arquitetura profunda **nos quatro recortes**, por margens de 0,017 a 0,039, e
  quem lidera o eixo profundo é o perceptron sobre fingerprint — a arquitetura que menos
  aprende representação.
- **Interpretabilidade.** Cinco braços calculados, um reportado. Tabela com os cinco, cada
  um com o seu modelo e o seu explicador. Os Métodos afirmavam "estimador exato para
  modelos baseados em árvore" enquanto um braço rodou por `PermutationExplainer`: agora
  descrevem o modo interventional, a checagem de aditividade e o recuo.
- **Ganho incremental do ΔG.** Os dois esquemas foram executados e só um era reportado. E
  a afirmação de que o embaralhado "degrada o modelo de forma clara" não tinha teste:
  `incremental_test` grava `incremento_docking_teste.csv`, com p = 0,0234 sob esqueleto e
  p = 0,0015 sob partição aleatória.

### A última linha do funil deixou de ser uma promessa
- `13_dock_candidates.py` ancora os 500 candidatos priorizados sob **o mesmo protocolo
  validado** da etapa 7 — mesmos receptores, mesma grade, mesmas 50 corridas, mesma
  protonação. A tabela dizia "selecionados para ancoragem" e nenhum artefato tinha energia
  para esses compostos.
- O resultado que a etapa produz não é a energia média: é a **concordância entre as duas
  ordenações**. Modelo e ancoragem são independentes — um vê o ligante, o outro vê o
  receptor —, de modo que a correlação entre eles é achado, não conferência. Executadas
  1.500 ancoragens: as duas ordenações concordam no sinal e pouco na magnitude, com ρ de
  Spearman entre −0,17 e −0,25, todos significativos (n = 500).

### O alerta de Brenk: a afirmação estava metade errada
- O texto atribuía aos seis fármacos aprovados um alerta de cadeia alifática casando com
  as cadeias solubilizantes. Registrados os nomes dos alertas (`brenk_alert_names`), o
  quadro é outro: os três reversíveis disparam `Aliphatic_long_chain`, e os três covalentes
  disparam `Michael_acceptor_1` — a acrilamida pela qual eles agem. O filtro remove a
  segunda geração por ela carregar o próprio farmacóforo, o que é um achado mais forte do
  que o afirmado.

### Paginação: a norma que nenhum gate media
- `check_pagination.py` abre o documento num renderizador real — Word por automação local,
  ou LibreOffice via PDF — e confere o total contra as 50 páginas do Manual e a extensão
  das Considerações Iniciais contra as duas do template. Sem renderizador, **falha**: "não
  verificado" não é "aprovado". O TCC está em 39 páginas.
- A primeira versão do verificador acusou uma seção conforme: contava a quebra de página
  final — parágrafo vazio já na página seguinte — como conteúdo. O comprimento passa a ser
  medido até o último parágrafo **com texto**, e a aritmética tem teste próprio.
- O template exige declarar a *finalidade de uso* do algoritmo, e a seção declarava só o
  objetivo. Acrescentada a declaração de aprendizado supervisionado em duas tarefas.

### Numeração e idioma, por mecanismo
- Os números de subseção do artigo eram literais dentro das chamadas: duas subseções
  recebiam `3.5` e a Discussão remetia à seção errada. `ArticleDocument.subsection` calcula
  o número e o devolve.
- Duas células da Tabela 3 do artigo estavam em português. O verificador varria células —
  isso estava certo —, mas por lista fechada de vocabulário. Ganhou uma regra ortográfica:
  palavra com `ã`, `õ` ou `ç` é acusada, grafias que nenhum nome de autor do documento usa.
- `ResultsContext.is_pending` compara com o marcador do idioma do documento. Comparar com
  a constante em português deixaria passar um `[PENDING` no manuscrito em inglês.

### Prosa
- Listagem de código truncada no meio de uma chamada, com parênteses abertos:
  `_statement_boundary` recua o corte até onde tudo está fechado e nenhum bloco foi aberto.
- Ressalva obsoleta sobre varredura incompleta substituída por contagem real
  (`sweep_completeness_sentence`): 1.920 combinações, zero falhas.
- Parágrafo do pós-hoc duplicado e emendado por "O mesmo bloco sob partição aleatória:";
  "Para a mesma combinação" sem antecedente; "desempenho equivalente nas demais
  conformações" afirmado sem teste. Os três corrigidos, o último reportando os três R².
- Frase quebrada nos Métodos do artigo: minúscula depois de ponto final.

### Limpeza
- `class_balance.png` e `pic50_distribution.png`, de junho, removidos junto de
  `viz/plots.py` — módulo que nada importava, nenhum teste cobria e nenhum documento
  usava. `figures.activity_distribution` cobre o mesmo conteúdo sob a convenção adotada.

### Estado
- 146 testes passando; `ruff` e `mypy` limpos. TCC com 39 de 50 páginas; artigo sem
  português residual; `.tex` estruturalmente válido.
- **Continua em aberto:** o `.tex` nunca foi compilado, por não haver distribuição TeX na
  máquina. O eixo profundo não cobre os alvos de ancoragem, o que é escopo declarado.
- **Limitação do harness, registrada em `docs/methodology.md` §2.21:** os gates conferem
  que o que está escrito é verdadeiro; nenhum confere que o que é verdadeiro está escrito.
  Foi essa assimetria que deixou passar tudo o que esta rodada corrigiu.

## [Controles, energia de ancoragem e versão em LaTeX] — 2026-09-16

Rodada de fechamento. O escopo experimental foi concluído (varredura clássica, profunda,
ancoragem, triagem e interpretabilidade) e as perguntas em aberto passaram a ter
**experimento próprio** em vez de resposta por inferência. Três defeitos silenciosos —
dois deles capazes de publicar número inválido com aparência de válido — foram corrigidos
com mecanismo, não com ajuste pontual.

### Controles de validade
- **Teste de embaralhamento (`06b_yscrambling.py`).** 100 permutações do alvo por braço,
  em 10 braços. A permutação é **global**; os grupos de esqueleto vão apenas para o
  particionador. A implementação anterior, por `permutation_test_score` com `groups`,
  permutava *dentro* de cada grupo — e em séries de análogos isso preserva o sinal:
  devolvia AUC-ROC 0,89 sob rótulos ditos aleatórios. Corrigido, o braço mais apertado
  (classificação/esqueleto) tem nulo em 0,502 ± 0,008 contra 0,912 do modelo real — margem
  de 0,393 sobre o máximo permutado. Todos os 10 braços no piso de p = 0,0099.
- **Experimento de incremento (`06c_docking_increment.py`).** Três condições —
  `sem_docking`, `com_docking` e `docking_embaralhado` — respondem se o ΔG acrescenta
  informação à predição de pIC50. Sob partição por esqueleto, ganho mediano **−0,0012**
  (11 de 30 pares melhoram); contra o controle embaralhado, −0,0049 e p = 0,023. Sob
  partição aleatória, −0,0007 e p = 0,0015. O ΔG não é ruído, mas é redundante
  com os descritores. A resposta é negativa, e agora é **medida**.
- **Poder dos contrastes.** `modeling.compare.minimum_achievable_p` calcula o menor p
  bicaudal alcançável pelo Wilcoxon com n pares (2/2^n) e o corrige. Com 5 dobras e duas
  comparações, o piso é 0,125: nenhum contraste *a priori* pode rejeitar, por construção.
  O valor viaja junto de cada contraste (`p_minimo_alcancavel`, `teste_tem_poder`), de
  modo que o texto não pode mais apresentar um teto estrutural como resultado nulo.

### SHAP: decomposição inválida chegando à tabela
- O `TreeExplainer` no modo padrão (`tree_path_dependent`) devolveu atribuições de
  9,6 × 10^11 para um alvo que varia entre 3 e 11, com erro de aditividade de 10^15. A
  causa não é o tipo dos dados (`uint8` e `float64` dão o mesmo resultado): é a leitura da
  estrutura interna das árvores de regressão. Passou a usar o modo **`interventional`**
  com distribuição de fundo explícita — que além de funcionar é o teoricamente preferível,
  por devolver valores de Shapley em relação a uma referência declarada.
- **A checagem de aditividade foi religada.** Estava desligada, e foi isso que deixou o
  resultado inválido chegar ao documento parecendo válido. Quando ela reprova, há recuo
  para o `PermutationExplainer`, agnóstico ao modelo; o nome do explicador usado viaja
  para o documento, de modo que a troca fica **declarada**, não silenciosa.
- **Resiliência por braço.** Uma exceção no quinto braço derrubava a etapa inteira e
  descartava os quatro já calculados, deixando o artefato antigo em disco com aparência de
  atual. Cada braço agora é isolado. Os cinco braços produzem valores válidos: quatro por
  `TreeExplainer (interventional)`, o de `docking_3W2O` por `PermutationExplainer`.

### Bibliografia
- A detecção de cabeçalho no registro de referências usava *substring*: uma célula de
  dados contendo "interações-chave" era promovida a cabeçalho e **30 referências
  verificadas eram descartadas em silêncio**. Passou a exigir igualdade exata. O total
  citável foi de 154 para 189; o TCC cita 95 e o artigo, 87.

### Versão em LaTeX
- `reporting.latex_norms.LatexDocument` espelha a interface de `TccDocument`, e
  `scripts/reporting/build_tcc_latex.py` roda **as mesmas funções de conteúdo** contra o
  outro back-end. Não há texto duplicado entre as duas saídas: a divergência entre `.docx`
  e `.tex` seria questão de tempo.
- `escape_latex` normaliza para NFC antes de escapar. Metadados externos trazem acento em
  forma decomposta — "Jänne" chega como `a` seguido de diérese combinante —, e o
  `inputenc` do pdfLaTeX não trata marcas combinantes.
- `scripts/reporting/check_latex.py` confere ambientes balanceados, chaves, existência dos
  arquivos de figura e símbolos fora do ASCII.

### Procedência e idioma
- `00_environment.py` grava versão de cada biblioteca relevante e a release do ChEMBL
  (`ChEMBL_37`, 2026-05-01) em `reports/tables/ambiente.json`; a tabela de software do
  documento é lida daí, não digitada.
- `check_article_language.py` varre o `.docx` do artigo por palavra em português, vírgula
  decimal, conector "e" em citação e DOI quebrado — o artigo é em inglês e o TCC em
  português, gerados pelo mesmo pacote.
- Rótulos de figura traduzidos (`TASK_LABELS`, `SCHEME_LABELS`): o verificador de idioma
  lê texto, não imagem, e "partição random" passava despercebido num documento em pt-BR.

### Prontidão
- `reporting.readiness.assess` reúne figura desatualizada, lacuna de cobertura e pendência
  de etapa num relatório impresso ao fim de cada geração. Figura mais velha que o resultado
  que ela ilustra é **bloqueante**.

### Notebooks, documentação e testes
- Dois notebooks novos — `10_controles_e_poder` e `11_energia_de_ancoragem` —, totalizando
  12, todos regerados e **executados** como gate.
- `docs/methodology.md` §2.13–2.18: embaralhamento, incremento, poder dos contrastes,
  procedência de ambiente, saída em LaTeX e prontidão.
- 139 testes passando; `ruff` e `mypy` limpos em 53 arquivos.

### Pendência conhecida
- Não há distribuição TeX nesta máquina. O `.tex` é gerado e **validado estruturalmente**,
  mas não compilado — validação estrutural não substitui compilação. Para compilar:
  `pdflatex -output-directory reports/tcc reports/tcc/TCC_EGFR_QSAR.tex`.


## [Templates oficiais e reorganização de `reports/`] — 2026-09-10

Os templates oficiais do MBA entraram no repositório e a árvore de saídas foi
reorganizada. O template aplicável — **Implementação de Algoritmo(s) de Machine
Learning** — impõe uma estrutura que o gerador não seguia.

### Conformidade com o template
- Sequência de seções corrigida: **Considerações Iniciais** no lugar de "Introdução",
  **Implementação de Algoritmo(s) de Machine Learning** no lugar de "Material e Métodos",
  e os **apêndices depois das Referências** — a ordem inversa deixava a lista de
  referências no meio do documento. A sequência está declarada em
  `config.yaml` (`reporting.tcc.sections`) e verificada sobre o `.docx` gravado.
- A seção de Declarações, que não existe no template, virou `Apêndice C`.
- **Listagens de código.** O template exige o algoritmo "em linguagem de programação, com
  comentários explicativos em cada passo"; o documento trazia só prosa. `TccDocument`
  ganhou `code_listing()`, e as três rotinas centrais entram extraídas **por introspecção
  do código-fonte** — uma listagem transcrita à mão diverge do código na primeira
  refatoração, e o leitor fica sem saber qual versão produziu os números.
- Limite de 50 páginas confirmado contra o texto do template: é concessão explícita aos
  cursos de Data Science & Analytics nesta temática, contra as 30 do template genérico.

### Árvore de saídas
- `reports/tcc/`, `reports/manuscript/` e `reports/templates/` refletidos em
  `config.yaml`, `README.md`, `CLAUDE.md` e `docs/methodology.md`.
- `reports/README.md` escrito: convenção de cada subdiretório, o que o template impõe, e
  a nota de que `templates/` é **entrada normativa**, não saída.
- `reports/tables/_cv_busca_exaustiva_descartada/` documentado. Estar num subdiretório
  basta para excluí-lo da análise: `load_cv_results` varre sem recursão.

### Correções pontuais
- Notação científica no idioma do documento: `1,86 × 10⁻⁹` em vez de `1.86e-09`, que
  misturava ponto decimal com um texto que usa vírgula.
- Tradução de bit em subestrutura generalizada para `torsion` e `rdkitfp`, além do Morgan.
  Os melhores modelos caíram justamente nessas duas representações, e a interpretabilidade
  entregava "bit 432 importa" em vez de química legível.
- `12_screening.py --controls-only`: roda apenas o controle positivo, cujos números não
  dependem da biblioteca nem dos modelos.

### Testes
- Quatro testes novos: sequência de seções do template, apêndices depois das referências,
  Conclusão em no máximo dois parágrafos sem tabela nem figura, e presença de listagem de
  código em fonte monoespaçada com indentação preservada. Total: 127.

## [Resposta ao parecer] — 2026-09-10

Rodada de correções motivada pelo parecer adversarial em
`docs/peer_review/parecer_2026-09-10.md`. O eixo das mudanças não é textual: cada defeito
apontado ganhou um **mecanismo** que impede a sua reincidência, porque todos eles eram
invisíveis em revisão de código e só apareciam na leitura do `.docx` gravado.

### Alvo de energia de ancoragem
- `modeling.targets.build_targets` acrescenta um alvo de regressão por receptor
  (`docking_<PDB>`) assim que a tabela consolidada existir e cobrir ao menos metade do
  conjunto curado. A varredura (`06_modeling.py`) e a interpretabilidade
  (`11_interpretability.py`) passam a percorrer os alvos disponíveis em vez de uma lista
  fixa, e restringem cada alvo aos compostos com energia finita.
- O ΔG entra como **variável-resposta**, não como atributo: usá-lo como entrada
  responderia a outra pergunta.

### Portões dos documentos
- `reporting.readiness.assess` reúne três condições de reprovação — figura obsoleta,
  braço reduzido a referências triviais e resultado pendente — e os geradores passam a
  aceitar `--strict`, que falha quando alguma figura embutida foi gerada de uma versão
  anterior da sua fonte. A checagem recalcula o resumo criptográfico registrado na
  proveniência: o mecanismo existia e ninguém o consultava.
- `ResultsContext.split_penalty` intercepta o valor-p indefinido do Wilcoxon e devolve
  uma pendência visível, em vez de imprimir `p = nan` no resumo do trabalho.
- `ResultsContext.describe_best` rotula o vencedor quando ele é uma das referências
  triviais declaradas; `coverage_gaps` declara os recortes que só contêm essas
  referências, e a ressalva entra no próprio resumo dos dois documentos.
- `ResultsContext.interpretability_sentence` nomeia o modelo efetivamente explicado, diz
  por que ele não é o de melhor desempenho quando não é, e **não** faz leitura estrutural
  quando o artefato traz apenas índices topológicos agregados.
- `ResultsContext.figure_n_plotted` alimenta a legenda com o `n` do registro de
  proveniência, no lugar de um número fixo que a figura desmentia.

### Bilinguismo
- `ResultsContext` e `CitationResolver` passam a receber `language`. O manuscrito em
  inglês deixa de herdar vírgula decimal, `sim`/`não` nas tabelas, rótulos de variante e
  de receptor em português, e o conector `e` entre dois sobrenomes.
- O funil de triagem grava uma **chave estável** por etapa; o rótulo humano passa a ser
  escolhido pela camada de relatório.
- `scripts/reporting/check_article_language.py` varre o `.docx` gravado e reprova
  português residual, vírgula decimal e identificador ausente escrito por extenso. Entra
  em `make article` e na regra Snakemake correspondente.

### Estatística
- O contraste entre esquemas de partição é reportado duas vezes: sobre todos os pares e
  sobre os pares **sem** referências triviais. Um preditor maioritário tem desempenho
  idêntico nos dois esquemas por construção, de modo que cada par `× dummy` injeta uma
  diferença exatamente nula e mede o controle, não o efeito.
- Blocos de Friedman com estatística ou valor-p não finitos passam a sair com
  `status: "indefinido"` em vez de `"ok"`.
- O pós-hoc passa a registrar **quais** referências triviais ficam indistinguíveis da
  melhor combinação, e essa leitura chega ao texto dos Resultados.
- `split_scheme_effect` marca as referências triviais com anel vazado, calcula a queda
  mediana anotada sobre os pares não triviais e impõe um piso de amplitude aos eixos —
  sem ele, pontos coincidentes produziam rótulos em notação de deslocamento
  (`1e-11+5e-1`), transformando ruído de ponto flutuante em conteúdo aparente.

### Bibliografia
- **Defeito silencioso corrigido**: o extrator de referências reconhecia o cabeçalho da
  tabela por substring, e uma célula de dados contendo "interações-chave" era promovida a
  cabeçalho. Trinta referências verificadas do levantamento de ancoragem desapareciam da
  bibliografia sem nenhum aviso. O reconhecimento passa a ser por igualdade de célula.
- DOIs ausentes escritos por extenso ("sem", travessão) são normalizados para ausência, e
  a lista de referências deixa de trazer `https://doi.org/sem`.
- Onze referências de método acrescentadas e verificadas: Bemis–Murcko, PAINS, Brenk,
  Lipinski, Veber, QED, SAscore, Holm, Wilcoxon, e duas de poder de escore de ancoragem.
  Total citável: 189.
- Duas citações realocadas: a correlação modesta entre escore de ancoragem e afinidade
  deixa de se apoiar numa revisão de resistência clínica; a conformação inativa passa a
  citar a estrutura do lapatinibe (1XKK) em vez da estrutura ativa (1M17).

### Triagem
- A anotação do alerta de Brenk entra sempre na tabela de controles positivos, aplicada
  ou não, e a contagem exata vai ao relatório. Medido: o catálogo sinaliza **os seis**
  inibidores aprovados usados como controle — a afirmação do texto passa a ter artefato.
- O esquema de partição sob o qual o modelo implantado foi escolhido passa a ser
  declarado nos dois documentos.

### Texto
- A Conclusão do TCC repete o número medido do custo da partição em vez de adjetivá-lo, e
  não introduz resultado ausente dos Resultados.
- O TCC ganha seção de **Declarações**: disponibilidade de dados e código, conflito de
  interesse (a coleção externa é mantida por empresa da qual o autor é sócio),
  financiamento, uso de IA generativa e ausência de sujeitos humanos.
- A Introdução dos dois documentos passa a citar, como estado da arte a delimitar, a
  grade 12 × 12 sobre alvos oncológicos e o levantamento sobre EGFR sob partição por
  esqueleto. A contribuição declarada estreita-se para o que sobrevive à comparação:
  validação aninhada, as duas partições reportadas lado a lado, e o bloco de propriedades
  farmacocinéticas no eixo de representações.
- Métodos descrevem o delineamento previsto **e** a lista dos estimadores que
  efetivamente produziram resultado nesta rodada.
- Divergência entre os dois levantamentos internos sobre Acosta-Murillo et al. resolvida
  contra o resumo verificado no Crossref: EGFR não é nomeado ali.

### Controle negativo
- Nova etapa `06b_yscrambling.py`: teste de permutação sobre a melhor combinação não
  trivial de cada braço. A implementação óbvia estava errada e a nota de método registra
  por quê: `permutation_test_score` usa `groups` para restringir a partição **e** a
  permutação, e permutar rótulos dentro de uma série de análogos devolve quase o mesmo
  vetor — medido, AUC-ROC de 0,89 sob rótulos supostamente aleatórios. Com permutação
  global e agrupamento restrito ao particionador: 0,907 observado contra 0,501 ± 0,008.

### Ambiente
- Nova etapa `00_environment.py`: grava versões de 18 pacotes científicos e a release
  corrente do ChEMBL em `reports/tables/ambiente.json`. A proveniência de cada figura passa
  a registrar as mesmas versões, e a tabela entra como apêndice dos dois documentos.

### Menores
- Rótulos de variante por idioma (`nao especificada` -> "não especificada"/"unspecified"),
  composição completa como apêndice, dispersão das corridas na tabela de ancoragem,
  tamanho da caixa de grade declarado, MCC e precisão média reportados, fração de treino
  atípica declarada, linha redundante removida do funil de triagem, nomes de autor vindos
  do DataCite normalizados e autoria corporativa sem vírgula pendurada.
- Hiperparâmetros escolhidos passam a ser gravados com tipo nativo em vez de texto:
  `max_depth: 5` em vez de `"5"`, que era inutilizável para reajustar o modelo.

### Testes
- `tests/test_results_context.py` — dez testes que cobrem cada garantia acima. Total: 120.

## [Consolidação] — 2026-09-10

Consolidação do escopo: o trabalho passa de uma comparação de cinco representações
contra seis algoritmos para um delineamento de quatro fatores que inclui aprendizado
profundo, ancoragem molecular e triagem prospectiva, com os documentos finais gerados a
partir dos artefatos do pipeline.

### Ambiente
- Migração de conda para **venv gerenciado por uv** (Python 3.11). O stack completo —
  incluindo PyTorch 2.11 com CUDA 12.8 para Blackwell — resolve de forma confiável por
  pip/uv nesta plataforma, o que não acontecia via conda.
- **AutoDock-GPU compilado para `sm_120` no WSL2 sem privilégio de root**
  (`scripts/setup/wsl_autodock_gpu.sh`), com micromamba e CUDA 12.9. Três armadilhas
  resolvidas e documentadas no script: cabeçalhos da libstdc++ do GCC 14 quebram o
  `nvcc` 12.9 (usa-se GCC 13); `cuda-driver-dev` sem pin arrasta o runtime para outra
  série; cabeçalhos ficam em `targets/x86_64-linux/`.

### Dados e curadoria
- **Funil auditável** (`curation.funnel`) com contagem por critério, substituindo a
  curadoria monolítica. Padronização pelo `chembl_structure_pipeline`.
- **Faixa de atividade plausível** (pIC50 ∈ [3, 12]) e **exigência de concordância entre
  réplicas** (amplitude ≤ 1 log). Conjunto final: 9.074 compostos, 73,4% ativos,
  3.398 esqueletos.
- **Anotação da variante de EGFR por ensaio** (`data.assay_annotation`): 1.910 ensaios
  classificados; 73,1% não especificam variante, 12,6% são do duplo mutante T790M/L858R.

### Representações
- De 5 para **15 representações**, agrupadas em 1D, 2D, 3D e fingerprints, num registro
  único (`descriptors.featurizers`).
- **Confôrmeros ETKDGv3 + MMFF94s** para 9.073 de 9.074 compostos.
- Limpeza reimplementada como **transformador ajustado só no fold de treino**
  (`DescriptorCleaner`), eliminando vazamento.

### Modelagem
- **Partição por esqueleto de Murcko** ao lado da aleatória, respeitada nos dois laços
  da nested CV.
- **Referências triviais obrigatórias** (`dummy`, `knn1`) no topo da fila de execução.
- Busca interna por **halving sucessivo**: a busca exaustiva foi medida em 3,4 h por
  combinação para o SVM sobre ECFP4. Os cinco resultados obtidos com o procedimento
  anterior foram descartados por não serem comparáveis.
- `SVC` sem calibração de Platt: as métricas de ranqueamento usadas só precisam de
  escore monotônico, e a calibração custava 5× o ajuste.
- **7 arquiteturas profundas** (`deep/`) avaliadas nos mesmos folds, com época escolhida
  pela métrica da tarefa — selecionar pela perda com `pos_weight` parava o treino na
  primeira época e entregava um modelo subtreinado com aparência de convergido.

### Ancoragem
- Três estados conformacionais do domínio quinase (1M17, 1XKK, 3W2O).
- **Gate de reancoragem antes de qualquer uso do ΔG.** O gate revelou dois problemas que
  não se manifestariam como erro: caixa de 22,5 Å pequena para o lapatinibe (raio de
  11,2 Å) e amostragem insuficiente com 20 corridas. Corrigidos para 30 Å e 50 corridas;
  os três receptores passam com RMSD de 1,55, 1,91 e 1,46 Å.
- Protonação a pH 7,4 antes do PDBQT, fechando a lacuna de estado de protonação.

### Estatística
- **Friedman + Nemenyi** substituem Wilcoxon com Bonferroni, com contrastes declarados a
  priori mantidos.
- Valor crítico do Nemenyi **calculado** da distribuição da amplitude studentizada em vez
  de tabelado, porque as tabelas param em torno de trinta modelos.
- O relatório declara quando a diferença crítica excede a amplitude de ranques, situação
  em que o pós-hoc não distingue nada.

### Triagem
- Domínio de aplicabilidade com limiar calibrado no percentil 5 da distribuição
  intra-treino.
- **Filtro de Brenk rebaixado de critério a anotação**: o alerta `Aliphatic_long_chain`
  dispara em erlotinibe, gefitinibe e lapatinibe. Limiares de druglikeness recalibrados
  medindo os seis inibidores aprovados, com controle positivo verificado a cada execução.

### Documentos
- **TCC em .docx** conforme as normas da USP/Esalq, com 20 testes de conformidade.
- **Artigo em IMRaD**, em inglês, com as declarações obrigatórias por construção.
- **Gate de bibliografia**: 154 referências, cada identificador resolvido contra Crossref
  ou DataCite; 12 chaves duplicadas fundidas por DOI; o build reprova se alguma falhar.
- **Integridade de citação verificada nas duas direções** antes de o documento ser
  gravado, como exigem os itens 17 e 18 do manual.
- Nenhum número dos documentos é digitado à mão: todos vêm de artefatos, e o que falta
  aparece como marcador `[PENDENTE: ...]`.

### Removido
- `descriptors/fingerprints.py`, `descriptors/physchem.py`, `curation/standardize.py`,
  `scripts/run_partial_modeling.py`, `scripts/run_shap.py`,
  `scripts/generate_results_doc.py`, `workflow/rules/`, `workflow/scripts/` — todos
  superados e em conflito com a API nova.
- 8 MB de saídas embutidas nos notebooks; os dez notebooks novos somam 56 KB e são
  **executados** como prova de paridade com o pacote.

---

## [Limpeza e Organização] — 2026-06-17

### Removido
- **`finalize_commit.sh`**: Script utilitário de sessão de agente já executado; sem valor permanente
- **`EXECUTION_STATUS.md`**: Log operacional com IDs de tarefas de sessão de agente (efêmeros); não pertence ao repositório
- **`docs/superpowers/`**: Diretório de planos de execução gerados por agente de IA; artefato efêmero
- **`data/processed.bak_0042/`**: Backup obsoleto de descritores processados (parquets rastreados indevidamente)

### Atualizado
- **`.gitignore`**: Adicionadas regras para `data/processed.bak*/`, `docs/superpowers/`, `EXECUTION_STATUS.md`
- **`README.md`**: Corrigidos números do dataset (18.363 registros brutos, 1.985 compostos curados) e status atual do pipeline
- **`CHANGELOG.md`**: Números alinhados com a execução real
- **`CLAUDE.md`**, **`AGENTS.md`**: Adicionadas restrições sobre artefatos de sessão de agentes

---

## [Resultados Parciais] — 2026-06-15

### Adicionado
- **ChEMBL API Rewrite**: Substituição de `chembl_webresource_client` (instável) por REST API direta via `requests` em `src/egfr_qsar/data/chembl_client.py`
- **NumPy 2.0 Compatibility**: Monkey-patch para `numpy.product` → `numpy.prod` em `src/egfr_qsar/descriptors/physchem.py` (compatibilidade Mordred)
- **Pyarrow Dependency**: Adição de `pyarrow` para suporte a serialização Parquet
- **Generate Results Script**: `scripts/generate_results_doc.py` para construção dinâmica do .docx a partir de artefatos do pipeline
- **EDA Figures**: Script e figuras para distribuição de pIC50 e balanceamento de classes

### Corrigido
- **Snakemake `__future__` Import Error**: Remoção de `from __future__ import annotations` em todos os 6 scripts de workflow (incompatível com injeção de header do Snakemake)
- **ChEMBL API Timeout**: Migração para requisições REST diretas para coleta robusta de bioatividades

### Pipeline Status
- **Dados**: 18.363 registros brutos (IC50, CHEMBL203, Homo sapiens) → 1.985 compostos únicos curados; pIC50 [1,56, 17,30]; 74,6% ativos / 25,4% inativos
- **Descritores**: Todas 5 representações calculadas (ECFP4: 2048 bits; MACCS: 167 bits; RDKit: ~200 desc.; Mordred: 625 desc. limpos; ADMET: ~20 features)
- **Modelagem**: ECFP4 × RF e XGBoost concluídos (nested CV 5×5); demais combinações em andamento
- **Figuras EDA**: pIC50 distribution, class balance gerados em `reports/figures/`

### Próximos Passos
- Completar nested CV para todas as 50 combinações (representação × algoritmo)
- Executar comparação estatística (Wilcoxon + Bonferroni)
- Gerar interpretabilidade SHAP
- Consolidar documento de resultados (.docx)
- Push manual para GitHub (conforme CLAUDE.md)

---

## [Initial Commit] — 2026-06-11

- Repository setup, package structure, config-driven pipeline
- Snakemake orchestration with conda environments
- ChEMBL integration (preliminary version with webresource_client)
- Template docx for results

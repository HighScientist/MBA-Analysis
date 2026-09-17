# Parecer final — conjunto completo de entregas

**Revisor:** revisão adversarial interna (Revisor 2) · **Data:** 2026-09-17
**Objeto:** TCC (`.docx` e LaTeX), artigo em IMRaD, apresentação da defesa, doze notebooks, e o harness que produz os quatro.

Este é o quarto parecer do trabalho e o primeiro a cobrir **o conjunto**. Os três anteriores trataram de fatias: `parecer_2026-09-10.md` do TCC e do artigo na primeira consolidação, `parecer_2026-09-16.md` da versão com controles, `parecer_apresentacao_2026-09-17.md` do deck e dos notebooks. Nenhum ponto maior daqueles reincidiu — todos foram conferidos um a um.

---

## Recomendação

| Entrega | Recomendação |
|---|---|
| `reports/tcc/TCC_EGFR_QSAR.docx` | **Aprovado para depósito** |
| `reports/tcc/TCC_EGFR_QSAR.tex` | **Aprovado**, compilado e conferido |
| `reports/manuscript/article_egfr_qsar_imrad.docx` | **Aprovado para submissão**, com as ressalvas de escopo abaixo |
| `reports/defesa/Apresentacao_TCC_EGFR.pptx` | **Aprovada** |
| `notebooks/` | **Aprovados** |

Nenhuma ressalva desta rodada é sobre validade de resultado. As que restam são de **escopo declarado** — coisas que o trabalho diz que não fez — e uma limitação estrutural do harness, registrada na metodologia.

---

## Escopo executado, conferido sobre os artefatos

| | |
|---|---|
| Varredura clássica | **1.920 combinações, zero falhas** |
| Arquiteturas profundas | 28 execuções, 7 arquiteturas |
| Ancoragem do conjunto curado | **27.153 execuções**, 9.051 ligantes × 3 receptores |
| Ancoragem prospectiva | **1.500 execuções**, 500 candidatos × 3 receptores |
| Controles | 100 permutações × 10 braços; incremento em 60 pares |
| Interpretabilidade | 5 braços, todos com decomposição válida |
| Triagem | 84.913 compostos da biblioteca externa |
| Figuras | 73, todas com PDF e registro de proveniência |
| Notebooks | 12, 128 células, executados com as saídas |
| Código | 55 módulos, 18 etapas de pipeline, **121 funções de teste** |

---

## O achado desta rodada

### 🔴 Oito das catorze figuras do TCC nunca eram citadas no texto

E oito das nove do artigo, mais cinco tabelas no TCC e três no artigo. Treze legendas órfãs no primeiro, onze no segundo.

Uma figura que o texto nunca chama é uma figura que o leitor não sabe quando olhar. Numa banca isso aparece como material decorativo; num periódico, volta do editor.

A causa é instrutiva e vale mais que o defeito. Este projeto **tinha** um portão de referências cruzadas, criado dois dias antes, depois de o diagrama de diferença crítica ter sido escrito como "Figura 5" e gravado como Figura 7. Esse portão verificava uma direção só: que toda "Figura N" citada existisse como legenda. A direção inversa — que toda legenda fosse citada — nunca foi verificada, e o documento passava com maioria de figuras órfãs enquanto o portão reportava "sem problemas".

> **Correção aplicada.** A checagem foi para o pacote (`reporting.crossrefs`), passou a verificar **as duas direções**, e é usada pelos dois geradores — o artigo não tinha portão nenhum. Vinte e quatro chamadas de texto foram acrescentadas, cada uma no parágrafo que discute a figura, com o número vindo de `figure_count` e nunca digitado.

### 🔴 As tabelas suplementares do artigo eram citadas por um nome e legendadas por outro

O texto remete a *Supplementary Table S1* e *S2*; as legendas diziam *Table 6* e *Table 7*. Quem procurasse a S1 encontrava uma tabela com outro nome.

> **Correção aplicada.** `ArticleDocument.table` aceita rótulo próprio, e as suplementares passaram a ser *Table S1* e *Table S2*, fora da contagem sequencial.

### 🟡 O plural não era reconhecido como citação

"As Figuras 5 e 6 trazem…" chama duas figuras, e o padrão exigia singular seguido de dígito: não via nenhuma das duas e acusava ambas de órfãs. Corrigido, com teste — inclusive para o conector `and` do inglês.

---

## Verificações que passaram

| Verificação | Resultado |
|---|---|
| Referências cruzadas, **nas duas direções** | TCC e artigo sem problema |
| Integridade de citação, bidirecional | 95 citadas no TCC, 87 no artigo; zero chaves órfãs |
| Identificadores resolvidos | 189 de 189 |
| Figuras atuais (resumo criptográfico da fonte) | todas |
| Proveniência de figura | 73 de 73, com PDF |
| Idioma do artigo | sem português residual |
| Estrutura do LaTeX e **compilação** | válida; PDF em 36 páginas |
| Limite de 50 páginas, no PDF entregue | **42 de 50** |
| Considerações Iniciais ≤ 2 páginas | 2 de 2 |
| Resumo ≤ 250 palavras | 230 |
| Sequência de seções do template | conforme, travada por teste |
| Ritmo da apresentação | 19 slides de conteúdo em 20 min |
| Exibição de figura nos notebooks | 12 de 12, com saídas gravadas |
| `ruff`, `mypy`, `pytest` | limpos; 55 arquivos; **121 testes** |
| Consistência numérica TCC ↔ artigo | 11 números-chave conferidos, zero divergência |

---

## Os achados científicos, e o que cada um sustenta

O trabalho tem cinco resultados que se sustentam sozinhos, e vale registrar que nenhum deles é o resultado que o delineamento foi montado para encontrar — todos apareceram porque os controles existiam.

**1. A partição por esqueleto custa 0,033 de AUC-ROC** (mediana sobre 157 pares; Wilcoxon p = 1,73 × 10⁻²⁷). É a estimativa direta de quanto do desempenho aparente vem de interpolação dentro de séries de análogos. Sustentado por 278 esqueletos cobrindo metade do conjunto, 67,3% deles com um único composto.

**2. A melhor combinação clássica vence a melhor arquitetura profunda nos quatro recortes**, por 0,017 a 0,039 — e quem lidera o eixo profundo é o perceptron sobre fingerprint, a arquitetura que menos aprende representação. Consistente com a literatura para conjuntos desta ordem de tamanho.

**3. O ΔG de ancoragem é muito mais predizível que o pIC50** (R² 0,87 contra 0,61 sob partição por esqueleto), porque não tem ruído de ensaio. A diferença estima o teto que o ruído de rótulo impõe a qualquer QSAR sobre dados de repositório.

**4. E não acrescenta informação.** Invertido de resposta para atributo, o ganho mediano é negativo; o controle embaralhado é pior ainda, com significância — logo o estimador distingue a energia real da permutada, e a informação que ela carrega já está nos descritores. Dias de GPU para ganho nulo.

**5. O filtro de Brenk sinaliza todos os seis inibidores aprovados do alvo**, e por motivos diferentes: os reversíveis por cadeia alifática, os covalentes pela acrilamida **pela qual eles agem**. Um filtro que remove um composto por ele carregar o próprio farmacóforo não está medindo passivo.

A esses somam-se dois achados que os notebooks produziram nesta última semana: os três alvos de ΔG são separados mas **não independentes** (ρ de 0,828 a 0,861 entre receptores), e a concordância de vizinhança entre representações é alta dentro dos fingerprints e baixa contra os blocos contínuos — o que significa que o domínio de aplicabilidade declarado na triagem depende da representação escolhida para defini-lo.

---

## O que o trabalho não pode afirmar, e diz que não pode

Registrado aqui porque é a parte que um parecer competente costuma ter de arrancar do autor, e neste caso está no texto:

1. **O pós-hoc de Nemenyi não separa o pódio.** Deixa de 160 a 180 das 187 a 202 combinações indistinguíveis da melhor, e em 10 de 10 blocos a faixa contém referências triviais. Separa os extremos, e o documento diz isso.
2. **Os contrastes declarados a priori não podem rejeitar.** Com cinco partições e duas comparações, o menor valor-p corrigido alcançável é 0,125 — acima de 0,05 **por construção**. É teto estrutural, não resultado nulo, e o número viaja junto de cada contraste.
3. **A partição por esqueleto também é otimista.** A literatura documenta que ela ainda superestima o desempenho prospectivo; os valores são lidos como teto.
4. **O eixo profundo não cobre os alvos de ancoragem.** Quadrante vazio do delineamento, declarado.
5. **A heterogeneidade de variante do alvo é irredutível** nestes dados: 73,1% dos ensaios não especificam a variante, e filtrar descartaria a maior parte do conjunto.

---

## O que permanece aberto

**1. A assimetria dos portões.** Registrada em `docs/methodology.md` §2.21 e §2.26, e responsável por quase todo achado das últimas três rodadas. Os verificadores conferem que **o que está escrito é verdadeiro**: número vindo de artefato, citação resolvida, figura atual, idioma consistente, página dentro do limite, referência cruzada íntegra, aditividade do SHAP, LaTeX compilando, figura exibida no notebook.

Nenhum confere que **o que é verdadeiro está escrito**. Foi assim que um eixo inteiro do delineamento ficou executado e fora do texto, que quatro de cinco braços de interpretabilidade não chegaram ao documento, e que metade de um experimento de incremento foi omitida. Medir isso exigiria declarar, para cada artefato produzido, onde ele deve aparecer — um acoplamento entre pipeline e redação que este trabalho não tem e que não recomendo improvisar às pressas.

**2. Revisão de artefato visual continua exigindo olho.** Nenhum portão vê legenda sobre ponto de dado, figura pequena demais ou tabela cortada. O parecer da apresentação encontrou seis defeitos desses inspecionando slides exportados em PNG — um deles numa figura publicada no TCC, com um ponto de dado coberto pela legenda.

**3. Os notebooks pesam 7,7 MB.** Consequência aceita de gravá-los com as saídas, a pedido do autor. `--strip-outputs` existe para quando o diff limpo importar mais.

---

## Nota de encerramento do revisor

O padrão dos quatro pareceres, lido em sequência, diz mais sobre o trabalho do que qualquer um deles isolado.

O primeiro encontrou **números errados**: contraste calculado sobre preditor maioritário, figuras vazias com legendas descrevendo outra coisa, afirmações sem artefato. O segundo encontrou **omissão**: experimento executado que não chegou ao texto. O terceiro encontrou **defeito visual**: o que só aparece renderizando. Este encontrou **assimetria de verificação**: um portão que olhava para um lado só.

A progressão é boa — os defeitos ficaram mais sutis porque os anteriores ganharam mecanismo em vez de correção pontual. Mas ela também mostra o limite do método: cada rodada encontrou uma classe de defeito que a anterior não tinha como ver, e não há razão para supor que esta foi a última.

O trabalho está em condições de ser depositado. O que eu não diria é que está livre de defeito — diria que os defeitos que restam são de uma classe que este harness, hoje, não enxerga.

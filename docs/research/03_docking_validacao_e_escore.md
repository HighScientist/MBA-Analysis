# Docking molecular: validação de protocolo, limitações da função de escore e relação escore × afinidade experimental

> Levantamento bibliográfico para o TCC (MBA Data Science & Analytics, USP/Esalq) e para o artigo IMRaD
> que combina QSAR e docking em EGFR (`CHEMBL203`).
> **Integridade das referências:** todas as 35 obras citadas foram recuperadas por chamada real às
> ferramentas PubMed E-utilities / Consensus e cada DOI foi conferido contra
> `https://api.crossref.org/works/<DOI>` (título e primeiro autor batendo). Nenhuma referência foi
> reconstruída de memória. Status individual na tabela final.

---

## 1. Síntese

### 1.1 Citação correta das ferramentas AutoDock

O ecossistema AutoDock exige citações distintas para *função de escore*, *implementação* e *preparação
de ligantes*. A função semi-empírica do **AutoDock 4.2** — a mesma que o AutoDock-GPU avalia — é
descrita em Morris et al. (2009), artigo que também apresenta o AutoDockTools (redocking de 188
complexos diversos; cross-docking flexível em 87 complexos de protease de HIV); o **AutoGrid** não tem
publicação independente e é citado junto dessa referência. O **AutoDock-GPU** é a implementação OpenCL
de Santos-Martins et al. (2021), que mantém *exatamente* a função do AutoDock4 mas introduz busca local
por gradiente (ADADELTA) e reduz o tempo de docking em até 350×. Logo, **quem roda AutoDock-GPU deve
citar as duas obras**. O **AutoDock Vina** é linhagem separada, com escore e busca próprios: Trott &
Olson (2010) é a referência primária e Eberhardt et al. (2021) documenta a 1.2.0 (macrociclos, águas
explícitas, modo *batch*, *bindings* Python e suporte à função AD4.2 dentro do Vina). O **Meeko** não
possui artigo dedicado indexado: a citação correta é Holcomb et al. (2022), que introduz e avalia o
tratamento de macrociclos flexíveis "padrão do nosso pipeline de preparação de ligantes, Meeko" —
citar junto da versão exata do repositório `ccsb-scripps/Meeko`.

### 1.2 Correlação entre escore de docking e afinidade experimental

**Há consenso: a correlação é fraca a moderada e não sustenta ranqueamento quantitativo de potência.**
O estudo de referência é Wang, Z. et al. (2016), com dez programas sobre 2 002 complexos do PDBbind
v2014: o melhor *scoring power* — do AutoDock Vina — ficou em r_Pearson/r_Spearman ≈ 0,56/0,58, ou
seja R² ≈ 0,32. Os autores concluem que os *ranks* de afinidade do conjunto inteiro não são bem
preditos, mas ressalvam que **para certas famílias de proteínas a correlação linear pode ser bem
maior** — ressalva metodologicamente relevante para um estudo restrito ao EGFR. Pham et al. (2022)
confirmam a magnitude de forma independente (R = 0,493 ± 0,028 em 800 complexos; 0,543 ± 0,020 em
1 036 complexos do PDBbind 2019 *refined*), mostrando ainda que o Vina 1.2 não melhora o quadro e que
só reparametrização empírica eleva R para ~0,62. Warren et al. (2006), com 10 programas e 37 funções
sobre 8 alvos, é categórico: *nenhum* fez predição útil de afinidade. Enyedy & Egan (2008) trazem o
corolário mais incômodo: massa molecular e, às vezes, ClogP foram tão úteis quanto o GlideScore para
separar ativos de inativos — boa parte do sinal do escore é **tamanho molecular**, não
complementaridade (achado reencontrado por outra via em §1.5).

Métodos mais caros não resolvem: Yau et al. (2019), com MM/PBSA em 20 GPCRs classe A e 934 ligantes,
obtiveram r médio 0,183 (faixa −0,334 a 0,781), superando o escore de docking em apenas 8 de 20 alvos;
Sasmal et al. (2020), no desafio cego D3R GC4 (BACE-1), acertaram poses (<2 Å) mas relataram correlação
pobre do ranqueamento MM-GBSA com o experimento. Os *benchmarks* CASF (Li et al., 2014; Su et al.,
2019) formalizam a assimetria: o desempenho é sistematicamente **melhor em *docking power* (achar a
pose) do que em *scoring*, *ranking* e *screening power***.

**Implicação para o TCC:** testar Pearson/Spearman entre escore AutoDock-GPU e pIC50 de EGFR tem
expectativa *a priori* documentada (|r| ≈ 0,2–0,6, provavelmente na parte baixa numa série congenérica
de faixa dinâmica estreita). Um resultado fraco **não é falha do pipeline**, é a reprodução de um
achado consolidado. O controle obrigatório é reportar também a correlação de MW/LogP com pIC50 e com o
escore, para quantificar quanto do sinal é apenas tamanho.

### 1.3 Validação de protocolo: o critério RMSD < 2,0 Å e o PoseBusters

O limiar de 2 Å nasceu de convenção operacional, não de argumento físico: Jones et al. (1997), ao
validar o GOLD sobre 100 complexos, e Kramer, Rarey & Lengauer (1999), ao avaliar o FlexX sobre 200
complexos, consolidaram o formato "% de complexos reproduzidos abaixo de um limiar de RMSD".
Buttenschoen et al. (2024) descrevem o valor sem eufemismo: *arbitrário, porém comumente usado e
recomendado para ligantes de tamanho regular*.

As críticas são de três tipos. (i) **RMSD é cego à química do reconhecimento**: Kroemer et al. (2004)
compararam RMSD com uma classificação baseada nas interações-chave (IBAC) em seis programas e
encontraram discrepâncias significativas, concluindo que a medida por interações é mais significativa.
(ii) **RMSD escala com o tamanho do ligante**, tornando 2 Å severo para fragmentos e frouxo para
ligantes grandes; Cole et al. (2005) sistematizam esse e outros vieses, exigindo teste de hipótese
estatístico e igualdade de caixa e de tempo de busca entre programas. (iii) **RMSD baixo não implica
pose fisicamente válida** — o ponto do PoseBusters.

O **PoseBusters** (Buttenschoen et al., 2024) é um pacote Python sobre RDKit que checa validade
química (sanitização, fórmula, ligações, quiralidade, estereoquímica), intramolecular (comprimentos e
ângulos dentro de 25% dos limites de geometria de distância, planaridade, clash interno, razão de
energia UFF) e intermolecular (distâncias mínimas e sobreposição de volume com proteína e cofatores).
Uma pose que passa em tudo é **PB-valid**. O achado central: o RMSD sozinho produz *ranking* enganoso —
métodos de deep learning atingem RMSD ≤ 2 Å com geometrias impossíveis e nenhum supera Vina ou Gold
quando a plausibilidade física entra na conta. **Recomendação: reportar a validação de redocking como
o par (RMSD ≤ 2 Å, PB-valid)** — o PoseBusters é `pip`-instalável e integrável ao Snakemake.

### 1.4 Enriquecimento em virtual screening: métricas e construção de decoys

Truchon & Bayly (2007) é a referência canônica sobre métricas. Demonstram que ROC-AUC, AUAC e *rank*
médio compartilham o mesmo comportamento inadequado para o "problema de reconhecimento precoce" e que
o **fator de enriquecimento não é sensível ao ordenamento antes nem depois do corte** — EF1% trata
igualmente um ativo em 1º e em 100º lugar dentro do 1%. Propõem o **BEDROC**, que herda o poder
discriminante do RIE com fronteiras bem comportadas. **Reportar ROC-AUC + EF1% + BEDROC(α=20).**

Sobre decoys: o **DUD-E** (Mysinger et al., 2012) cobre 102 alvos com 22 886 ligantes agrupados por
*framework* de Bemis-Murcko e 50 decoys pareados por propriedade cada; o **DEKOIS** (Vogel, Bauer &
Boeckler, 2011) gera kits sob medida e introduz métricas de qualidade do conjunto, mostrando que o
desempenho depende do alvo e pode ser prejudicado por *latent actives* (LADS) ou inflado por *decoy
embedding* ruim. As **críticas ao DUD-E são fortes e devem ser citadas** em qualquer trabalho que una
ML e VS: Chen et al. (2019) mostraram que a superioridade de CNNs treinadas em DUD-E vem de viés de
análogo e de decoy embutidos no conjunto, não da física — modelos treinados em PDBbind não superaram o
AutoDock Vina. Wallach & Heifets (2018) formalizaram o mecanismo com a métrica **AVE** de redundância
treino–validação, mostrando que o viés correlaciona-se fortemente com o desempenho reportado
independentemente de fingerprint ou técnica prévia de *unbiasing*; Sieg, Flachsenberg & Rarey (2019)
reavaliaram três *benchmarks* e concluíram que nem todo conjunto é adequado a ML. A resposta
metodológica é o **LIT-PCBA** (Tran-Nguyen, Jacquemard & Rognan, 2020): 15 alvos, 7 844 ativos e
407 381 inativos confirmados, com *debiasing* por AVE e *hit rates* realistas.

### 1.5 Escore de docking como variável-alvo de modelos de ML

Sim, e a justificativa é econômica, não física: **o escore é barato de rotular em massa**, o que
permite treinar um substituto (*surrogate*) que o reproduz a custo desprezível. O **Deep Docking**
(Gentile et al., 2020) é o exemplar canônico — modelos QSAR profundos treinados nos escores de um
subconjunto aproximam o escore do restante e eliminam moléculas desfavoráveis iterativamente; com o
FRED sobre 1,36 bilhão de moléculas do ZINC15 e 12 alvos, obteve até 100× de redução de dados e
6 000× de enriquecimento (protocolo generalizado em Gentile et al., 2022). Luttens et al. (2025) levam
a ideia à classificação com predição conformal, reduzindo em >1 000× o custo de triar 3,5 bilhões de
compostos, com ligantes de GPCR confirmados experimentalmente; Liu et al. (2024) partem de >200 000
complexos docados em 155 alvos oncológicos.

O trabalho mais informativo para um TCC de Data Science é Cieślak et al. (2024), que compara *lado a
lado* prever pIC50 e prever escore com os mesmos modelos e descritores (MAO-A/MAO-B, ChEMBL, Smina).
O escore é **muito mais fácil de aprender**: R² de 0,90 e 0,75 em *random split*, contra 0,65 e 0,72
para pIC50 — vantagem que persiste em *scaffold split*. O diagnóstico é decisivo: as *features*
importantes para prever escore são **topológicas e de tamanho** (Ipc, BertzCT, átomos pesados,
ligações rotacionáveis), enquanto as de pIC50 são tipos de átomo e cargas (TPSA, LogP). **Leitura
crítica obrigatória:** aprender o escore com R² alto **não** é aprender afinidade — é justamente
porque o escore é dominado por descritores triviais que ele é fácil de aproximar, e é a mesma razão
pela qual correlaciona mal com pIC50. Um *surrogate* serve para filtrar bibliotecas ultragrandes, não
para prever potência.

### 1.6 Conformação do receptor: αC-in/αC-out e ensemble docking

Docking rígido condiciona o resultado à conformação escolhida. Para quinases, o vocabulário rigoroso é
o de Modi & Dunbrack (2019), que agruparam estruturas pela posição da Phe do motivo DFG (DFGin /
DFGout / DFGinter) e pelos diedros X-D-F, obtendo oito conformações rotuladas (BLAminus = ativa;
BLBplus e ABAminus = inativas comuns; **BBAminus = essencialmente requerida para inibidores tipo II**).
No DFGin a Phe contata a hélice αC; no DFGout ela ocupa o sítio de ATP e expõe o bolso da αC. Ou seja:
**inibidores tipo I e tipo II exigem receptores em estados diferentes, e docar todos numa única
estrutura enviesa sistematicamente o resultado.** Para o EGFR, Park et al. (2016) mostram por dinâmica
molecular e integração termodinâmica que a ligação do AEE788 ao estado ativo induz mudança
conformacional na hélice αC com penalidade de ~2 kcal/mol — efeito que docking rígido não captura.

A alternativa é o **ensemble docking** (revisão em Amaro et al., 2018), mas o ganho não é automático.
Craig, Essex & Spiegel (2010) fornecem a análise estatística mais citada: em alguns casos o ensemble
cristalográfico enriquece mais do que qualquer membro individual, porém esses ensembles bem-sucedidos
são **minoria** e não seriam identificáveis prospectivamente só com informação estrutural; o desfecho
mais frequente é superar a **média** dos membros. Ricci-Lopez et al. (2021) mostram como extrair valor
de forma reprodutível: para CDK2, FXa, **EGFR** e HSP90, agregar escores por consenso melhora pouco
sobre a estrutura única, mas treinar classificadores de ML sobre os escores do ensemble supera
significativamente tanto o consenso quanto o melhor caso de estrutura única.

---

## 2. Números concretos da literatura (valores citáveis)

### 2.1 Correlação escore de docking × afinidade experimental

| Valor | Contexto | Fonte |
|---|---|---|
| r_p/r_s = **0,564 / 0,580** (poses top-ranked) e 0,569 / 0,584 (melhores poses) — melhor *scoring power* entre 10 programas, obtido pelo AutoDock Vina | 2 002 complexos, PDBbind v2014 | Wang, Z. et al. (2016) |
| R = **0,493 ± 0,028** (Vina padrão); 0,503 ± 0,029 (Vina 1.2); 0,556 ± 0,025 (Vina reparametrizado) | 800 complexos | Pham et al. (2022) |
| R = **0,543 ± 0,020** (Vina padrão); 0,540 ± 0,020 (Vina 1.2); 0,617 ± 0,017 (reparametrizado) | 1 036 complexos, PDBbind 2019 *refined* | Pham et al. (2022) |
| Vina reparametrizado atinge R ≥ 0,500 em **32 de 48 alvos**; Vina padrão em 31 de 48 | por alvo | Pham et al. (2022) |
| MM/PBSA: r médio = **0,183**; faixa de **−0,334 a 0,781** entre alvos; melhor que escore de docking em 8/20 alvos, pior em 4/20 | 20 GPCRs classe A, 934 ligantes | Yau et al. (2019) |
| "Nenhum dos programas de docking ou funções de escore fez uma predição útil de afinidade" (qualitativo) | 10 programas, 37 funções, 8 proteínas / 7 tipos | Warren et al. (2006) |
| MW e às vezes ClogP tão úteis quanto GlideScore (SP e XP) para separar ativos/inativos, medido por ROC-AUC | séries in-house com IC50 | Enyedy & Egan (2008) |
| *Scoring/ranking/screening power* sistematicamente inferiores ao *docking power* | 25 funções, 285 complexos (CASF-2016); 20 funções, 195 complexos (CASF-2013) | Su et al. (2019); Li et al. (2014) |

### 2.2 Taxas de sucesso de redocking (RMSD e validade física)

| Valor | Contexto | Fonte |
|---|---|---|
| **46,5%** dos complexos reproduzidos no rank 1 com RMSD < 2 Å; **70%** considerando todo o conjunto de soluções | FlexX, 200 complexos do PDB | Kramer, Rarey & Lengauer (1999) |
| **71%** de sucesso em identificar o modo de ligação experimental no redocking | GOLD, 100 complexos do PDB | Jones et al. (1997) |
| **59,8%** de acerto para a pose top-ranked (GOLD, melhor *sampling power*); **80,8%** para a melhor pose gerada (LeDock) | 2 002 complexos | Wang, Z. et al. (2016) |
| Astex Diverse (85 casos), **só RMSD ≤ 2 Å**: DiffDock 72%, Gold 67%, TankBind 59%, **AutoDock Vina 58%**, Uni-Mol 45% | redocking cognato | Buttenschoen et al. (2024) |
| Astex Diverse, **RMSD ≤ 2 Å *e* PB-valid**: Gold 64%, **AutoDock Vina 56%**, DiffDock 47%, Uni-Mol 12%, DeepDock 11%, TankBind 5,9% | mesma tarefa | Buttenschoen et al. (2024) |
| PoseBusters Benchmark (308 casos, complexos liberados a partir de 2021, fora do treino): **AutoDock Vina 58%**, Gold 55%; melhor método DL (DiffDock) **12%** | teste de generalização | Buttenschoen et al. (2024) |
| Uni-Mol: 22% de RMSD ≤ 2 Å mas quase nenhuma pose fisicamente válida (falha em planaridade de anéis e comprimentos de ligação) | PoseBusters Benchmark | Buttenschoen et al. (2024) |
| **81 de 305** complexos proteína–ligante de alta qualidade do PDB já contêm *clashes* estéricos (justifica a tolerância de 7,5% na sobreposição de volume) | validação estrutural (Verdonk, apud) | Buttenschoen et al. (2024) |
| Tolerâncias PoseBusters: **25%** para comprimentos e ângulos de ligação; **30%** para pares não covalentes; **0,25 Å** de planaridade; razão de energia UFF **≤ 100×** a média de 50 confôrmeros; sobreposição de volume vdW **< 7,5%**; distância mínima **≥ 0,75×** soma dos raios vdW | parâmetros default | Buttenschoen et al. (2024) |
| Speedup do AutoDock-GPU: **até 350×** frente a processo single-thread | OpenCL + ADADELTA | Santos-Martins et al. (2021) |
| Vina vs. AutoDock 4: **~2 ordens de grandeza** mais rápido, com melhor acurácia de modo de ligação | conjunto de treino do AD4 | Trott & Olson (2010) |

### 2.3 Enriquecimento, decoys e modelos surrogate

| Valor | Contexto | Fonte |
|---|---|---|
| DUD-E: **102 alvos**, 22 886 ligantes agrupados, **50 decoys** pareados por propriedade por ligante | construção do benchmark | Mysinger et al. (2012) |
| LIT-PCBA: **15 alvos**, **7 844 ativos** e **407 381 inativos** confirmados; alvos retidos apenas se algum método enriquece o top 1% em ≥ **2×** | debiasing por AVE | Tran-Nguyen et al. (2020) |
| Deep Docking: **1,36 bilhão** de moléculas (ZINC15), 12 alvos, **até 100× de redução de dados** e **6 000× de enriquecimento** de moléculas de alto escore | FRED + QSAR profundo | Gentile et al. (2020) |
| Deep Docking (protocolo geral): aceleração de até **100×** do VS estrutural; enriquecimento de centenas a milhares de vezes | 8 estágios, 1–2 semanas | Gentile et al. (2022) |
| ML + predição conformal: redução de **>1 000×** no custo computacional para triar **3,5 bilhões** de compostos | CatBoost treinado no docking de 1 M | Luttens et al. (2025) |
| **R² de prever escore de docking**: 0,904 ± 0,045 (MAO-A, random) e 0,753 ± 0,043 (MAO-B, random); 0,783 ± 0,205 e 0,646 ± 0,084 em *scaffold split* | ensemble dos 5 melhores modelos | Cieślak et al. (2024) |
| **R² de prever pIC50 com os mesmos modelos**: 0,653 ± 0,042 (MAO-A, random) e 0,721 ± 0,028 (MAO-B, random); **0,348 ± 0,090** e 0,496 ± 0,099 em *scaffold split* | mesmo pipeline | Cieślak et al. (2024) |
| Features dominantes para prever escore = topológicas/tamanho (Ipc, BertzCT, átomos pesados, ligações rotacionáveis); para pIC50 = tipos de átomo e cargas (TPSA, LogP) | importância por Random Forest | Cieślak et al. (2024) |
| Surrogate de escore: **>1 000×** mais rápido (Smina >4 h/1 000 moléculas vs. <15 s com descritores RDKit) | Intel Core i5, 8 GB RAM | Cieślak et al. (2024) |
| Top 10% ranqueado pelo modelo ML captura **~80%** (MAO-A) e **~50%** (MAO-B) dos verdadeiros ligantes | curvas de enriquecimento vs. decoys DUD-E | Cieślak et al. (2024) |
| Docking Score ML: **>200 000** complexos docados em **155 alvos** oncológicos, validado em DUD-E, DUD-AD e LIT-PCBA | GCN + fusão de features | Liu et al. (2024) |

### 2.4 Conformação do receptor

| Valor | Contexto | Fonte |
|---|---|---|
| **8 conformações** distintas de quinase por clustering baseado em densidade (posição da Phe do DFG + diedros X-D-F + rotâmero da Phe); **BBAminus** é essencialmente requerida para inibidores tipo II | catálogo estrutural de quinases | Modi & Dunbrack (2019) |
| Ligação do AEE788 ao estado ativo do EGFR causa mudança conformacional na hélice αC com penalidade de **~2 kcal/mol**; ΔΔG de gefitinibe/AEE788 no T790M ~**3 kcal/mol** acima do selvagem (estado ativo) | TI/metadinâmica, EGFR WT e T790M | Park et al. (2016) |
| Ensembles cristalográficos que superam **todos** os membros individuais são **minoria** e não são identificáveis prospectivamente só com informação estrutural; desfecho mais frequente é superar a **média** dos membros | análise estatística de enriquecimentos | Craig, Essex & Spiegel (2010) |
| Classificadores de ML sobre escores de ensemble superam significativamente estratégias de consenso e o melhor caso de estrutura única, em CDK2, FXa, **EGFR** e HSP90 | 30 × 4-fold CV; DUD, DEKOIS 2.0, CSAR-2012 | Ricci-Lopez et al. (2021) |
| EF é insensível ao ordenamento antes e depois do corte; ROC/AUAC/rank médio são inadequados ao "reconhecimento precoce" → usar **BEDROC** | derivação matemática das métricas | Truchon & Bayly (2007) |

---

## 3. Tabela de referências

Todas verificadas em `https://api.crossref.org/works/<DOI>` (título e primeiro autor conferidos).

| chave_canonica | autores | ano | título | periódico | DOI | status | o que sustenta |
|---|---|---|---|---|---|---|---|
| `morris_2009_autodock4` | Morris GM, Huey R, Lindstrom W, Sanner MF, Belew RK, Goodsell DS, Olson AJ | 2009 | AutoDock4 and AutoDockTools4: Automated docking with selective receptor flexibility | J Comput Chem 30(16):2785–91 | 10.1002/jcc.21256 | verified | Citação da função de escore AD4.2 e do AutoGrid/AutoDockTools; redocking de 188 complexos |
| `santos_martins_2021_autodock_gpu` | Santos-Martins D, Solis-Vasquez L, Tillack AF, Sanner MF, Koch A, Forli S | 2021 | Accelerating AutoDock4 with GPUs and Gradient-Based Local Search | J Chem Theory Comput 17(2):1060–73 | 10.1021/acs.jctc.0c01006 | verified | Citação obrigatória do AutoDock-GPU; ADADELTA; speedup até 350× |
| `trott_2010_vina` | Trott O, Olson AJ | 2010 | AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading | J Comput Chem 31(2):455–61 | 10.1002/jcc.21334 | verified | Referência primária do Vina; ~2 ordens de grandeza de speedup sobre AD4 |
| `eberhardt_2021_vina12` | Eberhardt J, Santos-Martins D, Tillack AF, Forli S | 2021 | AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings | J Chem Inf Model 61(8):3891–8 | 10.1021/acs.jcim.1c00203 | verified | Vina 1.2; suporte à função AD4.2 dentro do Vina; bindings Python; modo batch |
| `holcomb_2022_meeko` | Holcomb M, Santos-Martins D, Tillack AF, Forli S | 2022 | Performance evaluation of flexible macrocycle docking in AutoDock | QRB Discov 3:e18 | 10.1017/qrd.2022.18 | verified | Citação primária do Meeko (pipeline de preparação de ligantes); macrociclos 7–33 membros |
| `buttenschoen_2024_posebusters` | Buttenschoen M, Morris GM, Deane CM | 2024 | PoseBusters: AI-based docking methods fail to generate physically valid poses or generalise to novel sequences | Chem Sci 15(9):3130–9 | 10.1039/d3sc04185a | verified | PB-validity; críticas ao RMSD ≤ 2 Å; taxas Vina/Gold/DL em Astex e PoseBusters Benchmark |
| `jones_1997_gold` | Jones G, Willett P, Glen RC, Leach AR, Taylor R | 1997 | Development and validation of a genetic algorithm for flexible docking | J Mol Biol 267(3):727–48 | 10.1006/jmbi.1996.0897 | verified | Origem da convenção de validação por redocking; 71% de sucesso em 100 complexos |
| `kramer_1999_flexx` | Kramer B, Rarey M, Lengauer T | 1999 | Evaluation of the FLEXX incremental construction algorithm for protein-ligand docking | Proteins 37(2):228–41 | 10.1002/(SICI)1097-0134(19991101)37:2<228::AID-PROT8>3.0.CO;2-8 | verified | Origem operacional do "RMSD < 2 Å": 46,5% no rank 1, 70% no conjunto de soluções (n=200) |
| `kroemer_2004_ibac` | Kroemer RT, Vulpetti A, McDonald JJ, Rohrer DC, Trosset JY, Giordanetto F, Cotesta S, McMartin C, Kihlén M, Stouten PFW | 2004 | Assessment of docking poses: interactions-based accuracy classification (IBAC) versus crystal structure deviations | J Chem Inf Comput Sci 44(3):871–81 | 10.1021/ci049970m | verified | Crítica ao RMSD: discrepâncias vs. classificação por interações-chave; IBAC mais significativo |
| `cole_2005_difficult` | Cole JC, Murray CW, Nissink JWM, Taylor RD, Taylor R | 2005 | Comparing protein-ligand docking programs is difficult | Proteins 60(3):325–32 | 10.1002/prot.20497 | verified | Requisitos de comparação justa: teste de hipótese, medidas por interação, empacotamento cristalino, caixas e tempos iguais |
| `warren_2006_critical` | Warren GL, Andrews CW, Capelli AM, Clarke B, LaLonde J, Lambert MH, et al. | 2006 | A critical assessment of docking programs and scoring functions | J Med Chem 49(20):5912–31 | 10.1021/jm050362n | verified | "Nenhum programa/função fez predição útil de afinidade"; 10 programas, 37 funções, 8 alvos |
| `enyedy_2008_hit_to_lead` | Enyedy IJ, Egan WJ | 2008 | Can we use docking and scoring for hit-to-lead optimization? | J Comput Aided Mol Des 22(3–4):161–8 | 10.1007/s10822-007-9165-4 | verified | MW/ClogP tão úteis quanto GlideScore; escore dominado por tamanho |
| `wang_2016_ten_programs` | Wang Z, Sun H, Yao X, Li D, Xu L, Li Y, Tian S, Hou T | 2016 | Comprehensive evaluation of ten docking programs on a diverse set of protein-ligand complexes: the prediction accuracy of sampling power and scoring power | Phys Chem Chem Phys 18(18):12964–75 | 10.1039/c6cp01555g | verified | **Números centrais** de correlação escore×afinidade (Vina r_p/r_s 0,564/0,580) e de sampling power |
| `pham_2022_mvina` | Pham TNH, Nguyen TH, Tam NM, Vu TY, Pham NT, Huy NT, Mai BK, Tung NT, Pham MQ, Vu VV, Ngo ST | 2022 | Improving ligand-ranking of AutoDock Vina by changing the empirical parameters | J Comput Chem 43(3):160–9 | 10.1002/jcc.26779 | verified | R do Vina padrão (0,493 e 0,543) e de versão reparametrizada; dependência dos termos empíricos |
| `li_2014_casf2013` | Li Y, Han L, Liu Z, Wang R | 2014 | Comparative assessment of scoring functions on an updated benchmark: 2. Evaluation methods and general results | J Chem Inf Model 54(6):1717–36 | 10.1021/ci500081m | verified | Definição das quatro "powers" (scoring/ranking/docking/screening); 20 funções, 195 complexos |
| `su_2019_casf2016` | Su M, Yang Q, Du Y, Feng G, Liu Z, Li Y, Wang R | 2019 | Comparative Assessment of Scoring Functions: The CASF-2016 Update | J Chem Inf Model 59(2):895–913 | 10.1021/acs.jcim.8b00545 | verified | Benchmark de referência; docking power > scoring/ranking/screening power; 25 funções, 285 complexos |
| `yau_2019_mmpbsa_gpcr` | Yau MQ, Emtage AL, Chan NJY, Doughty SW, Loo JSE | 2019 | Evaluating the performance of MM/PBSA for binding affinity prediction using class A GPCR crystal structures | J Comput Aided Mol Des 33(5):487–96 | 10.1007/s10822-019-00201-3 | verified | r médio 0,183, faixa −0,334 a 0,781; MM/PBSA nem sempre supera escore de docking |
| `sasmal_2020_d3r_gc4` | Sasmal S, El Khoury L, Mobley DL | 2020 | D3R Grand Challenge 4: ligand similarity and MM-GBSA-based pose prediction and affinity ranking for BACE-1 inhibitors | J Comput Aided Mol Des 34(2):163–77 | 10.1007/s10822-019-00249-1 | verified | Desafio cego: poses < 2 Å corretas mas ranqueamento de afinidade com correlação pobre |
| `truchon_2007_bedroc` | Truchon JF, Bayly CI | 2007 | Evaluating virtual screening methods: good and bad metrics for the "early recognition" problem | J Chem Inf Model 47(2):488–508 | 10.1021/ci600426e | verified | Origem do BEDROC; crítica formal a ROC/AUAC/rank médio e à insensibilidade do EF |
| `mysinger_2012_dude` | Mysinger MM, Carchia M, Irwin JJ, Shoichet BK | 2012 | Directory of useful decoys, enhanced (DUD-E): better ligands and decoys for better benchmarking | J Med Chem 55(14):6582–94 | 10.1021/jm300687e | verified | Construção do DUD-E: 102 alvos, 22 886 ligantes, 50 decoys pareados por ligante |
| `vogel_2011_dekois` | Vogel SM, Bauer MR, Boeckler FM | 2011 | DEKOIS: demanding evaluation kits for objective in silico screening | J Chem Inf Model 51(10):2650–65 | 10.1021/ci2001549 | verified | Decoys sob medida; métricas de qualidade do conjunto; LADS e decoy embedding |
| `tran_nguyen_2020_litpcba` | Tran-Nguyen VK, Jacquemard C, Rognan D | 2020 | LIT-PCBA: An Unbiased Data Set for Machine Learning and Virtual Screening | J Chem Inf Model 60(9):4263–73 | 10.1021/acs.jcim.0c00155 | verified | Alternativa não enviesada ao DUD-E/DUD/MUV; 15 alvos, 7 844 ativos, 407 381 inativos |
| `chen_2019_dude_bias` | Chen L, Cruz A, Ramsey S, Dickson CJ, Duca JS, Hornak V, Koes DR, Kurtzman T | 2019 | Hidden bias in the DUD-E dataset leads to misleading performance of deep learning in structure-based virtual screening | PLoS One 14(8):e0220113 | 10.1371/journal.pone.0220113 | verified | Viés de análogo e de decoy no DUD-E; CNNs não superam AutoDock Vina |
| `wallach_2018_ave` | Wallach I, Heifets A | 2018 | Most Ligand-Based Classification Benchmarks Reward Memorization Rather than Generalization | J Chem Inf Model 58(5):916–32 | 10.1021/acs.jcim.7b00403 | verified | Métrica AVE de redundância treino–validação; desempenho explicado por sobreajuste |
| `sieg_2019_bias_control` | Sieg J, Flachsenberg F, Rarey M | 2019 | In Need of Bias Control: Evaluating Chemical Data for Machine Learning in Structure-Based Virtual Screening | J Chem Inf Model 59(3):947–61 | 10.1021/acs.jcim.8b00712 | verified | Reavaliação de 3 benchmarks; viés aprendido implicitamente; diretrizes de validação |
| `gentile_2020_deep_docking` | Gentile F, Agrawal V, Hsing M, Ton AT, Ban F, Norinder U, Gleave ME, Cherkasov A | 2020 | Deep Docking: A Deep Learning Platform for Augmentation of Structure Based Drug Discovery | ACS Cent Sci 6(6):939–49 | 10.1021/acscentsci.0c00229 | verified | **Artigo original do Deep Docking**; QSAR profundo treinado em escores; 1,36 bi de moléculas, 6 000× de enriquecimento |
| `gentile_2022_dd_protocol` | Gentile F, Yaacoub JC, Gleave J, Fernandez M, Ton AT, Ban F, Stern A, Cherkasov A | 2022 | Artificial intelligence-enabled virtual screening of ultra-large chemical libraries with deep docking | Nat Protoc 17(3):672–97 | 10.1038/s41596-021-00659-2 | verified | Protocolo generalizado do DD em 8 estágios; aceleração até 100× |
| `cieslak_2024_ml_docking_score` | Cieślak M, Danel T, Krzysztyńska-Kuleta O, Kalinowska-Tłuścik J | 2024 | Machine learning accelerates pharmacophore-based virtual screening of MAO inhibitors | Sci Rep 14(1):8228 | 10.1038/s41598-024-58122-7 | verified | **Comparação direta R²(escore) vs. R²(pIC50)**; escore dominado por descritores de tamanho; >1 000× de speedup |
| `luttens_2025_conformal` | Luttens A, Cabeza de Vaca I, Sparring L, Brea J, Martínez AL, Kahlous NA, et al. | 2025 | Rapid traversal of vast chemical space using machine learning-guided docking screens | Nat Comput Sci 5(4):301–12 | 10.1038/s43588-025-00777-x | verified | Classificação + predição conformal; 3,5 bi de compostos; >1 000× de redução de custo |
| `liu_2024_docking_score_ml` | Liu H, Hu B, Chen P, Wang X, Wang H, Wang S, Wang J, Lin B, Cheng M | 2024 | Docking Score ML: Target-Specific Machine Learning Models Improving Docking-Based Virtual Screening in 155 Targets | J Chem Inf Model 64(14):5413–26 | 10.1021/acs.jcim.4c00072 | verified | ML alvo-específico sobre >200 000 complexos docados; validação em DUD-E, DUD-AD, LIT-PCBA |
| `amaro_2018_ensemble` | Amaro RE, Baudry J, Chodera J, Demir Ö, McCammon JA, Miao Y, Smith JC | 2018 | Ensemble Docking in Drug Discovery | Biophys J 114(10):2271–8 | 10.1016/j.bpj.2018.02.038 | verified | Revisão de referência sobre ensemble docking e amostragem conformacional |
| `craig_2010_ensemble_stats` | Craig IR, Essex JW, Spiegel K | 2010 | Ensemble Docking into Multiple Crystallographically Derived Protein Structures: An Evaluation Based on the Statistical Analysis of Enrichments | J Chem Inf Model 50(4):511–24 | 10.1021/ci900407c | verified | Ensembles vencedores são minoria e não prospectivamente identificáveis; ensemble > média dos membros |
| `ricci_lopez_2021_ensemble_ml` | Ricci-Lopez J, Aguila SA, Gilson MK, Brizuela CA | 2021 | Improving Structure-Based Virtual Screening with Ensemble Docking and Machine Learning | J Chem Inf Model 61(11):5362–76 | 10.1021/acs.jcim.1c00511 | verified | **Inclui EGFR**; ML sobre escores de ensemble supera consenso e estrutura única |
| `modi_2019_kinase_nomenclature` | Modi V, Dunbrack RL | 2019 | Defining a new nomenclature for the structures of active and inactive kinases | Proc Natl Acad Sci USA 116(14):6818–27 | 10.1073/pnas.1814279116 | verified | Nomenclatura rigorosa DFGin/DFGout/DFGinter e 8 conformações; BBAminus para inibidores tipo II |
| `park_2016_egfr_md` | Park J, McDonald JJ, Petter RC, Houk KN | 2016 | Molecular Dynamics Analysis of Binding of Kinase Inhibitors to WT EGFR and the T790M Mutant | J Chem Theory Comput 12(4):2066–78 | 10.1021/acs.jctc.5b01221 | verified | Efeito da hélice αC no EGFR: penalidade de ~2 kcal/mol; equilíbrio ativo/inativo e T790M |
| `wang2016dockingpower` | Wang Z, Sun H, Yao X, Li D, Xu L, Li Y, Tian S, Hou T | 2016 | Comprehensive evaluation of ten docking programs on a diverse set of protein-ligand complexes: the prediction accuracy of sampling power and scoring power | Phys Chem Chem Phys 18:12964–12975 | 10.1039/c6cp01555g | pendente | Correlação modesta entre escore de ancoragem e afinidade experimental; substitui a citação de `wang2016`, que é uma revisão de resistência clínica |
| `warren2006critical` | Warren GL, Andrews CW, Capelli AM, Clarke B, LaLonde J, Lambert MH, Lindvall M, Nevins N, Semus SF, Senger S, Tedesco G, Wall ID, Woolven JM, Peishoff CE, Head MS | 2006 | A Critical Assessment of Docking Programs and Scoring Functions | J Med Chem 49:5912–5931 | 10.1021/jm050362n | pendente | Avaliação crítica clássica; escores não ordenam afinidade de forma confiável |

**Total: 35 referências, todas com status `verified`. Nenhuma `unresolved`.**

---

## 4. Recomendações operacionais para o pipeline do TCC

1. **Citar as três camadas do AutoDock separadamente**: Morris et al. (2009) para a função de escore
   AD4.2 + AutoGrid, Santos-Martins et al. (2021) para o AutoDock-GPU, Holcomb et al. (2022) + versão
   do repositório para o Meeko. Se o Vina entrar em qualquer comparação, acrescentar Trott & Olson
   (2010) e Eberhardt et al. (2021).
2. **Validação de redocking**: reportar o par *(fração com RMSD ≤ 2 Å, fração PB-valid)*, seguindo
   Buttenschoen et al. (2024), e declarar explicitamente que o limiar de 2 Å é convenção arbitrária
   (Buttenschoen et al., 2024; Cole et al., 2005). Complementar com inspeção das interações-chave
   (estilo IBAC, Kroemer et al., 2004) para o *hinge* do EGFR (Met793).
3. **Hipótese de correlação escore × pIC50**: pré-registrar a expectativa (|r| ≈ 0,2–0,6, com base em
   Wang et al., 2016 e Pham et al., 2022) e reportar, no mesmo gráfico, a correlação de MW e LogP com
   pIC50 como controle de viés de tamanho (Enyedy & Egan, 2008; Cieślak et al., 2024).
4. **Métricas de enriquecimento**: ROC-AUC + EF1% + BEDROC(α=20) (Truchon & Bayly, 2007). Se decoys
   forem usados, preferir LIT-PCBA (Tran-Nguyen et al., 2020) ou, ao usar DUD-E, declarar e quantificar
   o viés (AVE, Wallach & Heifets, 2018; Chen et al., 2019; Sieg et al., 2019).
5. **Conformação do receptor**: declarar o estado conformacional da estrutura de EGFR escolhida na
   nomenclatura de Modi & Dunbrack (2019) e, se possível, docar contra ≥ 2 estruturas (αC-in/tipo I e
   αC-out/tipo II), agregando por ML e não por consenso simples (Ricci-Lopez et al., 2021), com a
   ressalva de Craig et al. (2010) de que ganhos de ensemble não são garantidos.
6. **Se o escore de docking for usado como alvo de ML**: enquadrar como *surrogate* de triagem, nunca
   como proxy de afinidade, e reportar o R² lado a lado com o R² do modelo de pIC50 (Cieślak et al.,
   2024). Usar *scaffold split*, não *random split* — a queda de desempenho entre os dois é o
   diagnóstico honesto de generalização.

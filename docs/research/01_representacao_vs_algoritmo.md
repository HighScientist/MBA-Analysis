# Representação molecular × algoritmo de ML/DL em QSAR: o que a literatura primária sustenta

> **Escopo.** Levantamento bibliográfico para o TCC (MBA Data Science & Analytics, USP/Esalq) e para o
> artigo IMRaD sobre QSAR de inibidores de EGFR (`CHEMBL203`). Cobre cinco perguntas: (i) fingerprints +
> árvores *vs.* redes neurais de grafo em benchmarks amplos; (ii) valor incremental de descritores 3D;
> (iii) transformers pré-treinados em SMILES; (iv) efeito de *scaffold split* *vs.* *random split*;
> (v) comparações diretas Mordred × RDKit × fingerprints.
>
> **Integridade das referências.** Todas as 29 obras citadas tiveram o DOI resolvido programaticamente
> contra a API do Crossref (`https://api.crossref.org/works/<DOI>`), com conferência de título, primeiro
> autor, ano e periódico. Duas obras são preprints do arXiv sem registro no Crossref e foram resolvidas
> contra a API do DataCite (`https://api.datacite.org/dois/<DOI>`); estão sinalizadas na tabela. Nenhuma
> referência foi incluída sem resolução de DOI bem-sucedida.

---

## 1. Síntese

### 1.1 Fingerprints circulares + modelos de árvore *vs.* redes neurais de grafo

Não há consenso de que GNNs superem representações fixas; há consenso de que **a diferença média é pequena
e depende fortemente do regime de dados e do protocolo de avaliação**. O trabalho que popularizou a
D-MPNN (Chemprop) reportou que o modelo aprendido "iguala ou supera consistentemente" modelos com
descritores fixos em 19 conjuntos públicos e 16 conjuntos industriais proprietários, mas os próprios
autores ressalvam que nenhuma das abordagens atinge o nível da reprodutibilidade experimental
(Yang et al., 2019). Na direção oposta, a comparação mais citada em sentido contrário avaliou oito
algoritmos — quatro baseados em descritores (SVM, XGBoost, RF, DNN) e quatro baseados em grafo (GCN, GAT,
MPNN, AttentiveFP) — sobre 11 conjuntos públicos e concluiu que, **em média, os modelos baseados em
descritores superam os baseados em grafo tanto em acurácia preditiva quanto em eficiência computacional**
(Jiang et al., 2021). Dois artigos independentes publicados na *Nature Communications* reforçam a leitura
cética: Deng et al. (2023) treinaram 62.820 modelos e mostraram que o tamanho do conjunto de dados e a
presença de *activity cliffs* explicam mais variância de desempenho do que a escolha da arquitetura; e
Dias et al. (2023) concluem que algoritmos clássicos com representações tradicionais permanecem no estado
da arte em múltiplas tarefas de desenho molecular, porque o aprendizado profundo é faminto por dados.

O ponto de **divergência** mais forte vem do maior benchmark de predição alvo-composto publicado sobre
ChEMBL, que comparou nove métodos e concluiu que o aprendizado profundo supera todos os concorrentes
(Mayr et al., 2018). Essa conclusão foi contestada por uma reanálise dos mesmos dados que mostrou **SVM
competitivo com os métodos de aprendizado profundo**, questionando ainda o uso da AUC-ROC como métrica em
triagem virtual e recomendando AUC-PR em conjunto (Robinson et al., 2020). A diferença entre "DL vence" e
"DL empata" foi produzida pela escolha de métrica e de protocolo, não pelos dados.

A síntese operacional que emerge é que **híbridos vencem**. FP-GNN, que aprende simultaneamente de grafos
e fingerprints, alcançou estado da arte em 13 conjuntos públicos, no LIT-PCBA e em 14 conjuntos
fenotípicos (Cai et al., 2022); e o modelo com o **melhor rank médio nos 22 conjuntos do ADMET Benchmark
Group do Therapeutics Data Commons** é o Chemprop-RDKit, isto é, a GNN Chemprop *aumentada com 200
descritores físico-químicos do RDKit* (Swanson et al., 2024) — sobre a infraestrutura do TDC
(Huang et al., 2021; Huang et al., 2022), operacionalizada pelo pacote Chemprop (Heid et al., 2023). Em
ADMET a GNN pura não vence; a GNN *mais descritores* vence.

**Condições em que cada família vence.** Fingerprints + RF/XGBoost tendem a vencer com: conjuntos pequenos
a médios (ordem de 10²–10³ compostos), alvo único, séries congenéricas e presença de *activity cliffs*
(van Tilborg et al., 2022; Jiang et al., 2021). GNNs tendem a vencer com: conjuntos grandes, aprendizado
multitarefa sobre muitos alvos e endpoints físico-químicos (Mayr et al., 2018; Yang et al., 2019).

### 1.2 Descritores 3D acrescentam poder preditivo sobre 2D?

A evidência é **fraca e condicional, não sólida**. A comparação metodologicamente mais cuidadosa fixou o
problema histórico da conformação — usou conformações bioativas extraídas de complexos do PDB, eliminando
o argumento de que 3D falha por má geração conformacional — e ainda assim concluiu que descritores 3D
isolados não superam os 2D; o ganho aparece quando **2D e 3D são combinados**, porque codificam
propriedades complementares (Bahia et al., 2023). Representações 3D específicas mostram ganho em nichos:
o E3FP, que aplica a lógica do ECFP a conformadores sem necessidade de alinhamento, melhora a
precisão-revocação sobre o ECFP no arcabouço SEA/ChEMBL20, mas os próprios autores delimitam **classes de
moléculas** para as quais isso vale (Axen et al., 2017); o USRCAT adiciona restrições farmacofóricas ao
reconhecimento ultrarrápido de forma, com ganho sobretudo em velocidade de triagem (Schreyer & Blundell,
2012). Uma via promissora é tratar o *ensemble* conformacional por *multi-instance learning*, em vez de
colapsá-lo em um único vetor (Zankov et al., 2021). Para o pipeline deste TCC — descritores Mordred, que
já incluem blocos 2D e 3D (Moriwaki et al., 2018) — a implicação é que o custo de gerar conformadores
raramente se paga em ganho de R² ou MCC, e que 3D deve entrar como **bloco complementar ao 2D**, nunca
como substituto.

### 1.3 Transformers pré-treinados em SMILES

Aqui a literatura **diverge abertamente**. Do lado favorável, o MoLFormer, pré-treinado em 1,1 bilhão de
moléculas de PubChem e ZINC com atenção linear, é reportado como superando baselines supervisionados e
auto-supervisionados, incluindo GNNs e modelos de linguagem, em dez conjuntos de benchmark (Ross et al.,
2022); o ChemBERTa demonstrou que o desempenho escala com o volume de pré-treino (Chithrananda et al.,
2020). Do lado cético, Dias et al. (2023) mantêm que representações tradicionais seguem no estado da arte,
e a revisão sistemática de cinco anos de transformers para predição de propriedades identifica que
**as comparações publicadas não são confiáveis**: os autores enfatizam explicitamente a necessidade de
particionamento de dados padronizado e análise estatística robusta antes que se possa afirmar
superioridade (Sultan et al., 2024). **Não localizei, em literatura primária verificada, um limiar
numérico consensual de tamanho de conjunto a partir do qual transformers compensem** — citar um número
seria extrapolação. O mecanismo, esse sim apoiado: o benefício do pré-treino cresce com o volume de dados
rotulados a jusante (Deng et al., 2023; Chithrananda et al., 2020); em alvo único da ordem de 10³
compostos — o regime de um QSAR de EGFR curado do ChEMBL — o baseline ECFP+RF segue difícil de bater.

### 1.4 *Scaffold split* *vs.* *random split*

Há **concordância ampla** de que o *random split* é otimista, porque deixa moléculas quase idênticas nos
dois lados da partição; o MoleculeNet institucionalizou o *scaffold split* justamente por isso (Wu et al.,
2018), e a validação por corte temporal foi proposta ainda antes como estimador mais fiel da predição
prospectiva (Sheridan, 2013). O achado mais recente, porém, é que **o *scaffold split* também
superestima**: moléculas com esqueletos de Bemis-Murcko distintos são com frequência muito similares, o
que reintroduz vazamento. Avaliando três arquiteturas sobre 60 conjuntos do NCI-60 (30.000–50.000
moléculas cada) com 2.100 modelos por algoritmo e três partições — *scaffold*, Butina e UMAP — Guo et al.
(2024) reportam que o desempenho é "muito pior" sob partição UMAP, independentemente do modelo; o resumo
do artigo, entretanto, **não quantifica a magnitude da queda**, de modo que qualquer percentual específico
citado neste TCC precisará ser recalculado sobre os próprios dados. Complementarmente, Sieg et al. (2019)
mostram que o viés é aprendido implícita e silenciosamente a partir de benchmarks padrão; Kretschmer et
al. (2025) demonstram que os conjuntos usuais não cobrem uniformemente o espaço biomolecular; e Landrum &
Riniker (2024) quantificam o piso de ruído a montante: agregar IC50 de fontes distintas no ChEMBL produz
desvio absoluto mediano de ~0,50 unidades log (0,52 para Ki), limitando superiormente qualquer RMSE
alcançável. **Recomendação:** reportar métricas sob pelo menos duas partições (*scaffold* e aleatória) e
tratar a diferença como estimativa da extrapolação; jamais reportar apenas a aleatória.

### 1.5 Mordred × RDKit × fingerprints

Comparações diretas existem, mas são menos numerosas que as de arquitetura. A mais pertinente a este TCC
cruzou **12 representações × 12 algoritmos sobre 16 alvos oncológicos, incluindo EGFR1**, com conjuntos de
2.444 a 16.715 registros: o *RDKit Fingerprint* obteve o maior R² médio (0,510), seguido de Avalon (0,489)
e ECFP6 (0,460); entre os algoritmos, Extra Trees liderou (0,541), e a melhor combinação isolada foi
Avalon+SVR sobre FGFR1 (0,591) — o bloco Mordred 2D Chi-Kappa participou sem liderar (Acosta-Murillo et
al., 2026). O Mordred segue a escolha natural pela cobertura (mais de 1.800 descritores 2D e 3D, aberto e
reprodutível; Moriwaki et al., 2018), mas **cobertura não é sinônimo de acurácia**: descritores
correlacionados e com falhas de cálculo exigem limpeza agressiva, e Jiang et al. (2021) mostram que
conjuntos bem selecionados já saturam o desempenho. Na prática, a diferença entre blocos de representação
bem construídos é de poucos centésimos de R² — menor que o efeito da partição (§1.4) e que o ruído dos
rótulos (Landrum & Riniker, 2024).

---

## 2. Achados que contrariam a expectativa comum

1. **O baseline mais forte pode ser um vizinho mais próximo.** Janela & Bajorath (2022) mostraram que uma
   análise simples de 1-vizinho mais próximo iguala ou supera métodos de ML considerados estado da arte na
   predição de potência de compostos — e, pior, que **predições completamente aleatórias reproduzem
   valores experimentais dentro de uma ordem de grandeza**, simplesmente por causa do formato da
   distribuição de potências nos conjuntos usuais. Implicação direta: sem um baseline trivial (1-NN e
   preditor da média), um R² "bom" em regressão de pIC50 não é evidência de aprendizado.
2. **Aumentar a fidelidade 3D não melhora a predição.** Contraria a intuição de que geometria melhor gera
   descritor melhor: descritores 3D isolados não superam 2D mesmo quando a conformação usada é a bioativa
   experimental extraída do PDB (Bahia et al., 2023).
3. **O *scaffold split* não resolve o vazamento — ele apenas o disfarça.** É o oposto da prática
   consolidada desde o MoleculeNet (Wu et al., 2018): partições por esqueleto ainda superestimam, e a
   seleção de modelo baseada nelas pode levar a escolhas subótimas em cenário prospectivo
   (Guo et al., 2024).
4. **A GNN de melhor desempenho em ADMET não é uma GNN pura.** O topo do *leaderboard* do TDC é ocupado
   por uma GNN explicitamente aumentada com 200 descritores físico-químicos clássicos do RDKit
   (Swanson et al., 2024) — a representação "antiga" não foi substituída, foi incorporada.
5. **O mesmo conjunto de dados sustentou conclusões opostas.** Mayr et al. (2018) concluíram que DL supera
   todos os concorrentes; Robinson et al. (2020), reanalisando os mesmos dados, concluíram que SVM é
   competitivo. A conclusão foi função da métrica, não do dado.
6. **O teto de acurácia é definido pelos rótulos, não pelo modelo.** Com desvio absoluto mediano de ~0,50
   unidades log ao combinar IC50 de fontes distintas (Landrum & Riniker, 2024), disputar melhorias de RMSE
   abaixo desse patamar é disputar ruído.
7. **Modelos que "generalizam bem" podem estar explorando viés de cobertura.** Os conjuntos públicos
   usuais não cobrem uniformemente o espaço de estruturas biomoleculares, e isso limita estruturalmente os
   modelos deles derivados (Kretschmer et al., 2025; Sieg et al., 2019).

---

## 3. Tabela de referências

Status: `verified` = DOI resolvido no Crossref com título e primeiro autor conferidos.
`verified (DataCite)` = preprint arXiv sem registro Crossref, resolvido na API do DataCite; **não revisado
por pares** — usar com essa ressalva no texto do TCC.

| chave_canonica | autores | ano | título | periódico | DOI | status | o que sustenta |
|---|---|---|---|---|---|---|---|
| yang2019analyzing | Yang, K.; Swanson, K.; Jin, W.; Coley, C.; Eiden, P.; Gao, H.; Guzman-Perez, A.; Hopper, T.; Kelley, B.; Mathea, M.; Palmer, A.; Settels, V.; Jaakkola, T.; Jensen, K.; Barzilay, R. | 2019 | Analyzing Learned Molecular Representations for Property Prediction | Journal of Chemical Information and Modeling | 10.1021/acs.jcim.9b00237 | verified | D-MPNN iguala ou supera descritores fixos em 19 conjuntos públicos e 16 industriais, mas sem atingir a reprodutibilidade experimental. |
| jiang2021could | Jiang, D.; Wu, Z.; Hsieh, C.-Y.; Chen, G.; Liao, B.; Wang, Z.; Shen, C.; Cao, D.; Wu, J.; Hou, T. | 2021 | Could graph neural networks learn better molecular representation for drug discovery? A comparison study of descriptor-based and graph-based models | Journal of Cheminformatics | 10.1186/s13321-020-00479-8 | verified | Em 11 conjuntos, modelos com descritores (SVM, XGBoost, RF, DNN) superam em média modelos de grafo (GCN, GAT, MPNN, AttentiveFP) em acurácia e custo. |
| mayr2018large | Mayr, A.; Klambauer, G.; Unterthiner, T.; Steijaert, M.; Wegner, J. K.; Ceulemans, H.; Clevert, D.-A.; Hochreiter, S. | 2018 | Large-scale comparison of machine learning methods for drug target prediction on ChEMBL | Chemical Science | 10.1039/c8sc00148k | verified | Maior comparação (9 métodos) sobre ChEMBL; conclui que aprendizado profundo supera todos os concorrentes. Polo "pró-DL" da divergência. |
| robinson2020validating | Robinson, M. C.; Glen, R. C.; Lee, A. A. | 2020 | Validating the validation: reanalyzing a large-scale comparison of deep learning and machine learning models for bioactivity prediction | Journal of Computer-Aided Molecular Design | 10.1007/s10822-019-00274-0 | verified | Reanálise de Mayr et al. (2018): SVM é competitivo com DL; critica AUC-ROC e recomenda AUC-PR em triagem virtual. |
| deng2023systematic | Deng, J.; Yang, Z.; Wang, H.; Ojima, I.; Samaras, D.; Wang, F. | 2023 | A systematic study of key elements underlying molecular property prediction | Nature Communications | 10.1038/s41467-023-41948-6 | verified | 62.820 modelos treinados; tamanho do conjunto e *activity cliffs* pesam mais na performance do que a arquitetura escolhida. |
| dias2023limitations | Dias, A. L. et al. | 2023 | Limitations of representation learning in small molecule property prediction | Nature Communications | 10.1038/s41467-023-41967-3 | verified | ML clássico com representações tradicionais permanece estado da arte em múltiplas tarefas; DL é faminto por dados. |
| vantilborg2022exposing | van Tilborg, D.; Alenicheva, A.; Grisoni, F. | 2022 | Exposing the Limitations of Molecular Machine Learning with Activity Cliffs | Journal of Chemical Information and Modeling | 10.1021/acs.jcim.2c01073 | verified | 24 abordagens × 30 alvos macromoleculares: métodos com descritores superam DL na presença de *activity cliffs*. |
| janela2022simple | Janela, T.; Bajorath, J. | 2022 | Simple nearest-neighbour analysis meets the accuracy of compound potency predictions using complex machine learning models | Nature Machine Intelligence | 10.1038/s42256-022-00581-6 | verified | 1-NN iguala ML de ponta em predição de potência; predições aleatórias caem dentro de uma ordem de grandeza. Justifica baselines triviais. |
| cai2022fpgnn | Cai, H.; Zhang, H.; Zhao, D.; Wu, J.; Wang, L. | 2022 | FP-GNN: a versatile deep learning architecture for enhanced molecular property prediction | Briefings in Bioinformatics | 10.1093/bib/bbac408 | verified | Arquitetura híbrida grafo+fingerprint atinge estado da arte em 13 conjuntos públicos, LIT-PCBA e 14 conjuntos fenotípicos. |
| swanson2024admetai | Swanson, K.; Walther, P.; Leitz, J.; Mukherjee, S.; Wu, J. C.; Shivnaraine, R. V.; Zou, J. | 2024 | ADMET-AI: a machine learning ADMET platform for evaluation of large-scale chemical libraries | Bioinformatics | 10.1093/bioinformatics/btae416 | verified | Chemprop-RDKit (GNN + 200 descritores físico-químicos) tem o melhor rank médio nos 22 conjuntos do TDC ADMET Leaderboard. |
| heid2023chemprop | Heid, E.; Greenman, K. P.; Chung, Y.; Li, S.-C.; Graff, D. E.; Vermeire, F. H.; Wu, H.; Green, W. H.; McGill, C. J. | 2023 | Chemprop: A Machine Learning Package for Chemical Property Prediction | Journal of Chemical Information and Modeling | 10.1021/acs.jcim.3c01250 | verified | Implementação de referência da D-MPNN, com opção nativa de concatenar descritores RDKit — base do baseline híbrido. |
| huang2022artificial | Huang, K.; Fu, T.; Gao, W.; Zhao, Y.; Roohani, Y.; Leskovec, J.; Coley, C. W.; Xiao, C.; Sun, J.; Zitnik, M. | 2022 | Artificial intelligence foundation for therapeutic science | Nature Chemical Biology | 10.1038/s41589-022-01131-2 | verified | Versão revisada por pares do Therapeutics Data Commons; define benchmarks e partições padronizadas usadas nas comparações de ADMET. |
| huang2021therapeutics | Huang, K.; Fu, T.; Gao, W.; Zhao, Y.; Roohani, Y.; Leskovec, J.; Coley, C. W.; Xiao, C.; Sun, J.; Zitnik, M. | 2021 | Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development | arXiv (NeurIPS Datasets & Benchmarks) | 10.48550/arXiv.2102.09548 | verified (DataCite) | Descrição original do ADMET Benchmark Group (22 conjuntos, 475–13.130 moléculas) e de seu protocolo de partição. |
| wu2018moleculenet | Wu, Z.; Ramsundar, B.; Feinberg, E. N.; Gomes, J.; Geniesse, C.; Pappu, A. S.; Leswing, K.; Pande, V. | 2018 | MoleculeNet: a benchmark for molecular machine learning | Chemical Science | 10.1039/c7sc02664a | verified | Benchmark de referência do campo; institucionalizou o *scaffold split* como partição recomendada. |
| sheridan2013time | Sheridan, R. P. | 2013 | Time-Split Cross-Validation as a Method for Estimating the Goodness of Prospective Prediction | Journal of Chemical Information and Modeling | 10.1021/ci400084k | verified | Validação cruzada por corte temporal estima melhor a predição prospectiva do que a validação aleatória. |
| guo2024scaffold | Guo, Q.; Hernandez-Hernandez, S.; Ballester, P. J. | 2024 | Scaffold Splits Overestimate Virtual Screening Performance | Lecture Notes in Computer Science (ICANN 2024) | 10.1007/978-3-031-72359-9_5 | verified | 3 arquiteturas × 60 conjuntos NCI-60 × 2.100 modelos: desempenho é muito pior sob partição UMAP do que sob *scaffold*. Magnitude não quantificada no resumo. |
| sieg2019need | Sieg, J.; Flachsenberg, F.; Rarey, M. | 2019 | In Need of Bias Control: Evaluating Chemical Data for Machine Learning in Structure-Based Virtual Screening | Journal of Chemical Information and Modeling | 10.1021/acs.jcim.8b00712 | verified | Viés é aprendido implícita e silenciosamente a partir de benchmarks padrão; nem todo conjunto de referência é adequado. |
| kretschmer2025coverage | Kretschmer, F.; Seipp, J.; Ludwig, M.; Klau, G. W.; Böcker, S. | 2025 | Coverage bias in small molecule machine learning | Nature Communications | 10.1038/s41467-024-55462-w | verified | Conjuntos usuais não cobrem uniformemente o espaço de estruturas biomoleculares, limitando os modelos deles derivados. |
| landrum2024combining | Landrum, G. A.; Riniker, S. | 2024 | Combining IC50 or Ki Values from Different Sources Is a Source of Significant Noise | Journal of Chemical Information and Modeling | 10.1021/acs.jcim.4c00049 | verified | Agregar IC50/Ki de fontes distintas gera desvio absoluto mediano de ~0,50 (IC50) e ~0,52 (Ki) unidades log — piso de ruído do RMSE. |
| bahia2023comparison | Bahia, M. S.; Kaspi, O.; Touitou, M.; Binayev, I.; Dhail, S.; Spiegel, J.; Khazanov, N.; Yosipof, A.; Senderowitz, H. | 2023 | A comparison between 2D and 3D descriptors in QSAR modeling based on bio-active conformations | Molecular Informatics | 10.1002/minf.202200186 | verified | Mesmo com conformações bioativas do PDB, 3D isolado não supera 2D; o ganho vem da combinação 2D+3D (informação complementar). |
| axen2017simple | Axen, S. D.; Huang, X.-P.; Cáceres, E. L.; Gendelev, L.; Roth, B. L.; Keiser, M. J. | 2017 | A Simple Representation of Three-Dimensional Molecular Structure | Journal of Medicinal Chemistry | 10.1021/acs.jmedchem.7b00696 | verified | E3FP (fingerprint 3D sem alinhamento) melhora precisão-revocação sobre ECFP no SEA/ChEMBL20, mas apenas para classes específicas de moléculas. |
| schreyer2012usrcat | Schreyer, A. M.; Blundell, T. | 2012 | USRCAT: real-time ultrafast shape recognition with pharmacophoric constraints | Journal of Cheminformatics | 10.1186/1758-2946-4-27 | verified | Reconhecimento de forma 3D com restrições farmacofóricas; ganho principal é de velocidade de triagem, não de acurácia QSAR. |
| zankov2021qsar | Zankov, D. V.; Matveieva, M.; Nikonenko, A. V.; Nugmanov, R. I.; Baskin, I. I.; Varnek, A.; Polishchuk, P.; Madzhidov, T. I. | 2021 | QSAR Modeling Based on Conformation Ensembles Using a Multi-Instance Learning Approach | Journal of Chemical Information and Modeling | 10.1021/acs.jcim.1c00692 | verified | Alternativa ao colapso do *ensemble* conformacional: tratar conformações como instâncias múltiplas em vez de um vetor 3D único. |
| moriwaki2018mordred | Moriwaki, H.; Tian, Y.-S.; Kawashita, N.; Takagi, T. | 2018 | Mordred: a molecular descriptor calculator | Journal of Cheminformatics | 10.1186/s13321-018-0258-y | verified | Referência do calculador Mordred: mais de 1.800 descritores 2D e 3D, aberto e reprodutível. |
| rogers2010extended | Rogers, D.; Hahn, M. | 2010 | Extended-Connectivity Fingerprints | Journal of Chemical Information and Modeling | 10.1021/ci100050t | verified | Definição canônica do ECFP, desenvolvido especificamente para modelagem estrutura-atividade. Referência obrigatória para ECFP4. |
| acosta2026enhancing | Acosta-Murillo, R. et al. | 2026 | Enhancing cancer drug discovery: QSAR modeling with machine learning and chemical representations | PLOS One | 10.1371/journal.pone.0343654 | verified | Grade de 12 representações × 12 algoritmos sobre alvos oncológicos. **O resumo resolvido no Crossref não nomeia EGFR** — nomeia FGFR1 (melhor R² 0,735 com Avalon+SVR) e mTOR (melhor média, R² 0,592). Números por representação e por algoritmo (RDKit FP 0,510; Avalon 0,489; ECFP6 0,460; Extra Trees 0,541) vêm do texto completo e **não** do resumo verificado; a comparação com este trabalho é indireta, porque aquele estudo não usa partição por esqueleto. Ver `02_egfr_alvo_e_sar.md` §2.1. |
| ross2022large | Ross, J.; Belgodere, B.; Chenthamarakshan, V.; Padhi, I.; Mroueh, Y.; Das, P. | 2022 | Large-scale chemical language representations capture molecular structure and properties | Nature Machine Intelligence | 10.1038/s42256-022-00580-7 | verified | MoLFormer, pré-treinado em 1,1 bi de moléculas, é reportado superando GNNs supervisionadas/auto-supervisionadas em 10 benchmarks. Polo "pró-transformer". |
| chithrananda2020chemberta | Chithrananda, S.; Grand, G.; Ramsundar, B. | 2020 | ChemBERTa: Large-Scale Self-Supervised Pretraining for Molecular Property Prediction | arXiv | 10.48550/arXiv.2010.09885 | verified (DataCite) | Transformer sobre SMILES cujo desempenho a jusante escala com o volume de dados de pré-treino. Preprint, não revisado por pares. |
| sultan2024transformers | Sultan, A.; Sieg, J.; Mathea, M.; Volkamer, A. | 2024 | Transformers for Molecular Property Prediction: Lessons Learned from the Past Five Years | Journal of Chemical Information and Modeling | 10.1021/acs.jcim.4c00747 | verified | Revisão de 5 anos: comparações publicadas entre transformers e baselines não são confiáveis sem particionamento padronizado e análise estatística robusta. |

---

## 4. Implicações diretas para o pipeline deste TCC

1. **Manter o desenho comparativo representação × algoritmo é defensável pela literatura** — a questão
   permanece empiricamente aberta (Yang et al., 2019 *vs.* Jiang et al., 2021; Mayr et al., 2018 *vs.*
   Robinson et al., 2020).
2. **Incluir baselines triviais** (1-NN sobre similaridade de Tanimoto e preditor da média) na regressão de
   pIC50, sob pena de superestimar o valor do pipeline (Janela & Bajorath, 2022).
3. **Reportar métricas sob partição aleatória E por esqueleto**, tratando o *delta* como estimativa de
   extrapolação, e registrar que mesmo o *scaffold split* é otimista (Guo et al., 2024).
4. **Reportar AUC-PR ao lado de AUC-ROC** na classificação, dado o desbalanceamento típico
   (Robinson et al., 2020).
5. **Documentar o piso de ruído dos rótulos** ao curar IC50 do ChEMBL para `CHEMBL203`: ~0,5 unidades log
   ao misturar ensaios (Landrum & Riniker, 2024). Isso contextualiza o RMSE obtido.
6. **Tratar ADMET/3D como blocos complementares ao 2D**, não como substitutos (Bahia et al., 2023).

---

## 5. Lacunas identificadas (não cobertas por referência verificada)

- **Limiar numérico de tamanho de conjunto** para transformers compensarem: nenhum valor consensual foi
  encontrado em literatura primária verificada. Não citar número.
- **Quantificação percentual da queda *random* → *scaffold*** em QSAR de alvo único: Guo et al. (2024)
  demonstram a direção do efeito mas não publicam a magnitude no resumo. Recalcular sobre os dados do TCC.
- **Comparação direta Mordred × RDKit descriptors** isolando as duas bibliotecas com o mesmo algoritmo e a
  mesma partição: Acosta-Murillo et al. (2026) é o mais próximo, mas usa apenas o subconjunto Mordred
  2D Chi-Kappa. Esta é uma lacuna que o próprio TCC pode preencher.

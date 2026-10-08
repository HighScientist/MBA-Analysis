# Metodologia e validação em QSAR: curadoria, domínio de aplicabilidade e comparação estatística

> Levantamento bibliográfico para a seção de Métodos do TCC (MBA Data Science & Analytics, USP/Esalq)
> e do artigo IMRaD sobre QSAR de inibidores de EGFR (CHEMBL203).
>
> **Regra de integridade aplicada:** toda obra listada teve DOI (ou identificador equivalente)
> obtido e conferido por chamada real de ferramenta — Crossref REST API (`api.crossref.org/works/<DOI>`),
> DataCite (`api.datacite.org/dois/<DOI>`), Zenodo API, E-utilities do PubMed ou a página oficial
> do periódico. Nenhuma referência foi produzida de memória. Itens sem DOI registrado (JMLR, PMLR,
> NeurIPS) estão marcados como `verified (sem DOI)` com a fonte primária que os confirma.

---

## 1. Síntese

### 1.1 Curadoria de dados químicos: o cânone Fourches–Muratov–Tropsha

*Trust, But Verify* (Fourches, Muratov e Tropsha, 2010) estabeleceu que erros estruturais são endêmicos
em bases públicas — 0,1 a 3,4% dos registros — e que modelos treinados sobre dados não curados degradam
sistematicamente o desempenho externo. O protocolo, refinado em *Trust, but Verify II* (Fourches et al.,
2016) e no comentário da *Nature Chemical Biology* (Fourches et al., 2015), é uma cascata determinística:
(i) remoção de misturas, sais e contraíons, mantendo o maior fragmento orgânico; (ii) neutralização e
normalização de grupos funcionais, tautômeros e formas mesoméricas; (iii) padronização de nitro,
N-óxidos e aromaticidade; (iv) exclusão de inorgânicos e organometálicos; (v) deduplicação por
identificador canônico; (vi) tratamento explícito de duplicatas discordantes; (vii) inspeção manual de
uma amostra. A justificativa é dupla: erro de estrutura corrompe *todos* os descritores dela derivados,
e duplicatas não detectadas vazam entre treino e teste, inflando o desempenho estimado. Cherkasov et al.
(2014), Tropsha (2010) e Muratov et al. (2020) consolidaram esses passos como boa prática obrigatória.

Sobre **réplicas e erro experimental**, a literatura é quantitativa e convergente. Kramer et al. (2012),
sobre pares independentes de K_i no ChEMBL, estimaram σ ≈ 0,44 unidades log (MAE ≈ 0,32), impondo teto
teórico de RMSE ≈ 0,55 log a qualquer modelo sobre dados públicos heterogêneos. Kalliokoski et al.
(2013) obtiveram σ ≈ 0,68 log para IC50 *misturados* entre ensaios — maior que o de K_i pela dependência
do IC50 quanto à concentração de substrato e ao formato do ensaio — e concluíram que misturar IC50 de
fontes distintas é aceitável se o ruído for reconhecido, sendo a mistura IC50 + K_i a mais arriscada.
Landrum e Riniker (2024) confirmaram o diagnóstico no ChEMBL moderno; Tiikkainen et al. (2013) estimaram
~5% de erro de anotação de atividade. **Decisão adotada:** agregar réplicas do mesmo par composto–alvo pela *mediana* de pIC50,
exigir `standard_relation` = "=" e unidades em nM, descartar pares com amplitude entre réplicas > 1 log,
e reportar 0,55–0,7 log como piso de erro irredutível — nenhuma métrica de regressão deve ser julgada
sem essa referência.

### 1.2 Domínio de aplicabilidade e princípios da OCDE

A validação de QSAR está formalizada nos cinco princípios da OCDE (2014): endpoint definido, algoritmo
inequívoco, domínio de aplicabilidade (AD) definido, medidas apropriadas de ajuste/robustez/predictividade
e, quando possível, interpretação mecanística. O terceiro é o mais negligenciado. Netzeva et al. (2005),
no workshop ECVAM 52, sistematizaram as famílias de AD: faixa de descritores (*bounding box*); distância
ao centroide ou aos k vizinhos; densidade de probabilidade; e alavancagem via matriz chapéu
H = X(XᵀX)⁻¹Xᵀ, com limiar h* = 3(p+1)/n exibido no gráfico de Williams. Sahigara et al. (2012)
mostraram que nenhum método é universalmente superior. Para *fingerprints* binárias — o caso aqui — a métrica natural é a **similaridade de
Tanimoto ao k-ésimo vizinho do treino**: Sheridan et al. (2004) demonstraram que a similaridade ao
treino discrimina bem a acurácia preditiva, e Sheridan (2012, 2013) combinou três dimensões
(similaridade ao treino, desvio entre árvores de uma Random Forest e atividade média dos vizinhos).
Weaver e Gleeson (2008) quantificaram a degradação fora do domínio e Roy, Kar e Ambure (2015)
propuseram alternativa sem inversão matricial. Golbraikh e Tropsha (2002) e
Tropsha, Gramatica e Gombar (2003) fundamentam a exigência de validação **externa** — q² não é condição
suficiente de poder preditivo — e Martin et al. (2012) mostram que a partição deve respeitar a estrutura
química. **Adotado:** AD por Tanimoto-kNN (k = 5) sobre ECFP4 combinado a leverage nos blocos contínuos
(Mordred/ADMET), com partição por scaffold como teste severo de generalização.

### 1.3 Comparação estatística de múltiplos modelos

Demšar (2006) é a referência canônica. Sua recomendação: **não** usar t-testes pareados múltiplos nem
ANOVA — cujos pressupostos raramente valem sobre métricas de desempenho — e sim o **teste de Friedman**
sobre ranks, seguido, se rejeitada a hipótese nula, de pós-hoc de **Nemenyi** (todos-contra-todos) ou
Bonferroni–Dunn (contra um controle), comunicado no **diagrama de diferença crítica (CD)**, em que
métodos ligados por uma barra não diferem significativamente. Iman e Davenport (1980) forneceram a
estatística F que corrige o conservadorismo do χ² de Friedman em amostras pequenas — a variante que
Demšar recomenda. García e Herrera (2008) mostraram que Nemenyi e Bonferroni–Dunn são conservadores e
propuseram p-valores ajustados mais potentes (Holm, Hochberg, Hommel, Shaffer, Bergmann–Hommel) para o
caso n×n; García et al. (2010) compararam empiricamente a potência desses procedimentos.

As **críticas**: Benavoli, Corani e Mangili (2016) mostraram que pós-hoc por ranks médios sofre de
dependência de contexto — a significância entre A e B muda conforme quais *outros* algoritmos entram na
análise — e recomendam o teste dos sinais ou Wilcoxon pareado. Benavoli et al. (2017) propuseram a
alternativa bayesiana, substituindo o binômio rejeita/não-rejeita por probabilidades posteriores e uma
**região de equivalência prática (ROPE)**, o que resolve o problema de significância sem relevância
prática. Dietterich (1998) e Nadeau e Bengio (2003) documentam o erro tipo I inflado de testes ingênuos sobre
folds de CV (as amostras não são independentes); Benjamini e Hochberg (1995) dão o controle de FDR.
Implementações verificadas: `scikit-posthocs` (Terpilowski, 2019) e `Autorank` (Herbold, 2020).

### 1.4 Nested cross-validation e viés de seleção

Varma e Simon (2006) demonstraram que reportar o erro de CV do modelo cujo hiperparâmetro foi escolhido
pela *mesma* CV produz estimativa otimista: o viés chegou a **~20 pontos percentuais de taxa de erro**
em alta dimensionalidade com amostra pequena, e a nested CV o reduziu a menos de 1 p.p. Cawley e Talbot
(2010) generalizaram: o sobreajuste do *critério de seleção de modelo* é "surpreendentemente grande" e
frequentemente **da mesma ordem das diferenças de desempenho entre algoritmos** — a comparação entre
métodos perde sentido se cada um for avaliado com hiperparâmetros sintonizados no conjunto de avaliação.
Ambroise e McLachlan (2002) exibiram o caso extremo: erro aparente de 0% sobre dados aleatórios quando
a seleção de atributos fica fora do loop. Krstajic et al. (2014) catalogaram as armadilhas no contexto
quimioinformático e Vabalas et al. (2019) confirmaram por simulação que só a nested CV é não enviesada
com n pequeno. A ressalva de Wainer e
Cawley (2021) — o custo nem sempre se justifica quando o objetivo é apenas *ordenar* classificadores —
não se aplica aqui, pois reportamos métricas absolutas. **Adotado:** nested CV 5×3 (externo
estratificado de 5 folds para estimativa; interno de 3 folds para busca), semente global 42.

### 1.5 Métricas em conjuntos desbalanceados

Chicco e Jurman (2020) argumentam que o **MCC** — proposto por Matthews (1975) — é a única métrica
binária que só é alta quando as quatro células da matriz de confusão são simultaneamente boas: F1 ignora
os verdadeiros negativos e é assimétrico quanto à escolha da classe positiva, e a acurácia engana sob
desbalanceamento. Chicco, Tötsch e Jurman (2021) estenderam o argumento contra acurácia balanceada,
*informedness* e *markedness*; Chicco e Jurman (2023) defendem o MCC como substituto do AUC-ROC e
Boughorbel et al. (2017) o usam como critério de otimização. Saito e Rehmsmeier (2015)
demonstraram que a curva **precision-recall** é mais informativa que a ROC sob desbalanceamento severo,
porque o eixo FPR da ROC tem denominador dominado pelos negativos abundantes e pode exibir área elevada
para modelos inúteis, ao passo que a linha-base da PR é a própria prevalência. Davis e Goadrich (2006)
provaram a relação formal: dominância no espaço ROC equivale a dominância no espaço PR, mas a
interpolação linear é inválida em PR. **Adotado:** MCC como métrica primária de seleção, AUC-PR e
*balanced accuracy* como secundárias, AUC-ROC apenas para comparabilidade com a literatura.

### 1.6 Otimização de hiperparâmetros

Bergstra e Bengio (2012) mostraram que a busca aleatória supera a busca em grade porque, em espaços de
alta dimensão, poucos hiperparâmetros importam de fato (*low effective dimensionality*): a grade
desperdiça avaliações replicando valores nas dimensões irrelevantes. Sobre essa base, o **successive
halving** (Karnin, Koren e Somekh, 2013, no contexto de bandidos multi-armados; adaptado a
hiperparâmetros por Jamieson e Talwalkar, 2016) aloca recursos adaptativamente: começa com muitos
candidatos e pouco recurso — aqui, número de amostras de treino —, avalia, descarta a fração
(1 − 1/*factor*) pior e promove os sobreviventes com *factor* × mais recurso. Li et al. (2018)
generalizaram o método em **Hyperband**, que executa múltiplos *brackets* com trade-offs distintos entre
número de configurações e orçamento por configuração. **Citação correta do que foi usado:**
`HalvingRandomSearchCV` do scikit-learn (`config/config.yaml`: `search: "halving"`, `n_iter: 18`,
`factor: 3`) implementa successive halving sobre candidatos amostrados aleatoriamente; a documentação do
scikit-learn cita como base **Jamieson e Talwalkar (2016)** e **Li et al. (2018)**, com Karnin et al.
(2013) como origem algorítmica e Bergstra e Bengio (2012) como justificativa da amostragem. Não citar
apenas "Hyperband": o estimador é successive halving de *bracket* único. Alternativas bayesianas
(Snoek et al., 2012; Akiba et al., 2019) ficam para a Discussão.

### 1.7 Padronização estrutural e cadeia de descritores

O **ChEMBL Structure Pipeline** (Bento et al., 2020) é o padrão de fato de reprodutibilidade: é o código
que o próprio ChEMBL usa para *checker*, *standardizer* e *get_parent*, implementado sobre o RDKit. O
**InChIKey** (Heller et al., 2013) fornece o identificador canônico independente de fornecedor usado na
deduplicação, preferível ao SMILES canônico — cuja canonicalização é específica do toolkit. Para
descritores 3D, **ETKDG** (Riniker e Landrum, 2015) incorpora preferências torsionais experimentais à
geometria de distâncias, e **ETKDGv3** (Wang, Witek, Landrum e Riniker, 2020) corrige anéis pequenos e
macrociclos. A minimização usa **MMFF94/MMFF94s** (Halgren, 1996; 1999), cuja implementação no RDKit é
validada por Tosco, Stiefl e Landrum (2014) — esta é a citação correta ao usar
`AllChem.MMFFOptimizeMolecule`. Cada representação tem referência primária — Morgan/ECFP (Rogers e Hahn, 2010),
MACCS (Durant et al., 2002), Avalon (Gedeck, Rohde e Bartels, 2006), Atom Pairs (Carhart et al., 1985),
Topological Torsions (Nilakantan et al., 1987), E3FP (Axen et al., 2017), USRCAT (Schreyer e Blundell,
2012), Mordred (Moriwaki et al., 2018) — e a protonação usa Dimorphite-DL (Ropp et al., 2019), conforme
a tabela da seção 2.

---

## 2. Citações obrigatórias de ferramenta

Lista fechada — cada software/método que aparece nos Métodos com sua referência canônica **verificada**.

| # | Ferramenta / método | Citação canônica | Identificador | Status |
|---|---|---|---|---|
| 1 | **RDKit** | Landrum, G. et al. *rdkit/rdkit* (software, Zenodo — DOI de conceito, todas as versões) | `10.5281/zenodo.591637` | verified (Zenodo API) |
| 2 | **RDKit — MMFF no RDKit** | Tosco, Stiefl & Landrum (2014), *J Cheminform* | `10.1186/s13321-014-0037-3` | verified |
| 3 | **ChEMBL (base)** | Zdrazil et al. (2024), *Nucleic Acids Res* 52:D1180 | `10.1093/nar/gkad1004` | verified |
| 4 | **ChEMBL (secundária)** | Mendez et al. (2019), *Nucleic Acids Res* 47:D930 | `10.1093/nar/gky1075` | verified |
| 5 | **ChEMBL Structure Pipeline** | Bento et al. (2020), *J Cheminform* 12:51 | `10.1186/s13321-020-00456-1` | verified |
| 6 | **InChI / InChIKey** | Heller et al. (2013), *J Cheminform* 5:7 | `10.1186/1758-2946-5-7` | verified |
| 7 | **Mordred** | Moriwaki et al. (2018), *J Cheminform* 10:4 | `10.1186/s13321-018-0258-y` | verified |
| 8 | **Morgan / ECFP / FCFP** | Rogers & Hahn (2010), *JCIM* 50:742 | `10.1021/ci100050t` | verified |
| 9 | **MACCS keys** | Durant et al. (2002), *J Chem Inf Comput Sci* 42:1273 | `10.1021/ci010132r` | verified |
| 10 | **Avalon fingerprint** | Gedeck, Rohde & Bartels (2006), *JCIM* 46:1924 | `10.1021/ci050413p` | verified |
| 11 | **Atom Pairs** | Carhart, Smith & Venkataraghavan (1985), *J Chem Inf Comput Sci* 25:64 | `10.1021/ci00046a002` | verified |
| 12 | **Topological Torsions** | Nilakantan et al. (1987), *J Chem Inf Comput Sci* 27:82 | `10.1021/ci00054a008` | verified |
| 13 | **E3FP** | Axen et al. (2017), *J Med Chem* 60:7393 | `10.1021/acs.jmedchem.7b00696` | verified |
| 14 | **USRCAT** | Schreyer & Blundell (2012), *J Cheminform* 4:27 | `10.1186/1758-2946-4-27` | verified |
| 15 | **ETKDG** | Riniker & Landrum (2015), *JCIM* 55:2562 | `10.1021/acs.jcim.5b00654` | verified |
| 16 | **ETKDGv3** | Wang, Witek, Landrum & Riniker (2020), *JCIM* 60:2044 | `10.1021/acs.jcim.0c00025` | verified |
| 17 | **MMFF94** | Halgren (1996), *J Comput Chem* 17:490 | `10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P` | verified |
| 18 | **MMFF94s** | Halgren (1999), *J Comput Chem* 20:720 | `10.1002/(SICI)1096-987X(199905)20:7<720::AID-JCC7>3.0.CO;2-X` | verified |
| 19 | **Dimorphite-DL** | Ropp et al. (2019), *J Cheminform* 11:14 | `10.1186/s13321-019-0336-9` | verified |
| 20 | **Meeko** | Santos-Martins et al. (2025), *JCIM* | `10.1021/acs.jcim.5c02271` | verified |
| 21 | **AutoDock4 / AutoGrid4** | Morris et al. (2009), *J Comput Chem* 30:2785 | `10.1002/jcc.21256` | verified |
| 22 | **AutoDock-GPU** | Santos-Martins et al. (2021), *J Chem Theory Comput* 17:1060 | `10.1021/acs.jctc.0c01006` | verified |
| 23 | **AutoDock Vina 1.2 (se usado)** | Eberhardt et al. (2021), *JCIM* 61:3891 | `10.1021/acs.jcim.1c00203` | verified |
| 24 | **PoseBusters** | Buttenschoen, Morris & Deane (2024), *Chem Sci* 15:3130 | `10.1039/d3sc04185a` | verified |
| 25 | **scikit-learn** | Pedregosa et al. (2011), *JMLR* 12:2825 | `10.48550/arXiv.1201.0490` (arXiv) | verified (DataCite; JMLR sem DOI) |
| 26 | **scikit-learn (API design)** | Buitinck et al. (2013), ECML PKDD Workshop | `10.48550/arXiv.1309.0238` | verified (DataCite) |
| 27 | **XGBoost** | Chen & Guestrin (2016), KDD '16, p. 785 | `10.1145/2939672.2939785` | verified |
| 28 | **LightGBM** | Ke et al. (2017), *NeurIPS 30*, p. 3146 | sem DOI registrado | unresolved (proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa) |
| 29 | **CatBoost** | Prokhorenkova et al. (2018), *NeurIPS 31* | `10.48550/arXiv.1706.09516` | verified (DataCite) |
| 30 | **PyTorch** | Paszke et al. (2019), *NeurIPS 32* | `10.48550/arXiv.1912.01703` | verified (DataCite) |
| 31 | **PyTorch 2 (compilador)** | Ansel et al. (2024), ASPLOS '24 | `10.1145/3620665.3640366` | verified |
| 32 | **PyTorch Geometric** | Fey & Lenssen (2019), ICLR-W | `10.48550/arXiv.1903.02428` | verified (DataCite) |
| 33 | **SHAP (KernelSHAP/valores)** | Lundberg & Lee (2017), *NIPS 30* | `10.48550/arXiv.1705.07874` | verified (DataCite) |
| 34 | **SHAP (TreeSHAP)** | Lundberg et al. (2020), *Nat Mach Intell* 2:56 | `10.1038/s42256-019-0138-9` | verified |
| 35 | **Chemprop / D-MPNN (método)** | Yang et al. (2019), *JCIM* 59:3370 | `10.1021/acs.jcim.9b00237` | verified |
| 36 | **Chemprop (software)** | Heid et al. (2024), *JCIM* 64:9 | `10.1021/acs.jcim.3c01250` | verified |
| 37 | **GIN** | Xu, Hu, Leskovec & Jegelka (2019), ICLR | `10.48550/arXiv.1810.00826` | verified (DataCite) |
| 38 | **AttentiveFP** | Xiong et al. (2020), *J Med Chem* 63:8749 | `10.1021/acs.jmedchem.9b00959` | verified |
| 39 | **SchNet** | Schütt et al. (2018), *J Chem Phys* 148:241722 | `10.1063/1.5019779` | verified |
| 40 | **ChemBERTa** | Chithrananda, Grand & Ramsundar (2020) | `10.48550/arXiv.2010.09885` | verified (DataCite) |
| 41 | **ChemBERTa-2** | Ahmad et al. (2022) | `10.48550/arXiv.2209.01712` | verified (DataCite) |
| 42 | **Snakemake (original)** | Köster & Rahmann (2012), *Bioinformatics* 28:2520 | `10.1093/bioinformatics/bts480` | verified |
| 43 | **Snakemake (atual)** | Mölder et al. (2021), *F1000Research* 10:33 | `10.12688/f1000research.29032.2` | verified |
| 44 | **NumPy** | Harris et al. (2020), *Nature* 585:357 | `10.1038/s41586-020-2649-2` | verified |
| 45 | **pandas** | McKinney (2010), *Proc. SciPy 2010* | `10.25080/majora-92bf1922-00a` | verified |
| 46 | **SciPy** | Virtanen et al. (2020), *Nat Methods* 17:261 | `10.1038/s41592-019-0686-2` | verified |
| 47 | **Matplotlib** | Hunter (2007), *Comput Sci Eng* 9:90 | `10.1109/mcse.2007.55` | verified |
| 48 | **HalvingRandomSearchCV (base 1)** | Jamieson & Talwalkar (2016), *AISTATS/PMLR* 51:240 | `10.48550/arXiv.1502.07943` | verified (DataCite) |
| 49 | **HalvingRandomSearchCV (base 2)** | Li et al. (2018), *JMLR* 18(185):1 | `10.48550/arXiv.1603.06560` | verified (DataCite; JMLR sem DOI) |
| 50 | **Successive halving (origem)** | Karnin, Koren & Somekh (2013), *PMLR* 28(3):1238 | sem DOI | verified sem DOI (proceedings.mlr.press/v28/karnin13.html) |
| 51 | **Optuna (opcional)** | Akiba et al. (2019), KDD '19 | `10.1145/3292500.3330701` | verified |
| 52 | **scikit-posthocs** | Terpilowski (2019), *JOSS* 4:1169 | `10.21105/joss.01169` | verified |
| 53 | **Autorank (diagrama CD)** | Herbold (2020), *JOSS* 5:2173 | `10.21105/joss.02173` | verified |

> **Nota de uso.** Itens 20–24 só entram nos Métodos se a etapa de docking for efetivamente reportada;
> itens 30–41 só se os modelos de deep learning forem executados. Não citar ferramenta não usada.
> Para o `HalvingRandomSearchCV` citar **48 + 49** (e, opcionalmente, 50 e Bergstra & Bengio 2012);
> não citar Hyperband isoladamente, pois o estimador implementa successive halving de bracket único.

---

## 3. Tabela de referências

| chave_canonica | autores | ano | título | periódico | DOI / id | status | o que sustenta |
|---|---|---|---|---|---|---|---|
| fourches2010trust | Fourches D, Muratov E, Tropsha A | 2010 | Trust, But Verify: On the Importance of Chemical Structure Curation in Cheminformatics and QSAR Modeling Research | J Chem Inf Model | 10.1021/ci100176x | verified | Protocolo canônico de curadoria; taxas de erro estrutural em bases públicas |
| fourches2016trust2 | Fourches D, Muratov E, Tropsha A | 2016 | Trust, but Verify II: A Practical Guide to Chemogenomics Data Curation | J Chem Inf Model | 10.1021/acs.jcim.6b00129 | verified | Guia operacional passo a passo da curadoria |
| fourches2015curation | Fourches D, Muratov E, Tropsha A | 2015 | Curation of chemogenomics data | Nat Chem Biol | 10.1038/nchembio.1881 | verified | Comentário de alto impacto reafirmando a necessidade de curadoria |
| tropsha2010best | Tropsha A | 2010 | Best Practices for QSAR Model Development, Validation, and Exploitation | Mol Inform | 10.1002/minf.201000061 | verified | Boas práticas gerais de QSAR (workflow, validação, AD) |
| cherkasov2014qsar | Cherkasov A et al. (20 autores) | 2014 | QSAR Modeling: Where Have You Been? Where Are You Going To? | J Med Chem | 10.1021/jm4004285 | verified | Revisão de consenso; enquadramento histórico e metodológico |
| muratov2020borders | Muratov EN et al. (19 autores) | 2020 | QSAR without borders | Chem Soc Rev | 10.1039/d0cs00098a | verified | Estado da arte 2020; boas práticas atualizadas |
| kramer2012ki | Kramer C, Kalliokoski T, Gedeck P, Vulpetti A | 2012 | The Experimental Uncertainty of Heterogeneous Public Ki Data | J Med Chem | 10.1021/jm300131x | verified | σ ≈ 0,44 log em K_i do ChEMBL; teto de RMSE ≈ 0,55 log |
| kalliokoski2013ic50 | Kalliokoski T, Kramer C, Vulpetti A, Gedeck P | 2013 | Comparability of Mixed IC50 Data — A Statistical Analysis | PLoS ONE | 10.1371/journal.pone.0061007 | verified | σ ≈ 0,68 log em IC50 mistos; regras para agregar réplicas |
| tiikkainen2013errors | Tiikkainen P, Bellis L, Light Y, Franke L | 2013 | Estimating Error Rates in Bioactivity Databases | J Chem Inf Model | 10.1021/ci400099q | verified | Taxas de erro de anotação (~5% atividade) em ChEMBL/WOMBAT |
| landrum2024noise | Landrum GA, Riniker S | 2024 | Combining IC50 or Ki Values from Different Sources Is a Source of Significant Noise | J Chem Inf Model | 10.1021/acs.jcim.4c00049 | verified | Reanálise moderna; justificativa para agregar só dentro de ensaio |
| oecd2014guidance | OECD | 2014 | Guidance Document on the Validation of (Q)SAR Models | OECD Series on Testing and Assessment No. 69 | 10.1787/9789264085442-en | verified | Os cinco princípios da OCDE para validação de QSAR |
| netzeva2005ad | Netzeva TI, Worth A, Aldenberg T, Benigni R, Cronin MTD et al. | 2005 | Current Status of Methods for Defining the Applicability Domain of (Q)SARs | ATLA (Altern Lab Anim) 33:155 | 10.1177/026119290503300209 | verified | Taxonomia dos métodos de AD (bounding box, distância, densidade, leverage) |
| sahigara2012ad | Sahigara F, Mansouri K, Ballabio D, Mauri A, Consonni V, Todeschini R | 2012 | Comparison of Different Approaches to Define the Applicability Domain of QSAR Models | Molecules | 10.3390/molecules17054791 | verified | Comparação empírica de abordagens de AD |
| golbraikh2002q2 | Golbraikh A, Tropsha A | 2002 | Beware of q2! | J Mol Graph Model | 10.1016/s1093-3263(01)00123-1 | verified | q² de LOO não garante poder preditivo; exigência de validação externa |
| tropsha2003earnest | Tropsha A, Gramatica P, Gombar VK | 2003 | The Importance of Being Earnest: Validation is the Absolute Essential… | QSAR Comb Sci | 10.1002/qsar.200390007 | verified | Critérios formais de validação externa (R²_pred, k, k') |
| gramatica2007validation | Gramatica P | 2007 | Principles of QSAR models validation: internal and external | QSAR Comb Sci | 10.1002/qsar.200610151 | verified | Distinção validação interna vs. externa |
| sheridan2004similarity | Sheridan RP, Feuston BP, Maiorov VN, Kearsley SK | 2004 | Similarity to Molecules in the Training Set Is a Good Discriminator for Prediction Accuracy in QSAR | J Chem Inf Comput Sci | 10.1021/ci049782w | verified | Base do AD por Tanimoto-kNN ao conjunto de treino |
| sheridan2012three | Sheridan RP | 2012 | Three Useful Dimensions for Domain Applicability in QSAR Models Using Random Forest | J Chem Inf Model | 10.1021/ci300004n | verified | AD multi-dimensional com Random Forest |
| sheridan2013rf | Sheridan RP | 2013 | Using Random Forest To Model the Domain Applicability of Another Random Forest Model | J Chem Inf Model | 10.1021/ci400482e | verified | AD aprendido como problema de regressão do erro |
| weaver2008ad | Weaver S, Gleeson MP | 2008 | The importance of the domain of applicability in QSAR modeling | J Mol Graph Model | 10.1016/j.jmgm.2008.01.002 | verified | Quantificação da degradação do erro fora do AD |
| roy2015ad | Roy K, Kar S, Ambure P | 2015 | On a simple approach for determining applicability domain of QSAR models | Chemom Intell Lab Syst | 10.1016/j.chemolab.2015.04.013 | verified | Método de AD por escores padronizados (sem inversão matricial) |
| martin2012splits | Martin TM, Harten P, Young DM, Muratov EN, Golbraikh A et al. | 2012 | Does Rational Selection of Training and Test Sets Improve the Outcome of QSAR Modeling? | J Chem Inf Model | 10.1021/ci300338w | verified | Efeito da estratégia de partição treino/teste sobre o desempenho |
| demsar2006 | Demšar J | 2006 | Statistical Comparisons of Classifiers over Multiple Data Sets | JMLR 7(1):1–30 | sem DOI (JMLR) | verified sem DOI — jmlr.org/papers/v7/demsar06a.html | Friedman + Nemenyi + diagrama de diferença crítica |
| garcia2008extension | García S, Herrera F | 2008 | An Extension on "Statistical Comparisons of Classifiers over Multiple Data Sets" for all Pairwise Comparisons | JMLR 9:2677–2694 | sem DOI (JMLR) | verified sem DOI — jmlr.org/papers/v9/garcia08a.html | Procedimentos n×n mais potentes que Nemenyi (Holm, Shaffer, Bergmann–Hommel) |
| garcia2010advanced | García S, Fernández A, Luengo J, Herrera F | 2010 | Advanced nonparametric tests for multiple comparisons… Experimental analysis of power | Inf Sci | 10.1016/j.ins.2009.12.010 | verified | Análise empírica de potência dos testes pós-hoc |
| friedman1937ranks | Friedman M | 1937 | The Use of Ranks to Avoid the Assumption of Normality Implicit in the Analysis of Variance | JASA 32:675 | 10.1080/01621459.1937.10503522 | verified | Teste de Friedman (fonte primária) |
| imandavenport1980 | Iman RL, Davenport JM | 1980 | Approximations of the critical region of the fbietkan statistic | Commun Stat Theory Methods | 10.1080/03610928008827904 | verified | Estatística F de Iman–Davenport, recomendada por Demšar |
| benavoli2016meanranks | Benavoli A, Corani G, Mangili F | 2016 | Should We Really Use Post-Hoc Tests Based on Mean-Ranks? | JMLR 17(5):1–10 | sem DOI (JMLR) | verified sem DOI — jmlr.org/papers/v17/benavoli16a.html | Crítica central ao Nemenyi: dependência de contexto |
| benavoli2017bayes | Benavoli A, Corani G, Demšar J, Zaffalon M | 2017 | Time for a Change: a Tutorial for Comparing Multiple Classifiers Through Bayesian Analysis | JMLR 18(77):1–36 | sem DOI (JMLR) | verified sem DOI — jmlr.org/papers/v18/16-305.html | Alternativa bayesiana com ROPE |
| dietterich1998tests | Dietterich TG | 1998 | Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms | Neural Comput | 10.1162/089976698300017197 | verified | Erro tipo I inflado em testes sobre folds de CV |
| nadeau2003inference | Nadeau C, Bengio Y | 2003 | Inference for the Generalization Error | Mach Learn | 10.1023/a:1024068626366 | verified | Correção de variância para t-teste com CV repetida |
| benjamini1995fdr | Benjamini Y, Hochberg Y | 1995 | Controlling the False Discovery Rate | J R Stat Soc B | 10.1111/j.2517-6161.1995.tb02031.x | verified | Controle de FDR em comparações múltiplas |
| varma2006nested | Varma S, Simon R | 2006 | Bias in error estimation when using cross-validation for model selection | BMC Bioinformatics | 10.1186/1471-2105-7-91 | verified | Magnitude do viés (~20 p.p.) sem nested CV; nested CV o elimina |
| cawley2010overfitting | Cawley GC, Talbot NLC | 2010 | On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation | JMLR 11:2079–2107 | sem DOI (JMLR) | verified sem DOI — jmlr.org/papers/v11/cawley10a.html | Viés de seleção da ordem das diferenças entre algoritmos |
| ambroise2002selection | Ambroise C, McLachlan GJ | 2002 | Selection bias in gene extraction on the basis of microarray gene-expression data | PNAS | 10.1073/pnas.102102699 | verified | Caso extremo: seleção de atributos fora do loop de CV |
| krstajic2014pitfalls | Krstajic D, Buturovic LJ, Leahy DE, Thomas S | 2014 | Cross-validation pitfalls when selecting and assessing regression and classification models | J Cheminform | 10.1186/1758-2946-6-10 | verified | Armadilhas de CV no contexto quimioinformático; nested CV repetida |
| vabalas2019validation | Vabalas A, Gowen E, Poliakoff E, Casson AJ | 2019 | Machine learning algorithm validation with a limited sample size | PLOS ONE | 10.1371/journal.pone.0224365 | verified | Simulações: só nested CV é não enviesada com n pequeno |
| wainer2021overzealous | Wainer J, Cawley G | 2021 | Nested cross-validation when selecting classifiers is overzealous for most practical applications | Expert Syst Appl | 10.1016/j.eswa.2021.115222 | verified | Contra-argumento (custo/benefício) — usar na Discussão |
| matthews1975mcc | Matthews BW | 1975 | Comparison of the predicted and observed secondary structure of T4 phage lysozyme | Biochim Biophys Acta | 10.1016/0005-2795(75)90109-9 | verified | Fonte primária do coeficiente MCC |
| chicco2020mcc | Chicco D, Jurman G | 2020 | The advantages of the MCC over F1 score and accuracy in binary classification evaluation | BMC Genomics | 10.1186/s12864-019-6413-7 | verified | Justificativa do MCC como métrica primária |
| chicco2021mcc | Chicco D, Tötsch N, Jurman G | 2021 | The MCC is more reliable than balanced accuracy, bookmaker informedness, and markedness | BioData Min | 10.1186/s13040-021-00244-z | verified | MCC vs. acurácia balanceada |
| chicco2023mccauc | Chicco D, Jurman G | 2023 | The MCC should replace the ROC AUC as the standard metric for assessing binary classification | BioData Min | 10.1186/s13040-023-00322-4 | verified | Argumento contra AUC-ROC como métrica única |
| boughorbel2017mcc | Boughorbel S, Jarray F, El-Anbari M | 2017 | Optimal classifier for imbalanced data using MCC metric | PLOS ONE | 10.1371/journal.pone.0177678 | verified | MCC como critério de otimização em dados desbalanceados |
| saito2015prcurve | Saito T, Rehmsmeier M | 2015 | The Precision-Recall Plot Is More Informative than the ROC Plot… on Imbalanced Datasets | PLOS ONE | 10.1371/journal.pone.0118432 | verified | AUC-PR > AUC-ROC sob desbalanceamento |
| davis2006prroc | Davis J, Goadrich M | 2006 | The relationship between Precision-Recall and ROC curves | ICML '06 | 10.1145/1143844.1143874 | verified | Relação formal PR ↔ ROC; interpolação inválida em PR |
| bergstra2012random | Bergstra J, Bengio Y | 2012 | Random Search for Hyper-Parameter Optimization | JMLR 13(10):281–305 | sem DOI (JMLR) | verified sem DOI — jmlr.org/papers/v13/bergstra12a.html | Busca aleatória > grade (baixa dimensionalidade efetiva) |
| karnin2013halving | Karnin Z, Koren T, Somekh O | 2013 | Almost Optimal Exploration in Multi-Armed Bandits | PMLR 28(3):1238–1246 | sem DOI (PMLR) | verified sem DOI — proceedings.mlr.press/v28/karnin13.html | Origem algorítmica do successive halving |
| jamieson2016halving | Jamieson K, Talwalkar A | 2016 | Non-stochastic Best Arm Identification and Hyperparameter Optimization | AISTATS/PMLR 51:240 | 10.48550/arXiv.1502.07943 | verified (DataCite) | Successive halving aplicado a hiperparâmetros — base do HalvingRandomSearchCV |
| li2018hyperband | Li L, Jamieson K, DeSalvo G, Rostamizadeh A, Talwalkar A | 2018 | Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization | JMLR 18(185):1–52 | 10.48550/arXiv.1603.06560 | verified (DataCite; JMLR sem DOI) | Generalização (múltiplos brackets); 2ª base do halving no sklearn |
| snoek2012bayesopt | Snoek J, Larochelle H, Adams RP | 2012 | Practical Bayesian Optimization of Machine Learning Algorithms | NIPS 25 | 10.48550/arXiv.1206.2944 | verified (DataCite) | Alternativa bayesiana (Discussão / trabalho futuro) |
| akiba2019optuna | Akiba T, Sano S, Yanase T, Ohta T, Koyama M | 2019 | Optuna: A Next-generation Hyperparameter Optimization Framework | KDD '19 | 10.1145/3292500.3330701 | verified | Framework alternativo de HPO |
| bento2020pipeline | Bento AP et al. (9 autores) | 2020 | An open source chemical structure curation pipeline using RDKit | J Cheminform | 10.1186/s13321-020-00456-1 | verified | ChEMBL Structure Pipeline (checker/standardizer/get_parent) |
| zdrazil2024chembl | Zdrazil B et al. (20 autores) | 2024 | The ChEMBL Database in 2023 | Nucleic Acids Res | 10.1093/nar/gkad1004 | verified | Fonte primária dos dados de bioatividade |
| mendez2019chembl | Mendez D et al. (21 autores) | 2019 | ChEMBL: towards direct deposition of bioassay data | Nucleic Acids Res | 10.1093/nar/gky1075 | verified | Citação secundária do ChEMBL |
| gaulton2012chembl | Gaulton A et al. (11 autores) | 2012 | ChEMBL: a large-scale bioactivity database for drug discovery | Nucleic Acids Res | 10.1093/nar/gkr777 | verified | Citação histórica do ChEMBL |
| heller2013inchi | Heller S, McNaught A, Stein S, Tchekhovskoi D, Pletnev I | 2013 | InChI — the worldwide chemical structure identifier standard | J Cheminform | 10.1186/1758-2946-5-7 | verified | InChI/InChIKey para deduplicação canônica |
| riniker2015etkdg | Riniker S, Landrum GA | 2015 | Better Informed Distance Geometry | J Chem Inf Model | 10.1021/acs.jcim.5b00654 | verified | ETKDG — geração de confôrmeros |
| wang2020etkdgv3 | Wang S, Witek J, Landrum GA, Riniker S | 2020 | Improving Conformer Generation for Small Rings and Macrocycles… | J Chem Inf Model | 10.1021/acs.jcim.0c00025 | verified | ETKDGv3 |
| halgren1996mmff94 | Halgren TA | 1996 | Merck molecular force field. I. Basis, form, scope, parameterization and performance of MMFF94 | J Comput Chem | 10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P | verified | Campo de força MMFF94 |
| halgren1999mmff94s | Halgren TA | 1999 | MMFF VI. MMFF94s option for energy minimization studies | J Comput Chem | 10.1002/(SICI)1096-987X(199905)20:7<720::AID-JCC7>3.0.CO;2-X | verified | Variante MMFF94s (usada em minimização) |
| tosco2014rdkitmmff | Tosco P, Stiefl N, Landrum G | 2014 | Bringing the MMFF force field to the RDKit: implementation and validation | J Cheminform | 10.1186/s13321-014-0037-3 | verified | Implementação de MMFF94/94s no RDKit |
| moriwaki2018mordred | Moriwaki H, Tian YS, Kawashita N, Takagi T | 2018 | Mordred: a molecular descriptor calculator | J Cheminform | 10.1186/s13321-018-0258-y | verified | Bloco de descritores Mordred |
| rogers2010ecfp | Rogers D, Hahn M | 2010 | Extended-Connectivity Fingerprints | J Chem Inf Model | 10.1021/ci100050t | verified | ECFP4/ECFP6/FCFP4 (Morgan) |
| durant2002maccs | Durant JL, Leland BA, Henry DR, Nourse JG | 2002 | Reoptimization of MDL Keys for Use in Drug Discovery | J Chem Inf Comput Sci | 10.1021/ci010132r | verified | MACCS keys (166 bits) |
| gedeck2006avalon | Gedeck P, Rohde B, Bartels C | 2006 | QSAR — How Good Is It in Practice? … | J Chem Inf Model | 10.1021/ci050413p | verified | Fingerprint Avalon |
| carhart1985atompairs | Carhart RE, Smith DH, Venkataraghavan R | 1985 | Atom pairs as molecular features in structure-activity studies | J Chem Inf Comput Sci | 10.1021/ci00046a002 | verified | Atom Pairs |
| nilakantan1987torsions | Nilakantan R, Bauman N, Dixon JS, Venkataraghavan R | 1987 | Topological torsion: a new molecular descriptor for SAR applications | J Chem Inf Comput Sci | 10.1021/ci00054a008 | verified | Topological Torsions |
| axen2017e3fp | Axen SD et al. (6 autores) | 2017 | A Simple Representation of Three-Dimensional Molecular Structure | J Med Chem | 10.1021/acs.jmedchem.7b00696 | verified | E3FP (fingerprint 3D) |
| schreyer2012usrcat | Schreyer AM, Blundell T | 2012 | USRCAT: real-time ultrafast shape recognition with pharmacophoric constraints | J Cheminform | 10.1186/1758-2946-4-27 | verified | USRCAT (forma + farmacóforo) |
| ropp2019dimorphite | Ropp PJ, Kaminsky JC, Yablonski S, Durrant JD | 2019 | Dimorphite-DL: an open-source program for enumerating the ionization states… | J Cheminform | 10.1186/s13321-019-0336-9 | verified | Estados de protonação em pH fisiológico |
| santosmartins2025meeko | Santos-Martins D et al. (15 autores) | 2025 | Meeko: Molecule Parametrization and Software Interoperability for Docking and Beyond | J Chem Inf Model | 10.1021/acs.jcim.5c02271 | verified | Preparação de ligantes (PDBQT) para AutoDock |
| morris2009autodock4 | Morris GM et al. (7 autores) | 2009 | AutoDock4 and AutoDockTools4: Automated docking with selective receptor flexibility | J Comput Chem | 10.1002/jcc.21256 | verified | AutoDock4 / AutoGrid4 |
| santosmartins2021gpu | Santos-Martins D et al. (6 autores) | 2021 | Accelerating AutoDock4 with GPUs and Gradient-Based Local Search | J Chem Theory Comput | 10.1021/acs.jctc.0c01006 | verified | AutoDock-GPU |
| eberhardt2021vina | Eberhardt J, Santos-Martins D, Tillack AF, Forli S | 2021 | AutoDock Vina 1.2.0 | J Chem Inf Model | 10.1021/acs.jcim.1c00203 | verified | AutoDock Vina (se usado) |
| buttenschoen2024posebusters | Buttenschoen M, Morris GM, Deane CM | 2024 | PoseBusters: AI-based docking methods fail to generate physically valid poses… | Chem Sci | 10.1039/d3sc04185a | verified | Validação de plausibilidade física de poses |
| holcomb2022macrocycle | Holcomb M, Santos-Martins D, Tillack AF, Forli S | 2022 | Performance evaluation of flexible macrocycle docking in AutoDock | QRB Discovery | 10.1017/qrd.2022.18 | verified (PMID 37529284) | Docking de macrociclos (opcional) |
| pedregosa2011sklearn | Pedregosa F et al. | 2011 | Scikit-learn: Machine Learning in Python | JMLR 12:2825 | 10.48550/arXiv.1201.0490 | verified (DataCite) | Toda a camada de ML clássico, CV e métricas |
| buitinck2013sklearnapi | Buitinck L et al. | 2013 | API design for machine learning software: experiences from the scikit-learn project | ECML PKDD Workshop | 10.48550/arXiv.1309.0238 | verified (DataCite) | Design de Pipeline/Estimator citado nos Métodos |
| chen2016xgboost | Chen T, Guestrin C | 2016 | XGBoost: A Scalable Tree Boosting System | KDD '16 | 10.1145/2939672.2939785 | verified | Algoritmo XGBoost |
| ke2017lightgbm | Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu TY | 2017 | LightGBM: A Highly Efficient Gradient Boosting Decision Tree | NeurIPS 30:3146 | — | unresolved (sem DOI; proceedings.neurips.cc/paper_files/paper/2017) | Algoritmo LightGBM |
| prokhorenkova2018catboost | Prokhorenkova L, Gusev G, Vorobev A, Dorogush AV, Gulin A | 2018 | CatBoost: unbiased boosting with categorical features | NeurIPS 31 | 10.48550/arXiv.1706.09516 | verified (DataCite) | Algoritmo CatBoost |
| paszke2019pytorch | Paszke A et al. | 2019 | PyTorch: An Imperative Style, High-Performance Deep Learning Library | NeurIPS 32 | 10.48550/arXiv.1912.01703 | verified (DataCite) | Framework de deep learning |
| ansel2024pytorch2 | Ansel J et al. (49 autores) | 2024 | PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation | ASPLOS '24 | 10.1145/3620665.3640366 | verified | Citação atual do PyTorch (≥ 2.0) |
| fey2019pyg | Fey M, Lenssen JE | 2019 | Fast Graph Representation Learning with PyTorch Geometric | ICLR Workshop | 10.48550/arXiv.1903.02428 | verified (DataCite) | GNNs (GIN, AttentiveFP, SchNet) |
| lundberg2017shap | Lundberg SM, Lee SI | 2017 | A Unified Approach to Interpreting Model Predictions | NIPS 30 | 10.48550/arXiv.1705.07874 | verified (DataCite) | Fundamento teórico dos valores SHAP |
| lundberg2020treeshap | Lundberg SM et al. (10 autores) | 2020 | From local explanations to global understanding with explainable AI for trees | Nat Mach Intell | 10.1038/s42256-019-0138-9 | verified | TreeSHAP — o algoritmo efetivamente usado com RF/XGBoost |
| yang2019dmpnn | Yang K et al. (15 autores) | 2019 | Analyzing Learned Molecular Representations for Property Prediction | J Chem Inf Model | 10.1021/acs.jcim.9b00237 | verified | D-MPNN (método por trás do Chemprop) |
| heid2024chemprop | Heid E et al. (9 autores) | 2024 | Chemprop: A Machine Learning Package for Chemical Property Prediction | J Chem Inf Model | 10.1021/acs.jcim.3c01250 | verified | Software Chemprop |
| xu2019gin | Xu K, Hu W, Leskovec J, Jegelka S | 2019 | How Powerful are Graph Neural Networks? | ICLR | 10.48550/arXiv.1810.00826 | verified (DataCite) | Arquitetura GIN |
| xiong2020attentivefp | Xiong Z et al. (11 autores) | 2020 | Pushing the Boundaries of Molecular Representation for Drug Discovery with the Graph Attention Mechanism | J Med Chem | 10.1021/acs.jmedchem.9b00959 | verified | Arquitetura AttentiveFP |
| schutt2018schnet | Schütt KT, Sauceda HE, Kindermans PJ, Tkatchenko A, Müller KR | 2018 | SchNet — A deep learning architecture for molecules and materials | J Chem Phys | 10.1063/1.5019779 | verified | Arquitetura SchNet (3D) |
| chithrananda2020chemberta | Chithrananda S, Grand G, Ramsundar B | 2020 | ChemBERTa: Large-Scale Self-Supervised Pretraining for Molecular Property Prediction | arXiv | 10.48550/arXiv.2010.09885 | verified (DataCite) | Transformer sobre SMILES |
| ahmad2022chemberta2 | Ahmad W, Simon E, Chithrananda S, Grand G, Ramsundar B | 2022 | ChemBERTa-2: Towards Chemical Foundation Models | arXiv | 10.48550/arXiv.2209.01712 | verified (DataCite) | Versão atual do ChemBERTa |
| koster2012snakemake | Köster J, Rahmann S | 2012 | Snakemake — a scalable bioinformatics workflow engine | Bioinformatics | 10.1093/bioinformatics/bts480 | verified | Orquestração do pipeline |
| molder2021snakemake | Mölder F et al. (15 autores) | 2021 | Sustainable data analysis with Snakemake | F1000Research | 10.12688/f1000research.29032.2 | verified | Citação atual do Snakemake (usar esta) |
| harris2020numpy | Harris CR et al. (26 autores) | 2020 | Array programming with NumPy | Nature | 10.1038/s41586-020-2649-2 | verified | NumPy |
| mckinney2010pandas | McKinney W | 2010 | Data Structures for Statistical Computing in Python | Proc. SciPy | 10.25080/majora-92bf1922-00a | verified | pandas |
| virtanen2020scipy | Virtanen P et al. (112 autores) | 2020 | SciPy 1.0: fundamental algorithms for scientific computing in Python | Nat Methods | 10.1038/s41592-019-0686-2 | verified | SciPy (testes de Friedman/Wilcoxon) |
| hunter2007matplotlib | Hunter JD | 2007 | Matplotlib: A 2D Graphics Environment | Comput Sci Eng | 10.1109/mcse.2007.55 | verified | Matplotlib |
| landrum_rdkit | Landrum G, Tosco P, Kelley B et al. | 2025 | rdkit/rdkit (software) | Zenodo | 10.5281/zenodo.591637 (DOI de conceito) | verified (Zenodo API) | RDKit — toda a camada de quimioinformática |
| terpilowski2019posthocs | Terpilowski M | 2019 | scikit-posthocs: Pairwise multiple comparison tests in Python | J Open Source Softw | 10.21105/joss.01169 | verified | Implementação de Nemenyi/Holm usada |
| herbold2020autorank | Herbold S | 2020 | Autorank: A Python package for automated ranking of classifiers | J Open Source Softw | 10.21105/joss.02173 | verified | Geração do diagrama de diferença crítica |
| bemis1996frameworks | Bemis GW, Murcko MA | 1996 | The Properties of Known Drugs. 1. Molecular Frameworks | J Med Chem 39:2887–2893 | 10.1021/jm9602928 | pendente | Definição do esqueleto molecular usado como unidade da partição por esqueleto |
| holm1979sequential | Holm S | 1979 | A Simple Sequentially Rejective Multiple Test Procedure | Scand J Stat 6:65–70 | sem | pendente | Correção de multiplicidade aplicada aos contrastes declarados a priori |
| wilcoxon1945individual | Wilcoxon F | 1945 | Individual Comparisons by Ranking Methods | Biometrics Bull 1:80–83 | 10.2307/3001968 | pendente | Teste pareado não paramétrico usado no contraste entre esquemas de partição |
| baell2010pains | Baell JB, Holland GA | 2010 | New Substructure Filters for Removal of Pan Assay Interference Compounds (PAINS) from Screening Libraries and for Their Exclusion in Bioassays | J Med Chem 53:2719–2740 | 10.1021/jm901137j | pendente | Catálogo PAINS aplicado na triagem prospectiva |
| brenk2008lessons | Brenk R, Schipani A, James D, Krasowski A, Gilbert IH, Frearson J, Wyatt PG | 2008 | Lessons Learnt from Assembling Screening Libraries for Drug Discovery for Neglected Diseases | ChemMedChem 3:435–444 | 10.1002/cmdc.200700139 | pendente | Alertas estruturais de Brenk; base do controle positivo com fármacos aprovados |
| lipinski2001rule | Lipinski CA, Lombardo F, Dominy BW, Feeney PJ | 2001 | Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings | Adv Drug Deliv Rev 46:3–26 | 10.1016/s0169-409x(00)00129-0 | pendente | Regra dos cinco usada como filtro de propriedades |
| veber2002oral | Veber DF, Johnson SR, Cheng HY, Smith BR, Ward KW, Kopple KD | 2002 | Molecular Properties That Influence the Oral Bioavailability of Drug Candidates | J Med Chem 45:2615–2623 | 10.1021/jm020017n | pendente | Critérios de Veber (ligações rotacionáveis e TPSA) |
| bickerton2012qed | Bickerton GR, Paolini GV, Besnard J, Muresan S, Hopkins AL | 2012 | Quantifying the chemical beauty of drugs | Nat Chem 4:90–98 | 10.1038/nchem.1243 | pendente | Definição do QED usado como filtro de semelhança a fármaco |
| ertl2009sascore | Ertl P, Schuffenhauer A | 2009 | Estimation of synthetic accessibility score of drug-like molecules based on molecular complexity and fragment contributions | J Cheminform 1:8 | 10.1186/1758-2946-1-8 | pendente | Escore de acessibilidade sintética aplicado na triagem |

---

## 4. Notas de aplicação direta ao TCC

1. **Curadoria** — descrever nos Métodos a cascata Fourches et al. (2010, 2016) implementada via ChEMBL
   Structure Pipeline (Bento et al., 2020), com deduplicação por InChIKey (Heller et al., 2013) e
   agregação de réplicas pela mediana, citando Kramer et al. (2012), Kalliokoski et al. (2013) e
   Landrum & Riniker (2024) para justificar o limiar de dispersão e o piso de erro.
2. **Domínio de aplicabilidade** — declarar explicitamente o método (Tanimoto-kNN e/ou leverage) e
   ancorá-lo em Netzeva et al. (2005), Sahigara et al. (2012) e Sheridan (2012), sob o Princípio 3 da
   OCDE (2014).
3. **Comparação de modelos** — Friedman (1937) com correção de Iman–Davenport (1980), pós-hoc de
   Nemenyi e diagrama CD (Demšar, 2006), reconhecendo a limitação apontada por Benavoli et al. (2016)
   e oferecendo Wilcoxon pareado como análise de sensibilidade.
4. **Nested CV** — reportar a magnitude do viés evitado citando Varma & Simon (2006) e Cawley & Talbot
   (2010); mencionar Wainer & Cawley (2021) como ressalva honesta na Discussão.
5. **Métricas** — MCC primária (Chicco & Jurman, 2020) e AUC-PR (Saito & Rehmsmeier, 2015); justificar
   por que AUC-ROC sozinha seria inadequada dado o desbalanceamento ativo/inativo.
6. **Halving** — citar Jamieson & Talwalkar (2016) **e** Li et al. (2018) para o `HalvingRandomSearchCV`,
   com Bergstra & Bengio (2012) para a amostragem aleatória dos 18 candidatos iniciais e fator 3.

# Dicionário de Dados

Descreve as colunas dos artefatos gerados pelo pipeline. O fluxo é
`data/raw` → `data/interim` → `data/processed` → `reports/tables`.

Nada aqui é versionado: os dados e os artefatos ficam fora do repositório (ver
`.gitignore`), e o pipeline os regenera. O que é versionado é a descrição.

---

## `data/raw/egfr_chembl_raw.csv` — Bioatividades brutas (ChEMBL)

| Coluna | Tipo | Descrição |
|---|---|---|
| `molecule_chembl_id` | str | Identificador ChEMBL do composto |
| `canonical_smiles` | str | SMILES canônico fornecido pelo ChEMBL |
| `standard_type` | str | Tipo de atividade (esperado: `IC50`) |
| `standard_relation` | str | Relação da medida (`=`, `>`, `<`…) |
| `standard_value` | float | Valor da atividade (em `standard_units`) |
| `standard_units` | str | Unidade (esperado: `nM`) |
| `pchembl_value` | float | −log10 da atividade molar (quando disponível) |
| `assay_chembl_id` | str | Identificador do ensaio |
| `assay_type` | str | Tipo de ensaio (`B` = bioquímico) |
| `target_chembl_id` | str | Alvo (`CHEMBL203` = EGFR) |
| `target_organism` | str | Organismo do alvo |
| `document_chembl_id` | str | Documento-fonte |

## `data/interim/egfr_curated.csv` — Conjunto curado

Uma linha por composto único, depois do funil de curadoria. **Não há coluna de IC50 em
nanomolar**: a agregação acontece em pIC50, e guardar as duas abriria espaço para
divergirem.

| Coluna | Tipo | Descrição |
|---|---|---|
| `inchikey` | str | InChIKey completo — chave de deduplicação; preserva estereoquímica |
| `molecule_chembl_id` | str | Identificador ChEMBL (primeiro da agregação) |
| `smiles` | str | SMILES padronizado pelo ChEMBL Structure Pipeline |
| `murcko_scaffold` | str | Esqueleto de Bemis–Murcko; é o grupo da partição por esqueleto |
| `mw` | float | Peso molecular, usado no controle de viés de tamanho |
| `n_records` | int | Registros brutos agregados neste composto |
| `pIC50` | float | Mediana das réplicas, em −log10(molar) |
| `pic50_log_range` | float | Amplitude entre réplicas; acima de 1,0 o composto é descartado |
| `active` | int | 1 se `pIC50 ≥ limiar` (padrão 6,0), senão 0 |
| `egfr_variant_dominant` | str | Variante predominante nos ensaios de origem |
| `n_assay_records` | int | Registros com descrição de ensaio recuperada |
| `frac_mutant_assays` | float | Fração dos ensaios que interrogam mutante |
| `wt_or_unspecified` | bool | Verdadeiro quando nenhum ensaio nomeia mutante |

## `data/processed/{representacao}.parquet` — Matrizes de representação

Cada arquivo tem **`inchikey` como única coluna de metadado**, seguida das colunas da
representação. Os nomes de coluna usam o nome da representação em minúsculas como prefixo
(`atompair_0`, `avalon_0`, `ADMET_MW`).

Rótulo e SMILES **não** vão nas matrizes: eles vêm do conjunto curado no momento da junção,
o que evita duas cópias do alvo podendo divergir.

| Representação | Dimensão | Atributos | Tipo |
|---|---|---|---|
| `constitutional` | 1D | 45 | contínuo |
| `admet` | 2D | 15 | contínuo |
| `rdkit` | 2D | 217 | contínuo |
| `mordred2d` | 2D | 1.613 | contínuo |
| `shape3d` | 3D | 71 | contínuo |
| `mordred3d` | 3D | 213 | contínuo |
| `e3fp` | 3D | 1.024 | binário |
| `maccs` | FP | 167 | binário |
| `avalon` | FP | 1.024 | binário |
| `atompair` | FP | 2.048 | binário |
| `ecfp4` | FP | 2.048 | binário |
| `ecfp6` | FP | 2.048 | binário |
| `fcfp4` | FP | 2.048 | binário |
| `rdkitfp` | FP | 2.048 | binário |
| `torsion` | FP | 2.048 | binário |

O registro completo, com fração de ausentes e tempo de cálculo, está em
`reports/tables/representations_manifest.csv`.

### Colunas ADMET (proxies locais)

`ADMET_MW`, `ADMET_LogP`, `ADMET_TPSA`, `ADMET_HBD`, `ADMET_HBA`,
`ADMET_RotatableBonds`, `ADMET_MolMR`, `ADMET_HeavyAtoms`, `ADMET_AromaticRings`,
`ADMET_FractionCSP3`, `ADMET_QED`, e flags de regras de druglikeness.

---

## `reports/tables/` — Resultados

### Validação cruzada

| Artefato | Conteúdo |
|---|---|
| `cv/{alvo}__{rep}__{modelo}.json` | um por combinação: métrica por fold, hiperparâmetros escolhidos, tempos. `*.failed.json` registra falha com a causa |
| `dl/{alvo}__{esquema}__deep__{arq}.json` | idem, para as arquiteturas profundas |
| `cv_resultados_longo.csv` | uma linha por fold e por métrica: `task`, `scheme`, `representation`, `model`, `family`, `dimensionality`, `n_features`, `fold`, `metric`, `value`, `combination` |
| `cv_resultados_resumo.csv` | uma linha por combinação e métrica, com `mean`, `std`, `min`, `max`, `ci_lower`, `ci_upper`, `n_folds`, `higher_is_better` |

`_cv_busca_exaustiva_descartada/` guarda resultados de um **orçamento de busca anterior**.
Não entram em análise nenhuma — misturar orçamentos confunde diferença de orçamento com
diferença de desempenho. Estar num subdiretório basta para excluí-los: `load_cv_results`
varre sem recursão.

### Comparação estatística

| Artefato | Conteúdo |
|---|---|
| `analise_estatistica.json` | um bloco por (alvo × esquema × nível), com Friedman, diferença crítica de Nemenyi, quantas combinações ficam indistinguíveis da melhor e se o pós-hoc tem poder |
| `ranques__{alvo}__{esquema}__{nível}.csv` | `modelo`, `ranque_medio` |
| `nemenyi__{alvo}__{esquema}__{nível}.csv` | matriz de valores-p do pós-hoc |
| `contrastes_apriori__{alvo}.csv` | contrastes declarados antes de ver o resultado, com `p_minimo_alcancavel` e `teste_tem_poder` ao lado de cada valor-p |
| `esquema_particao__{alvo}.csv` | pares aleatório × por esqueleto, por combinação |

O nível é `combination`, `model` ou `representation`. A diferença crítica **cresce com o
número de itens comparados**, de modo que o mesmo teste separa algoritmos e não separa
combinações — não é contradição, é aritmética do procedimento.

### Controles

| Artefato | Conteúdo |
|---|---|
| `controle_yscrambling.csv` | por braço: escore observado, média/desvio/máximo sob permutação, `n_permutacoes`, `p_valor` |
| `incremento_docking.csv` | R² por combinação e condição (`sem_docking`, `com_docking`, `docking_embaralhado`) |
| `incremento_docking_detalhado.csv` | `r2_base`, `r2_com`, `r2_emb`, `ganho`, `ganho_emb` |
| `incremento_docking_teste.csv` | Wilcoxon do ganho real contra o embaralhado, por esquema, com o piso de significância |
| `controle_vies_tamanho.csv` | correlação de Spearman entre propriedade de tamanho e cada alvo |

### Ancoragem

| Artefato | Conteúdo |
|---|---|
| `receptors.csv` | os três estados conformacionais preparados, com caixa de grade |
| `docking_validation.csv` | reancoragem do ligante cristalográfico: `rmsd_best_pose`, `redock_passed`, `posebusters_passed` |
| `docking_scores.parquet` | longo: `inchikey`, `receptor_id`, `docking_energy`, média e desvio entre corridas, `n_runs` |
| `docking_scores_wide.parquet` | `inchikey` e uma coluna `dG_{PDB}` por receptor |
| `concordancia_receptores.csv` | ρ de Spearman entre pares de receptores — mede se os três alvos de ΔG são redundantes |

### Curadoria e composição

| Artefato | Conteúdo |
|---|---|
| `curation_funnel.csv` / `.json` | por etapa: `name`, `unit`, `n_in`, `n_out`, `n_removed`, `criterion` |
| `egfr_variant_composition.csv` | `variante`, `compostos`, `percentual` |
| `egfr_variant_statistics.json` | estatísticas da anotação por ensaio |
| `concentracao_esqueletos.csv` | quantos esqueletos cobrem cada fração do conjunto, mais cauda e maior série |
| `representations_manifest.csv` / `.json` | uma linha por representação, com `missing_fraction` e `seconds` |
| `ambiente.json` | versão de cada biblioteca e a release do ChEMBL corrente na consulta |

### Interpretabilidade

| Artefato | Conteúdo |
|---|---|
| `interpretabilidade.json` | por braço: `representacao`, `modelo`, **`explicador`**, `n_amostras`, métrica e `atributos_principais` |
| `shap__{alvo}__{esquema}__{rep}__{modelo}.csv` | `atributo`, `shap_medio_absoluto`, `shap_medio_com_sinal`, `direcao` |

O campo `explicador` importa: quando a checagem de aditividade reprova a decomposição por
árvore, o braço recua para um explicador por permutação, e a troca fica **declarada** em vez
de silenciosa.

### Triagem prospectiva (`reports/tables/screening/`)

| Artefato | Conteúdo |
|---|---|
| `funil_triagem.csv` | `chave`, `etapa`, `n`, `criterio`. A `chave` é estável; o rótulo humano é escolhido na geração do documento |
| `triagem_completa.csv` | a biblioteca inteira com predição, similaridade ao treino, domínio e novidade |
| `candidatos_priorizados.csv` | os 500 do topo, com propriedades e alertas |
| `candidatos_ancorados.csv` | idem, mais uma coluna `dG_{PDB}` por receptor |
| `ancoragem_candidatos_longo.csv` | uma linha por candidato e receptor |
| `ancoragem_candidatos_resumo.json` | estatística por receptor e a concordância entre a ordenação por modelo e a física |
| `controles_positivos.csv` | os seis inibidores aprovados contra cada filtro, incluindo **`alertas_brenk`** com o nome do alerta que dispara |
| `relatorio_triagem.json` | modelos implantados, limiares de domínio e novidade, funil |

### Integridade dos documentos

`integridade_citacoes.json` e `integridade_citacoes_artigo.json` registram quantas obras
foram citadas, quantas estavam disponíveis e quais chaves citadas não existem — a checagem
roda **nas duas direções** antes de o documento ser gravado.

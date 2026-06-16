# Metodologia e Plano de Desenvolvimento

**Projeto:** Modelos Supervisionados Aplicados à Descoberta de Novas Moléculas Bioativas
contra EGFR — Modelos QSAR e Propriedades Moleculares
**Autor:** Aryel José Alves Bezerra · **Orientador:** Edilson José Rodrigues
**Curso:** MBA em Data Science & Analytics (USP/Esalq)

Este documento detalha a metodologia computacional do TCC e o plano de execução alinhado
ao cronograma de 7 meses da proposta. Ele serve como ponte entre o texto científico
(seção *Material e Métodos*) e a implementação em `src/`, `workflow/` e `notebooks/`.

---

## 1. Caracterização da pesquisa

Pesquisa **experimental aplicada**, de caráter **quantitativo e computacional**, sob a
abordagem **Ligand-Based Drug Design (LBDD)**. Utiliza dados **secundários** públicos
(ChEMBL); não envolve sujeitos humanos/animais nem coleta primária, dispensando submissão
ao Comitê de Ética em Pesquisa.

O delineamento compara empiricamente o efeito de cinco famílias de **representação
molecular** sobre o desempenho de seis **algoritmos de aprendizado supervisionado**, em
duas **tarefas** (classificação e regressão), totalizando ~40–60 modelos.

### Perguntas de pesquisa

1. Qual representação molecular maximiza o poder preditivo em cada tarefa?
2. Qual algoritmo é mais robusto para cada combinação representação × tarefa?
3. Quais descritores são mais relevantes para a bioatividade sobre EGFR (via SHAP)?

---

## 2. Arquitetura da solução

A lógica reutilizável vive no pacote **`egfr_qsar`** (`src/`). O **Snakemake** (`workflow/`)
orquestra as etapas batch reprodutíveis; os **notebooks** (`notebooks/`) documentam a
análise interativa consumindo o mesmo pacote — garantindo **paridade** entre análise e
pipeline. Toda parametrização vem de `config/config.yaml`.

```
config.yaml
    │
    ▼
egfr_qsar  ──consumido por──►  workflow/ (Snakemake)   →  artefatos em data/, models/, reports/
    │                          notebooks/ (Jupyter)     →  documentação + figuras
    ▼
data.chembl_client → curation.standardize → descriptors.* → modeling.* → interpretability.shap
```

### Decisões de projeto e *trade-offs*

| Decisão | Escolha | Justificativa / *trade-off* |
|---|---|---|
| Gerenciador de ambiente | **Conda** (primário), pip (fallback) | RDKit/Mordred são estáveis via conda-forge; pip pode quebrar por wheels. |
| Orquestração | **Snakemake** + notebooks | Reprodutibilidade, paralelismo e isolamento por regra; notebooks para narrativa. |
| ADMET | **Proxies locais (RDKit)** + slot manual pkCSM/SwissADME | Mantém o pipeline 100% offline e reprodutível; pkCSM/SwissADME não têm API estável. |
| Validação | **Nested CV 5×5** | Estimativa quase não-enviesada; custo computacional maior (mitigado por paralelismo). |
| Persistência de descritores | **Parquet** | Colunar, compacto, tipado; ideal para matrizes largas (Mordred ~1800 col.). |

---

## 3. Pipeline metodológico (etapa a etapa)

### 3.1 Aquisição de dados (ChEMBL)
- **Módulo:** `egfr_qsar.data.chembl_client` · **Notebook:** `01` · **Regra:** `fetch_chembl`
- Alvo `CHEMBL203` (EGFR, *Homo sapiens*); `IC50` em `nM`; ensaio bioquímico (`B`);
  relação `=`. Saída bruta em `data/raw/`.

### 3.2 Curadoria e padronização molecular
- **Módulo:** `egfr_qsar.curation.standardize` · **Notebook:** `02` · **Regra:** `curate`
- Padronização de SMILES, remoção de sais/inorgânicos, neutralização, filtro de MW
  (100–900 Da), deduplicação por **InChIKey** (mediana de IC50), `pIC50 = -log10(IC50[M])`,
  rótulo binário (`pIC50 ≥ 6.0` ⇒ ativo).

### 3.3 Descritores e representações
- **Módulo:** `egfr_qsar.descriptors` · **Notebook:** `04` · **Regra:** `compute_descriptors`
- ECFP4 (2048 bits), MACCS (167), RDKit (~200), Mordred (~1800), ADMET (~20).
- Limpeza dos contínuos: >30% NaN removidos, imputação por mediana, variância zero e
  |r| > 0.95 eliminados. Fingerprints binários não são limpos.

### 3.4 Modelagem supervisionada
- **Módulo:** `egfr_qsar.modeling` · **Notebooks:** `05`/`06` · **Regra:** `train_model`
- Split estratificado 80/20; **nested CV** (5 externos × 5 internos) com `GridSearchCV`.
- **Classificação:** RF, XGBoost, SVM, KNN, Naive Bayes.
- **Regressão:** RF, XGBoost, SVR, Ridge, Lasso.
- `random_state=42` em todos os estimadores estocásticos.

### 3.5 Avaliação e comparação estatística
- **Módulo:** `egfr_qsar.modeling.metrics` / `compare` · **Notebook:** `07` · **Regra:** `compare_models`
- Classificação: AUC-ROC, F1 ponderado, **MCC**, acurácia balanceada.
- Regressão: R², RMSE, MAE.
- Comparação pareada por **Wilcoxon** + **Bonferroni** (α = 0.05) sobre escores por fold.

### 3.6 Interpretabilidade (SHAP)
- **Módulo:** `egfr_qsar.interpretability.shap_analysis` · **Notebook:** `08` · **Regra:** `shap_analysis`
- TreeExplainer (RF/XGBoost) e KernelExplainer (SVM/KNN). Ranking de descritores e
  *summary plots* para hipóteses farmacológicas.

---

## 4. Reprodutibilidade

- Semente global `42` (`egfr_qsar.utils.seeds.set_global_seed`).
- Configuração centralizada; sem valores mágicos no código.
- Ambientes conda isolados por regra (`workflow/envs/`).
- Nested CV evita vazamento; resultados versionados (JSON/CSV) em `reports/`.
- Código sob controle de versão (Git); dados grandes fora do repo (Zenodo/DVC sugeridos).

---

## 5. Cronograma de execução (7 meses)

Mapeamento direto entre as atividades da proposta e os artefatos deste repositório.

| Mês | Atividade (proposta) | Artefatos / entregáveis |
|----|----------------------|--------------------------|
| **M1** | Revisão bibliográfica e definição do escopo | `docs/references.bib`, refinamento de `config.yaml` |
| **M1–M2** | Coleta e curadoria de dados (ChEMBL) | Notebooks `01`–`02`, `data/raw`, `data/interim` |
| **M2** | Pré-processamento e padronização molecular | `egfr_qsar.curation`, funil de curadoria (EDA `03`) |
| **M2–M3** | Cálculo de descritores e fingerprints | Notebook `04`, `data/processed/*.parquet` |
| **M3–M4** | Treinamento/ajuste — classificação | Notebook `05`, `models/classification/` |
| **M4–M5** | Treinamento/ajuste — regressão | Notebook `06`, `models/regression/` |
| **M5** | Análise comparativa dos modelos | Notebook `07`, `reports/tables/model_comparison.csv` |
| **M5–M6** | Interpretabilidade (SHAP) e descritores | Notebook `08`, `reports/figures/shap_*` |
| **M6–M7** | Redação do TCC | `reports/`, figuras e tabelas finais |
| **M7** | Revisão e entrega final | Repositório consolidado e arquivado |

---

## 6. Resultados esperados

1. Conjunto curado de ~5.000–15.000 inibidores de EGFR com múltiplas representações.
2. Modelos de classificação e regressão com desempenho robusto em teste externo.
3. Identificação da representação mais preditiva por tarefa.
4. Ranking comparativo de algoritmos (mapa de referência).
5. Descritores mais relevantes (SHAP) e hipóteses farmacológicas de SAR.
6. Pipeline reprodutível, documentado e público, reaproveitável para outros alvos.

---

## 7. Ameaças à validade e mitigações

- **Desbalanceamento de classes** → uso de MCC e acurácia balanceada; estratificação.
- **Vazamento de informação** → nested CV; limpeza de descritores dentro de pipelines.
- **Heterogeneidade de ensaios** → filtro estrito (IC50/nM/ensaio bioquímico/relação `=`).
- **Redundância de descritores** → remoção por correlação e variância.
- **Reprodutibilidade** → sementes fixas, ambientes versionados, config central.

---

## 8. Limitações

- ADMET por proxies locais (não substitui validação experimental/QSPR dedicado).
- QSAR é preditivo dentro do **domínio de aplicabilidade** do conjunto de treino.
- Modelos têm finalidade de pesquisa; não constituem recomendação clínica.

---

## 9. Status de Execução — Resultados Parciais (2026-06-15)

### Dados e curadoria
- **Coleta bruta:** 18.363 registros de IC50 (CHEMBL203, *Homo sapiens*)
- **Curados:** ~10.000–18.000 compostos únicos (deduplicação por InChIKey, dependente da versão do raw)
- **Classe:** 74–80% ativos (pIC50 ≥ 6.0), 20–26% inativos
- **pIC50 range:** [1.56, 17.30] — cobertura ampla de potências

### Representações moleculares
| Representação | Tipo | Dimensionalidade (pré-limpeza) | Pós-limpeza |
|---|---|---|---|
| ECFP4 | Fingerprint binária | 2048 bits | 2048 (não limpo) |
| MACCS | Fingerprint binária | 167 bits | 167 (não limpo) |
| RDKit | Descritores contínuos | ~200 | ~200 |
| Mordred | Descritores contínuos 2D/3D | 1613 | 625 (após variância, correlação) |
| ADMET | Proxies contínuos | ~20 | ~20 |

### Figuras exploratórias
- `reports/figures/pic50_distribution.png` — histograma de potências (pIC50)
- `reports/figures/class_balance.png` — proporção ativo/inativo

### Modelagem (em progresso)
Prioridades executadas (nested CV 5×5, 5 × 5 folds):
- Classificação: `ECFP4 × Random Forest`, `ECFP4 × SVM`
- Regressão: `ECFP4 × Random Forest`, `ECFP4 × Ridge`

Próximas combinações: 50 totais (5 representações × 6 algoritmos × 2 tarefas).

### Artefatos
- Raw: `data/raw/egfr_chembl_raw.csv` (18.363 linhas)
- Curado: `data/interim/egfr_curated.csv` (descritores calculados)
- Processado: `data/processed/{ecfp4,maccs,rdkit,mordred,admet}.parquet`
- Modelos: `models/{classification,regression}/{rep}__{model}.joblib` (pós-CV)
- Tabelas: `reports/tables/{task}__{rep}__{model}_cv.json` (métricas de CV)

### Próximas etapas
1. Conclusão do nested CV para as 50 combinações
2. Análise comparativa estatística (Wilcoxon + Bonferroni)
3. Interpretabilidade via SHAP
4. Consolidação do documento de resultados (docx)
5. Atualização de documentação e commit final

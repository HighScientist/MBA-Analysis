# Modelos Supervisionados Aplicados à Descoberta de Novas Moléculas Bioativas contra EGFR

### Modelos QSAR e Propriedades Moleculares

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/RDKit-2024.03-orange.svg)](https://www.rdkit.org/)
[![Snakemake](https://img.shields.io/badge/snakemake-%E2%89%A58.0-brightgreen.svg)](https://snakemake.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> Trabalho de Conclusão de Curso — **MBA em Data Science & Analytics (USP/Esalq)**
> Autor: **Aryel José Alves Bezerra** · Orientador: **Edilson José Rodrigues**

---

## Resumo

Este repositório implementa um pipeline computacional reprodutível de **Ligand-Based Drug
Design (LBDD)** para a construção, treinamento e comparação sistemática de modelos **QSAR**
(*Quantitative Structure–Activity Relationship*) baseados em aprendizado de máquina
supervisionado, voltados à predição da bioatividade de inibidores do **receptor do fator de
crescimento epidérmico (EGFR)** — alvo oncogênico central no câncer de pulmão de não
pequenas células (NSCLC).

O estudo avalia **empiricamente** o impacto de cinco famílias de representação molecular
(ECFP4, MACCS Keys, descritores RDKit, descritores Mordred e proxies ADMET) sobre o
desempenho preditivo de seis algoritmos de ML, em duas tarefas: **classificação**
(ativo/inativo por limiar de pIC50) e **regressão** (predição contínua de pIC50).

## Objetivo

Construir, treinar e comparar modelos QSAR supervisionados para predição da atividade
biológica de inibidores de EGFR, avaliando sistematicamente o impacto do **tipo de
representação molecular** (fingerprints vs. descritores físico-químicos/ADMET) sobre o
desempenho preditivo em classificação e regressão.

## Perguntas de pesquisa

1. Qual representação molecular maximiza o poder preditivo em cada tarefa (classificação / regressão)?
2. Qual algoritmo de ML é mais robusto para cada combinação representação × tarefa?
3. Quais descritores moleculares são os mais relevantes para a bioatividade sobre EGFR (via SHAP)?

---

## Status da Execução

| Etapa | Status | Detalhes |
|-------|--------|----------|
| Aquisição (ChEMBL) | ✅ Completo | 18.363 registros brutos (IC50, CHEMBL203, Homo sapiens) |
| Curadoria molecular | ✅ Completo | 1.985 compostos únicos — dedup InChIKey, MW [100, 900], pIC50 [1,56, 17,30] |
| Descritores (5 repr.) | ✅ Completo | ECFP4 (2048 bits), MACCS (167 bits), RDKit (~200), Mordred (625), ADMET (~20) |
| Modelagem (parcial) | 🔄 Andamento | ECFP4 × RF e XGBoost (clf) concluídos; restante em execução |
| Comparação estatística | ⏳ Pendente | Wilcoxon + Bonferroni (pós-modelagem completa) |
| Figuras EDA | ✅ Completo | pIC50 distribution, class balance — 74,6% ativos / 25,4% inativos |
| Notebooks 01–08 | 🔄 Andamento | 01–04 executados; 05–08 em andamento |
| Interpretabilidade SHAP | ⏳ Pendente | Aguarda modelagem completa |
| Documento de resultados | 🔄 Andamento | Resultados preliminares em `reports/` |

---

## Visão geral do pipeline

```
ChEMBL (CHEMBL203)                                                  reports/
   │  IC50 / Homo sapiens / ensaio bioquímico                       ├── figures/
   ▼                                                                └── tables/
[1] Aquisição  ──►  [2] Curadoria  ──►  [3] Descritores  ──►  [4] Modelagem  ──►  [5] Interpretação
  data/raw          data/interim       data/processed         models/             SHAP
                    (RDKit standardize) (ECFP4, MACCS,         (nested CV 5×5,      (TreeExplainer /
                     pIC50, dedup)       RDKit, Mordred,        RF/XGB/SVM/KNN/      KernelExplainer)
                                         ADMET)                 NB/Ridge/Lasso)
```

Cada etapa é orquestrada pelo **Snakemake** (reprodutibilidade, paralelismo, ambientes
isolados por regra) e analisada/documentada em **notebooks Jupyter** numerados.

---

## Estrutura do repositório

```
egfr-qsar-tcc/
├── config/                  # Configuração central (config.yaml)
├── workflow/                # Pipeline Snakemake (Snakefile + rules + envs)
├── src/egfr_qsar/           # Pacote Python instalável (lógica reutilizável)
│   ├── data/                #   cliente ChEMBL
│   ├── curation/            #   padronização molecular (RDKit)
│   ├── descriptors/         #   fingerprints, físico-químicos, ADMET
│   ├── modeling/            #   splits, modelos, nested CV, métricas
│   ├── interpretability/    #   SHAP
│   ├── viz/                 #   funções de plotagem
│   └── utils/               #   IO, config, logging, seeds
├── notebooks/               # Análises documentadas (01–08)
├── data/                    # raw / interim / processed / external (não versionado)
├── models/                  # Modelos serializados (não versionado)
├── reports/                 # Figuras e tabelas geradas
├── scripts/                 # Scripts CLI auxiliares
├── tests/                   # Testes unitários (pytest)
├── docs/                    # Metodologia, dicionário de dados, referências
├── project/                 # Proposta do TCC e documentos do curso
├── environment.yml          # Ambiente conda (recomendado)
├── requirements.txt         # Fallback via pip
├── pyproject.toml           # Build, lint, type-check, testes
├── Makefile                 # Atalhos de desenvolvimento
├── CLAUDE.md / AGENTS.md     # Guias para assistentes de IA
└── README.md
```

---

## Instalação

### Opção recomendada — Conda

```bash
git clone <URL-do-repositorio>
cd egfr-qsar-tcc
conda env create -f environment.yml
conda activate egfr-qsar
pip install -e .          # instala o pacote egfr_qsar em modo editável
```

### Alternativa — venv + pip

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

> **Nota:** RDKit e Mordred são mais estáveis via `conda-forge`. O caminho pip é um
> fallback e pode exigir ajustes de plataforma.

---

## Como executar

### Via Snakemake (pipeline completo, reprodutível)

```bash
# Pipeline de ponta a ponta
snakemake --use-conda --cores all

# Ou etapas individuais
make data          # coleta ChEMBL
make curate        # curadoria molecular
make descriptors   # cálculo de descritores
make model         # treino + avaliação
make interpret     # SHAP
```

Visualizar o grafo de dependências (DAG):

```bash
snakemake --dag | dot -Tsvg > reports/figures/dag.svg
```

### Via notebooks (exploração e documentação)

```bash
make notebooks     # inicia JupyterLab
```

Os notebooks são numerados e devem ser executados em ordem. Eles consomem a mesma lógica
do pacote `egfr_qsar`, garantindo paridade entre a análise interativa e o pipeline batch.

| # | Notebook | Conteúdo |
|---|----------|----------|
| 01 | `01_data_acquisition_chembl.ipynb`        | Aquisição de bioatividades do ChEMBL |
| 02 | `02_data_curation_standardization.ipynb`  | Curadoria, padronização e pIC50 |
| 03 | `03_exploratory_data_analysis.ipynb`      | EDA, espaço químico, balanceamento |
| 04 | `04_molecular_descriptors_fingerprints.ipynb` | ECFP4, MACCS, RDKit, Mordred, ADMET |
| 05 | `05_classification_modeling.ipynb`        | Modelos de classificação + nested CV |
| 06 | `06_regression_modeling.ipynb`            | Modelos de regressão + nested CV |
| 07 | `07_model_comparison_statistics.ipynb`    | Comparação estatística (Wilcoxon/Bonferroni) |
| 08 | `08_shap_interpretability.ipynb`          | Interpretabilidade SHAP e hipóteses |

---

## Reprodutibilidade

- **Semente fixa** (`seed: 42`) propagada a NumPy, scikit-learn e XGBoost.
- **Configuração centralizada** em `config/config.yaml` (sem valores mágicos no código).
- **Ambientes isolados** por regra Snakemake (`workflow/envs/`).
- **Nested cross-validation** (5 folds externos × 5 internos) evita vazamento de informação.
- **Versionamento de dados**: a estrutura de `data/` é preservada; dados grandes ficam
  fora do Git (use Zenodo/DVC para arquivamento).

---

## Stack tecnológico

`Python` · `RDKit` · `Mordred` · `scikit-learn` · `XGBoost` · `SHAP` · `Snakemake` ·
`Conda` · `pandas` · `matplotlib`/`seaborn` · `ChEMBL web resource client`

## Inspiração metodológica

A organização didática dos notebooks inspira-se no [TeachOpenCADD](https://github.com/volkamerlab/teachopencadd)
(Volkamer Lab), adaptada ao rigor de um TCC e ao escopo específico de QSAR para EGFR.

## Aviso

Trabalho de natureza **computacional e secundária** (dados públicos do ChEMBL). Não
envolve experimentos com seres humanos ou animais, dispensando submissão a Comitê de Ética.
Os modelos têm finalidade de pesquisa e **não constituem recomendação clínica**.

## Licença

Distribuído sob a licença [MIT](LICENSE).

## Como citar

```bibtex
@mastersthesis{bezerra2026egfrqsar,
  author = {Bezerra, Aryel Jos{\'e} Alves},
  title  = {Modelos Supervisionados Aplicados {\`a} Descoberta de Novas Mol{\'e}culas
            Bioativas contra EGFR: Modelos QSAR e Propriedades Moleculares},
  school = {MBA em Data Science \& Analytics, USP/Esalq},
  year   = {2026}
}
```

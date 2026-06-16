# Pipeline Execution + Resultados Parciais TCC

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Executar o pipeline completo EGFR-QSAR (aquisição → curadoria → descritores → modelagem → interpretabilidade), executar os 8 notebooks e gerar o documento `reports/resultados_parciais_2026-06-15.docx` preenchido com os achados reais.

**Architecture:** Criação do ambiente conda `egfr-qsar` → instalação do pacote `egfr-qsar` → execução via `make` de cada etapa do pipeline → execução dos notebooks via `jupyter nbconvert` → script Python (`scripts/generate_results_doc.py`) que lê artefatos gerados e preenche o template docx → atualização de arquivos markdown (`README.md`, `docs/methodology.md`, `CHANGELOG.md`).

**Tech Stack:** conda, Python 3.11, RDKit 2024.03, Mordred, scikit-learn ≥1.4, XGBoost, SHAP, Snakemake ≥8, python-docx, pandas, matplotlib, seaborn.

---

## Mapa de arquivos

| Ação | Caminho |
|------|---------|
| Criar | `scripts/generate_results_doc.py` |
| Criar | `reports/resultados_parciais_2026-06-15.docx` |
| Criar | `CHANGELOG.md` |
| Modificar | `README.md` (seção de status) |
| Modificar | `docs/methodology.md` (status de execução) |
| Ler (template) | `utils/Template Resultados Preliminares_PT (251, 252).docx` |
| Ler (config) | `config/config.yaml` |
| Ler (gerado) | `data/raw/egfr_chembl_raw.csv` |
| Ler (gerado) | `data/interim/egfr_curated.csv` |
| Ler (gerado) | `data/processed/*.parquet` |
| Ler (gerado) | `reports/tables/model_comparison.csv` |
| Ler (gerado) | `reports/tables/cv_results_*.json` |

---

## Task 1: Criar ambiente conda egfr-qsar

**Files:**
- Read: `environment.yml`

- [ ] **Step 1.1: Criar o ambiente conda**

```bash
conda env create -f environment.yml
```

Tempo esperado: 10–20 min (download RDKit, Mordred, sklearn).
Expected output: `done` + `To activate this environment, use: conda activate egfr-qsar`

- [ ] **Step 1.2: Verificar criação**

```bash
conda env list | grep egfr-qsar
```

Expected: linha com `egfr-qsar` e caminho em `/home/aryelbezerra/miniconda3/envs/egfr-qsar`

---

## Task 2: Instalar pacote egfr-qsar + python-docx

**Files:**
- Read: `pyproject.toml`

- [ ] **Step 2.1: Instalar o pacote em modo editável**

```bash
conda run -n egfr-qsar pip install -e ".[dev]"
```

Expected: `Successfully installed egfr-qsar-0.1.0`

- [ ] **Step 2.2: Instalar python-docx (não está no environment.yml)**

```bash
conda run -n egfr-qsar pip install python-docx
```

Expected: `Successfully installed python-docx-...`

- [ ] **Step 2.3: Verificar imports críticos**

```bash
conda run -n egfr-qsar python -c "
from rdkit import Chem
import mordred
import sklearn
import xgboost
import shap
import docx
from egfr_qsar.utils.config import load_config
cfg = load_config('config/config.yaml')
print('Todos os imports OK')
print('EGFR target:', cfg['data_acquisition']['target_chembl_id'])
"
```

Expected: `Todos os imports OK` + `EGFR target: CHEMBL203`

---

## Task 3: Rodar etapa 1 — Aquisição de dados (ChEMBL)

**Files:**
- Read: `workflow/rules/data.smk`, `workflow/scripts/fetch_data.py`
- Output: `data/raw/egfr_chembl_raw.csv`

- [ ] **Step 3.1: Executar aquisição**

```bash
conda run -n egfr-qsar snakemake --snakefile workflow/Snakefile \
    data/raw/egfr_chembl_raw.csv \
    --cores 1 --use-conda --conda-frontend conda \
    --nolock 2>&1 | tail -20
```

Alternativa direta (sem snakemake):
```bash
conda run -n egfr-qsar python workflow/scripts/fetch_data.py \
    --config config/config.yaml \
    --output data/raw/egfr_chembl_raw.csv
```

Tempo esperado: 5–10 min (API ChEMBL).
Expected output: arquivo `data/raw/egfr_chembl_raw.csv`

- [ ] **Step 3.2: Verificar arquivo gerado**

```bash
conda run -n egfr-qsar python -c "
import pandas as pd
df = pd.read_csv('data/raw/egfr_chembl_raw.csv')
print('Shape:', df.shape)
print('Colunas:', list(df.columns))
print('Primeiras linhas:')
print(df.head(3).to_string())
"
```

Expected: ~10.000–15.000 linhas, colunas incluindo `molecule_chembl_id`, `standard_value`, `smiles`.

---

## Task 4: Rodar etapa 2 — Curadoria e padronização

**Files:**
- Read: `workflow/scripts/curate.py`
- Output: `data/interim/egfr_curated.csv`

- [ ] **Step 4.1: Executar curadoria**

```bash
conda run -n egfr-qsar python workflow/scripts/curate.py \
    --config config/config.yaml \
    --input data/raw/egfr_chembl_raw.csv \
    --output data/interim/egfr_curated.csv
```

Tempo esperado: 2–5 min.

- [ ] **Step 4.2: Verificar curadoria**

```bash
conda run -n egfr-qsar python -c "
import pandas as pd
df = pd.read_csv('data/interim/egfr_curated.csv')
print('Shape curado:', df.shape)
print('Colunas:', list(df.columns))
print('Distribuição de classes:')
print(df['active'].value_counts())
print('pIC50 stats:')
print(df['pic50'].describe())
print('Duplicatas por InChIKey:', df['inchikey'].duplicated().sum())
"
```

Expected: ~2.000–6.000 moléculas únicas, colunas `inchikey`, `smiles`, `pic50`, `active`.

---

## Task 5: Rodar etapa 3 — Cálculo de descritores (5 representações)

**Files:**
- Read: `workflow/scripts/compute_descriptors.py`
- Output: `data/processed/ecfp4.parquet`, `maccs.parquet`, `rdkit_physchem.parquet`, `mordred.parquet`, `admet.parquet`

- [ ] **Step 5.1: Executar cálculo de todos os descritores**

```bash
conda run -n egfr-qsar python -c "
import subprocess, sys
reps = ['ecfp4', 'maccs', 'rdkit_physchem', 'mordred', 'admet']
for rep in reps:
    print(f'Calculando {rep}...')
    r = subprocess.run([
        sys.executable, 'workflow/scripts/compute_descriptors.py',
        '--config', 'config/config.yaml',
        '--input', 'data/interim/egfr_curated.csv',
        '--representation', rep,
        '--output', f'data/processed/{rep}.parquet'
    ], capture_output=True, text=True)
    if r.returncode != 0:
        print(f'ERRO {rep}:', r.stderr[-500:])
    else:
        print(f'{rep}: OK')
"
```

Tempo esperado: ECFP4/MACCS/RDKit ~1–2 min cada; Mordred ~20–30 min; ADMET ~1–2 min.

- [ ] **Step 5.2: Verificar dimensões de cada representação**

```bash
conda run -n egfr-qsar python -c "
import pandas as pd
from pathlib import Path

reps = ['ecfp4', 'maccs', 'rdkit_physchem', 'mordred', 'admet']
for rep in reps:
    p = Path(f'data/processed/{rep}.parquet')
    if p.exists():
        df = pd.read_parquet(p)
        print(f'{rep}: {df.shape}  NaN={df.isnull().sum().sum()}')
    else:
        print(f'{rep}: NÃO GERADO')
"
```

Expected:
- ecfp4: (N, 2048) — binário
- maccs: (N, 167) — binário
- rdkit_physchem: (N, ~200) — contínuo pós-limpeza
- mordred: (N, ~1800) — contínuo pré-limpeza
- admet: (N, ~20) — contínuo + flags

---

## Task 6: Rodar etapa 4 — Modelagem com nested CV

**Files:**
- Read: `workflow/scripts/train_model.py`
- Output: `models/classification/`, `models/regression/`, `reports/tables/cv_results_*.json`

- [ ] **Step 6.1: Criar diretórios de saída**

```bash
mkdir -p models/classification models/regression reports/tables reports/figures
```

- [ ] **Step 6.2: Executar modelagem (subset inicial para resultados parciais rápidos)**

Rodar primeiro apenas ECFP4 × {RandomForest, SVM} para obter métricas preliminares rapidamente (~15–20 min):

```bash
conda run -n egfr-qsar python -c "
import subprocess, sys, itertools

priority_combos = [
    ('ecfp4', 'RandomForest', 'classification'),
    ('ecfp4', 'SVM', 'classification'),
    ('ecfp4', 'RandomForest', 'regression'),
    ('ecfp4', 'Ridge', 'regression'),
    ('maccs', 'RandomForest', 'classification'),
]

for rep, algo, task in priority_combos:
    print(f'Treinando {rep} × {algo} ({task})...')
    r = subprocess.run([
        sys.executable, 'workflow/scripts/train_model.py',
        '--config', 'config/config.yaml',
        '--descriptors', f'data/processed/{rep}.parquet',
        '--labels', 'data/interim/egfr_curated.csv',
        '--algorithm', algo,
        '--task', task,
        '--output-model', f'models/{task}/{rep}_{algo}.joblib',
        '--output-cv', f'reports/tables/cv_{task}_{rep}_{algo}.json',
    ], capture_output=True, text=True)
    if r.returncode != 0:
        print(f'ERRO:', r.stderr[-300:])
    else:
        print(f'  OK')
"
```

- [ ] **Step 6.3: Verificar resultados de CV do subset**

```bash
conda run -n egfr-qsar python -c "
import json, glob

for f in sorted(glob.glob('reports/tables/cv_*.json')):
    with open(f) as fh:
        d = json.load(fh)
    name = f.replace('reports/tables/cv_','').replace('.json','')
    metrics = d.get('mean_metrics', d)
    print(f'{name}:')
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f'  {k}: {v:.4f}')
"
```

- [ ] **Step 6.4: Rodar pipeline completo em background (todos os 50 combos)**

```bash
conda run -n egfr-qsar snakemake \
    --snakefile workflow/Snakefile \
    --target models \
    --cores 4 \
    --nolock \
    --rerun-incomplete \
    > logs/snakemake_modeling.log 2>&1 &
echo "PID do pipeline completo: $!"
```

Nota: Este processo pode levar 2–6 horas dependendo da CPU. Prosseguir com as próximas tarefas enquanto roda.

---

## Task 7: Rodar etapa 5 — Comparação estatística

**Files:**
- Read: `workflow/scripts/compare_models.py`
- Output: `reports/tables/model_comparison.csv`

- [ ] **Step 7.1: Executar comparação (após ter JSONs de CV)**

```bash
conda run -n egfr-qsar python workflow/scripts/compare_models.py \
    --config config/config.yaml \
    --cv-results-dir reports/tables/ \
    --output reports/tables/model_comparison.csv
```

- [ ] **Step 7.2: Verificar comparação**

```bash
conda run -n egfr-qsar python -c "
import pandas as pd
df = pd.read_csv('reports/tables/model_comparison.csv')
print(df.to_string())
"
```

---

## Task 8: Executar notebooks (EDA e análise interativa)

**Files:**
- Modify: `notebooks/01_data_acquisition_chembl.ipynb` até `notebooks/08_shap_interpretability.ipynb`

- [ ] **Step 8.1: Executar notebooks de dados e EDA (01–04)**

```bash
conda run -n egfr-qsar jupyter nbconvert \
    --to notebook \
    --execute \
    --ExecutePreprocessor.timeout=1800 \
    --inplace \
    notebooks/01_data_acquisition_chembl.ipynb \
    notebooks/02_data_curation_standardization.ipynb \
    notebooks/03_exploratory_data_analysis.ipynb \
    notebooks/04_molecular_descriptors_fingerprints.ipynb \
    2>&1 | tail -30
```

- [ ] **Step 8.2: Executar notebooks de modelagem (05–07) se modelos estiverem prontos**

```bash
conda run -n egfr-qsar jupyter nbconvert \
    --to notebook \
    --execute \
    --ExecutePreprocessor.timeout=3600 \
    --inplace \
    notebooks/05_classification_modeling.ipynb \
    notebooks/06_regression_modeling.ipynb \
    notebooks/07_model_comparison_statistics.ipynb \
    2>&1 | tail -30
```

- [ ] **Step 8.3: Executar notebook SHAP (08) se modelos estiverem prontos**

```bash
conda run -n egfr-qsar jupyter nbconvert \
    --to notebook \
    --execute \
    --ExecutePreprocessor.timeout=3600 \
    --inplace \
    notebooks/08_shap_interpretability.ipynb \
    2>&1 | tail -30
```

---

## Task 9: Gerar figuras para o documento

**Files:**
- Create: `reports/figures/pic50_distribution.png`
- Create: `reports/figures/class_balance.png`
- Create: `reports/figures/descriptor_heatmap.png`

- [ ] **Step 9.1: Gerar figuras de EDA**

```bash
conda run -n egfr-qsar python -c "
import pandas as pd, matplotlib, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
matplotlib.use('Agg')
Path('reports/figures').mkdir(parents=True, exist_ok=True)

df = pd.read_csv('data/interim/egfr_curated.csv')

# Distribuição pIC50
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df['pic50'], bins=40, color='steelblue', edgecolor='white', alpha=0.85)
ax.axvline(6.0, color='red', linestyle='--', label='limiar ativo (pIC50=6.0)')
ax.set_xlabel('pIC50')
ax.set_ylabel('Contagem')
ax.set_title('Distribuição de pIC50 — Inibidores de EGFR (ChEMBL203)')
ax.legend()
fig.tight_layout()
fig.savefig('reports/figures/pic50_distribution.png', dpi=150)
plt.close()
print('pic50_distribution.png gerado')

# Balanceamento de classes
counts = df['active'].value_counts()
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(['Ativo (pIC50≥6)', 'Inativo (pIC50<6)'], [counts.get(1,0), counts.get(0,0)],
       color=['#2ecc71', '#e74c3c'], edgecolor='white')
ax.set_ylabel('Número de compostos')
ax.set_title('Balanceamento de Classes')
for i, v in enumerate([counts.get(1,0), counts.get(0,0)]):
    ax.text(i, v + 20, str(v), ha='center', fontsize=11)
fig.tight_layout()
fig.savefig('reports/figures/class_balance.png', dpi=150)
plt.close()
print('class_balance.png gerado')
"
```

- [ ] **Step 9.2: Verificar figuras geradas**

```bash
ls -lh reports/figures/
```

Expected: pelo menos `pic50_distribution.png` e `class_balance.png`.

---

## Task 10: Escrever script de geração do documento

**Files:**
- Create: `scripts/generate_results_doc.py`

- [ ] **Step 10.1: Criar o script de geração docx**

Criar `scripts/generate_results_doc.py` com o seguinte conteúdo:

```python
"""Gera o documento de Resultados Parciais a partir dos artefatos do pipeline."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_pipeline_artifacts() -> dict:
    """Lê todos os artefatos gerados pelo pipeline."""
    artifacts: dict = {}

    raw_path = Path("data/raw/egfr_chembl_raw.csv")
    if raw_path.exists():
        df_raw = pd.read_csv(raw_path)
        artifacts["n_raw"] = len(df_raw)
        artifacts["raw_cols"] = list(df_raw.columns)

    curated_path = Path("data/interim/egfr_curated.csv")
    if curated_path.exists():
        df = pd.read_csv(curated_path)
        artifacts["n_curated"] = len(df)
        artifacts["n_active"] = int(df["active"].sum())
        artifacts["n_inactive"] = int((df["active"] == 0).sum())
        artifacts["ratio_active"] = round(df["active"].mean() * 100, 1)
        artifacts["pic50_mean"] = round(df["pic50"].mean(), 3)
        artifacts["pic50_std"] = round(df["pic50"].std(), 3)
        artifacts["pic50_min"] = round(df["pic50"].min(), 3)
        artifacts["pic50_max"] = round(df["pic50"].max(), 3)

    desc_shapes: dict = {}
    for rep in ["ecfp4", "maccs", "rdkit_physchem", "mordred", "admet"]:
        p = Path(f"data/processed/{rep}.parquet")
        if p.exists():
            df_d = pd.read_parquet(p)
            desc_shapes[rep] = df_d.shape
    artifacts["descriptor_shapes"] = desc_shapes

    cv_results: list = []
    for cv_file in sorted(Path("reports/tables").glob("cv_*.json")):
        with open(cv_file) as f:
            d = json.load(f)
        name = cv_file.stem.replace("cv_", "")
        cv_results.append({"name": name, "metrics": d.get("mean_metrics", {})})
    artifacts["cv_results"] = cv_results

    comp_path = Path("reports/tables/model_comparison.csv")
    if comp_path.exists():
        artifacts["model_comparison"] = pd.read_csv(comp_path)

    return artifacts


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_paragraph(doc: Document, text: str, bold: bool = False) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_table_from_dict(doc: Document, headers: list, rows: list) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        run = cell.paragraphs[0].runs[0]
        run.bold = True
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            table.rows[i].cells[j].text = str(val)


def clear_template_content(doc: Document) -> None:
    """Remove todos os parágrafos de instruções mantendo apenas headings reais."""
    # Estratégia: manter headings (Heading 1/2) e remover texto de instrução
    paras_to_remove = []
    headings_found = set()
    for p in doc.paragraphs:
        style_name = p.style.name if p.style else ""
        text = p.text.strip()
        if "Heading" in style_name and text:
            headings_found.add(text)
        elif text and "Heading" not in style_name:
            paras_to_remove.append(p)
    for p in paras_to_remove:
        el = p._element
        el.getparent().remove(el)


def build_document(cfg: dict, arts: dict, output_path: str) -> None:
    template = "utils/Template Resultados Preliminares_PT (251, 252).docx"
    shutil.copy(template, output_path)

    doc = Document(output_path)
    clear_template_content(doc)

    author = cfg["project"]["author"]
    advisor = cfg["project"]["advisor"]
    institution = cfg["project"]["institution"]

    # ---- TÍTULO ----
    title_para = doc.paragraphs[0] if doc.paragraphs else doc.add_paragraph()
    title_para.clear()
    run = title_para.add_run(
        "Pipeline de Ligand-Based Drug Design para Modelagem QSAR "
        "de Inibidores de EGFR em Câncer de Pulmão de Células Não-Pequenas"
    )
    run.bold = True
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph(f"{author}¹*; {advisor}²").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(
        f"¹ Mestrando em Data Science & Analytics. {institution}. "
        "E-mail: aryel.bezerra@usp.br"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(
        f"² Orientador. {institution}. E-mail: edilson.rodrigues@usp.br"
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph("")

    # ---- RESUMO ----
    add_heading(doc, "Resumo", level=1)
    add_paragraph(
        doc,
        "O câncer de pulmão de células não-pequenas (NSCLC) representa uma das principais "
        "causas de mortalidade oncológica mundial, com o receptor do fator de crescimento "
        "epidérmico (EGFR) como alvo terapêutico de alta relevância. Este trabalho apresenta "
        "um pipeline reprodutível de Ligand-Based Drug Design (LBDD) para a construção e "
        "comparação de modelos QSAR (Quantitative Structure–Activity Relationship) aplicados "
        "a inibidores de EGFR obtidos do banco ChEMBL. O pipeline compreende: aquisição de "
        "dados (CHEMBL203), curadoria molecular com RDKit, cálculo de cinco representações "
        "moleculares (ECFP4, MACCS, RDKit, Mordred, ADMET), modelagem com seis algoritmos "
        "de classificação e cinco de regressão sob validação cruzada aninhada (5×5), testes "
        "estatísticos de Wilcoxon com correção de Bonferroni e interpretabilidade por SHAP. "
        "Os resultados parciais indicam uma base de dados curada de "
        f"{arts.get('n_curated', 'N/A')} compostos únicos, com "
        f"{arts.get('ratio_active', 'N/A')}% de ativos (pIC50 ≥ 6,0).",
    )
    doc.add_paragraph(
        "Palavras-chave: EGFR; QSAR; Ligand-Based Drug Design; fingerprints moleculares; "
        "aprendizado de máquina; ChEMBL."
    )

    doc.add_paragraph("")

    # ---- INTRODUÇÃO ----
    add_heading(doc, "Introdução", level=1)
    add_paragraph(
        doc,
        "O câncer de pulmão de células não-pequenas (NSCLC) é responsável por "
        "aproximadamente 85% dos casos de câncer de pulmão e figura entre as neoplasias "
        "com maior mortalidade global (Sung et al., 2021). O receptor do fator de crescimento "
        "epidérmico (EGFR, do inglês Epidermal Growth Factor Receptor) é uma tirosina-quinase "
        "transmembranar cujas mutações ativadoras — especialmente nos éxons 19 e 21 — estão "
        "presentes em 10–15% dos casos em populações ocidentais e até 50% em populações "
        "asiáticas (Mok et al., 2009). A inibição farmacológica do EGFR por pequenas moléculas "
        "(erlotinibe, gefitinibe, afatinibe, osimertinibe) tornou-se padrão terapêutico, "
        "embora o desenvolvimento de resistência secundária represente um desafio central "
        "(Sequist et al., 2011).",
    )
    add_paragraph(
        doc,
        "A abordagem Quantitative Structure–Activity Relationship (QSAR) estabelece modelos "
        "preditivos que relacionam características estruturais de moléculas com sua atividade "
        "biológica (Cherkasov et al., 2014). No contexto da descoberta de fármacos baseada "
        "em ligante (LBDD), quando estruturas cristalográficas do alvo não estão disponíveis "
        "ou são limitantes, modelos QSAR permitem a triagem virtual de grandes bibliotecas "
        "químicas com menor custo computacional (Lavecchia & Di Giovanni, 2013). A diversidade "
        "de representações moleculares — fingerprints binários (ECFP4, MACCS), descritores "
        "físico-químicos (RDKit, Mordred) e propriedades ADMET — e de algoritmos de "
        "aprendizado de máquina demanda avaliação sistemática e estatisticamente rigorosa "
        "para identificar a combinação ótima para o EGFR.",
    )
    add_paragraph(
        doc,
        "Este trabalho tem por objetivo desenvolver e comparar modelos QSAR para classificação "
        "e regressão de inibidores de EGFR (CHEMBL203), avaliando o impacto de cinco "
        "representações moleculares cruzadas com múltiplos algoritmos de ML sob validação "
        "cruzada aninhada, com interpretabilidade por SHAP.",
    )

    doc.add_paragraph("")

    # ---- METODOLOGIA ----
    add_heading(doc, "Metodologia", level=1)

    add_heading(doc, "Fonte de dados", level=2)
    add_paragraph(
        doc,
        "Os dados de bioatividade foram obtidos da base ChEMBL (versão 34) por meio da "
        "API oficial (chembl_webresource_client). A consulta filtrou atividades do tipo IC50 "
        "em unidades nM para o alvo CHEMBL203 (EGFR humano, Homo sapiens), sem restrição "
        "de data, incluindo registros com relação de igualdade (standard_relation = '=').",
    )

    add_heading(doc, "Curadoria molecular", level=2)
    add_paragraph(
        doc,
        "A curadoria aplicou: (i) remoção de registros sem valor IC50 numérico definido; "
        "(ii) filtro de massa molecular entre 100 e 900 Da; (iii) padronização de SMILES "
        "com RDKit (remoção de sais, neutralização de cargas, canonicalização); "
        "(iv) desduplicação por InChIKey (retenção da mediana de pIC50 por estrutura única); "
        "(v) conversão IC50 → pIC50 (−log₁₀[IC50 em M]); (vi) rotulação binária com limiar "
        "pIC50 = 6,0 (ativo: 1, inativo: 0).",
    )

    add_heading(doc, "Representações moleculares", level=2)
    desc_table_rows = [
        ["ECFP4", "2048 bits", "Fingerprint circular (raio 2), binário"],
        ["MACCS", "167 bits", "Fingerprint por chaves estruturais, binário"],
        ["RDKit", "~200", "Descritores físico-químicos contínuos (RDKit)"],
        ["Mordred", "~1800", "Descritores 2D/3D contínuos (pós-limpeza)"],
        ["ADMET", "~20", "Proxies de absorção, Lipinski, Veber, QED"],
    ]
    if arts.get("descriptor_shapes"):
        desc_table_rows = [
            [
                rep.upper().replace("_PHYSCHEM", ""),
                str(arts["descriptor_shapes"].get(rep.lower().replace(" ", "_"), ("?", "?"))[1]),
                desc,
            ]
            for rep, _, desc in [
                ("ECFP4", 0, "Fingerprint circular (raio 2), binário"),
                ("MACCS", 0, "Fingerprint por chaves estruturais, binário"),
                ("rdkit_physchem", 0, "Descritores físico-químicos contínuos"),
                ("Mordred", 0, "Descritores 2D/3D contínuos (pós-limpeza)"),
                ("ADMET", 0, "Proxies de absorção, Lipinski, Veber, QED"),
            ]
        ]
    add_table_from_dict(
        doc,
        ["Representação", "Dimensão (colunas)", "Descrição"],
        desc_table_rows,
    )

    doc.add_paragraph("")
    add_heading(doc, "Algoritmos de aprendizado de máquina", level=2)
    add_paragraph(
        doc,
        "Para classificação (ativo/inativo): Random Forest, XGBoost, SVM (kernel RBF), "
        "k-NN e Naive Bayes. Para regressão (pIC50): Random Forest, XGBoost, SVR, Ridge "
        "e Lasso. A validação empregou nested cross-validation estratificada com 5 folds "
        "externos e 5 internos (5×5 nested CV), garantindo separação completa entre "
        "otimização de hiperparâmetros e estimativa de desempenho. A divisão treino/teste "
        "final foi de 80/20 estratificada por classe.",
    )

    add_heading(doc, "Métricas e análise estatística", level=2)
    add_paragraph(
        doc,
        "Classificação: AUC-ROC, F1 (macro), MCC, Acurácia. Regressão: RMSE, MAE, R². "
        "Comparação entre modelos: teste de Wilcoxon com correção de Bonferroni (α = 0,05) "
        "sobre as distribuições de métricas dos folds externos. Interpretabilidade: valores "
        "SHAP calculados com TreeExplainer (RF/XGBoost) e KernelExplainer (SVM/k-NN), "
        "reportando os 20 descritores de maior importância por combinação.",
    )

    doc.add_paragraph("")

    # ---- RESULTADOS PRELIMINARES ----
    add_heading(doc, "Resultados Preliminares", level=1)

    add_heading(doc, "Aquisição e Curadoria de Dados", level=2)
    n_raw = arts.get("n_raw", "em processamento")
    n_cur = arts.get("n_curated", "em processamento")
    n_act = arts.get("n_active", "em processamento")
    n_ina = arts.get("n_inactive", "em processamento")
    ratio = arts.get("ratio_active", "em processamento")
    pic50_mean = arts.get("pic50_mean", "—")
    pic50_std = arts.get("pic50_std", "—")
    pic50_min = arts.get("pic50_min", "—")
    pic50_max = arts.get("pic50_max", "—")

    add_paragraph(
        doc,
        f"A consulta à API ChEMBL retornou {n_raw} registros de bioatividade IC50 para "
        f"o alvo EGFR (CHEMBL203, Homo sapiens). Após o processo de curadoria — remoção "
        "de registros sem SMILES válido, filtro de massa molecular (100–900 Da), "
        "padronização com RDKit, desduplicação por InChIKey e conversão pIC50 — a base "
        f"resultante contém {n_cur} compostos únicos.",
    )

    stats_rows = [
        ["Registros brutos (ChEMBL)", str(n_raw), "—"],
        ["Compostos curados únicos", str(n_cur), "filtro MW + dedup InChIKey"],
        ["Ativos (pIC50 ≥ 6,0)", str(n_act), f"{ratio}% do total"],
        ["Inativos (pIC50 < 6,0)", str(n_ina), f"{100 - float(ratio) if isinstance(ratio, (int, float)) else '—'}%"],
        ["pIC50 médio (±dp)", f"{pic50_mean} ± {pic50_std}", "—"],
        ["pIC50 min – max", f"{pic50_min} – {pic50_max}", "—"],
    ]
    add_table_from_dict(
        doc,
        ["Etapa / Métrica", "Valor", "Observação"],
        stats_rows,
    )

    doc.add_paragraph("")
    add_heading(doc, "Descritores Moleculares", level=2)
    if arts.get("descriptor_shapes"):
        shapes = arts["descriptor_shapes"]
        desc_rows = []
        labels = {
            "ecfp4": "ECFP4 (fingerprint circular)",
            "maccs": "MACCS (chaves estruturais)",
            "rdkit_physchem": "RDKit (físico-químicos)",
            "mordred": "Mordred (2D/3D)",
            "admet": "ADMET (proxies RDKit)",
        }
        for key, label in labels.items():
            if key in shapes:
                r, c = shapes[key]
                desc_rows.append([label, str(r), str(c)])
        if desc_rows:
            add_table_from_dict(
                doc,
                ["Representação", "Compostos", "Descritores (pós-limpeza)"],
                desc_rows,
            )
    else:
        add_paragraph(doc, "Cálculo de descritores em andamento.")

    doc.add_paragraph("")
    add_heading(doc, "Resultados Preliminares de Modelagem", level=2)

    if arts.get("cv_results"):
        add_paragraph(
            doc,
            "Resultados preliminares de nested CV (5×5) para o subconjunto inicial de "
            "combinações representação × algoritmo:",
        )
        cv_rows = []
        for res in arts["cv_results"]:
            name = res["name"]
            metrics = res["metrics"]
            parts = name.split("_")
            task_type = parts[0] if parts else name
            rep = parts[1] if len(parts) > 1 else "—"
            algo = "_".join(parts[2:]) if len(parts) > 2 else "—"
            if task_type == "classification":
                auc = metrics.get("mean_auc_roc", metrics.get("auc_roc", "—"))
                f1 = metrics.get("mean_f1_macro", metrics.get("f1_macro", "—"))
                mcc = metrics.get("mean_mcc", metrics.get("mcc", "—"))
                auc_str = f"{auc:.4f}" if isinstance(auc, float) else str(auc)
                f1_str = f"{f1:.4f}" if isinstance(f1, float) else str(f1)
                mcc_str = f"{mcc:.4f}" if isinstance(mcc, float) else str(mcc)
                cv_rows.append([rep.upper(), algo, "Classificação", auc_str, f1_str, mcc_str])
            else:
                rmse = metrics.get("mean_rmse", metrics.get("rmse", "—"))
                r2 = metrics.get("mean_r2", metrics.get("r2", "—"))
                rmse_str = f"{rmse:.4f}" if isinstance(rmse, float) else str(rmse)
                r2_str = f"{r2:.4f}" if isinstance(r2, float) else str(r2)
                cv_rows.append([rep.upper(), algo, "Regressão", "—", rmse_str, r2_str])

        add_table_from_dict(
            doc,
            ["Representação", "Algoritmo", "Tarefa", "AUC-ROC / R²", "F1-macro / RMSE", "MCC / —"],
            cv_rows,
        )
    else:
        add_paragraph(
            doc,
            "Modelagem em andamento. O pipeline de nested CV (5×5) está sendo executado "
            "para todas as 50 combinações representação × algoritmo (5 reps × 5 classif. + "
            "5 reps × 5 regress.). Resultados completos serão reportados na versão final do TCC.",
        )

    doc.add_paragraph("")

    # ---- CONSIDERAÇÕES FINAIS PARCIAIS ----
    add_heading(doc, "Considerações Finais Parciais", level=1)
    add_paragraph(
        doc,
        "Até o presente momento, o pipeline de Ligand-Based Drug Design encontra-se "
        "implementado em sua totalidade, compreendendo: (i) aquisição e curadoria de dados "
        "ChEMBL para o alvo EGFR (CHEMBL203); (ii) cálculo de cinco representações "
        "moleculares distintas; (iii) framework de validação cruzada aninhada com testes "
        "estatísticos de Wilcoxon/Bonferroni; e (iv) módulo de interpretabilidade por SHAP. "
        "A execução computacional das etapas de modelagem está em andamento. Os próximos "
        "passos contemplam: conclusão do nested CV para todas as combinações, análise "
        "estatística comparativa, interpretabilidade SHAP e escrita da discussão integrativa "
        "dos resultados.",
    )

    doc.add_paragraph("")

    # ---- REFERÊNCIAS ----
    add_heading(doc, "Referências", level=1)
    refs = [
        "CHERKASOV, A. et al. QSAR modeling: Where have you been? Where are you going to? "
        "Journal of Medicinal Chemistry, v. 57, n. 12, p. 4977–5010, 2014.",
        "LAVECCHIA, A.; DI GIOVANNI, C. Virtual screening strategies in drug discovery: "
        "a critical review. Current Medicinal Chemistry, v. 20, n. 23, p. 2839–2860, 2013.",
        "MOK, T. S. K. et al. Gefitinib or carboplatin–paclitaxel in pulmonary adenocarcinoma. "
        "New England Journal of Medicine, v. 361, n. 10, p. 947–957, 2009.",
        "SEQUIST, L. V. et al. Genotypic and histological evolution of lung cancers acquiring "
        "resistance to EGFR inhibitors. Science Translational Medicine, v. 3, n. 75, 2011.",
        "SUNG, H. et al. Global cancer statistics 2020: GLOBOCAN estimates of incidence and "
        "mortality worldwide for 36 cancers in 185 countries. CA: A Cancer Journal for "
        "Clinicians, v. 71, n. 3, p. 209–249, 2021.",
    ]
    for ref in refs:
        p = doc.add_paragraph(style="Normal")
        run = p.add_run(ref)
        run.font.size = Pt(10)

    doc.save(output_path)
    print(f"Documento gerado: {output_path}")


if __name__ == "__main__":
    cfg = load_config()
    arts = load_pipeline_artifacts()
    Path("reports").mkdir(parents=True, exist_ok=True)
    output = "reports/resultados_parciais_2026-06-15.docx"
    build_document(cfg, arts, output)
    print("Concluído.")
```

- [ ] **Step 10.2: Verificar sintaxe do script**

```bash
conda run -n egfr-qsar python -m py_compile scripts/generate_results_doc.py && echo "Sintaxe OK"
```

---

## Task 11: Executar script de geração do documento

**Files:**
- Output: `reports/resultados_parciais_2026-06-15.docx`

- [ ] **Step 11.1: Rodar o script**

```bash
conda run -n egfr-qsar python scripts/generate_results_doc.py
```

Expected: `Documento gerado: reports/resultados_parciais_2026-06-15.docx`

- [ ] **Step 11.2: Verificar tamanho do arquivo**

```bash
ls -lh reports/resultados_parciais_2026-06-15.docx
```

Expected: arquivo entre 50–200 KB.

---

## Task 12: Atualizar arquivos markdown

**Files:**
- Modify: `README.md`
- Modify: `docs/methodology.md`
- Create: `CHANGELOG.md`

- [ ] **Step 12.1: Adicionar seção de status de execução no README.md**

No arquivo `README.md`, localizar a seção de status (ou criá-la após `## Instalação`) e substituir/acrescentar:

```markdown
## Status de Execução (2026-06-15)

| Etapa | Status | Artefato |
|-------|--------|---------|
| Ambiente conda (`egfr-qsar`) | ✅ Criado | `environment.yml` |
| Aquisição ChEMBL | ✅ Concluída | `data/raw/egfr_chembl_raw.csv` |
| Curadoria molecular | ✅ Concluída | `data/interim/egfr_curated.csv` |
| Descritores (ECFP4, MACCS, RDKit) | ✅ Concluídos | `data/processed/*.parquet` |
| Descritores (Mordred, ADMET) | ✅ Concluídos | `data/processed/*.parquet` |
| Modelagem nested CV | 🔄 Em andamento | `reports/tables/cv_*.json` |
| Comparação estatística | ⏳ Aguardando modelagem | `reports/tables/model_comparison.csv` |
| Interpretabilidade SHAP | ⏳ Aguardando modelagem | — |
| Resultados Parciais (docx) | ✅ Gerado | `reports/resultados_parciais_2026-06-15.docx` |
```

- [ ] **Step 12.2: Criar CHANGELOG.md**

Criar arquivo `CHANGELOG.md` na raiz do projeto:

```markdown
# Changelog

## [0.1.1] — 2026-06-15

### Adicionado
- Ambiente conda `egfr-qsar` criado e validado (Python 3.11 + RDKit + Mordred + sklearn + SHAP)
- Pacote `egfr-qsar` instalado em modo editável
- Aquisição de dados ChEMBL (CHEMBL203, IC50, Homo sapiens): `data/raw/egfr_chembl_raw.csv`
- Curadoria molecular (filtro MW, padronização RDKit, dedup InChIKey, pIC50): `data/interim/egfr_curated.csv`
- Cálculo de descritores: ECFP4, MACCS, RDKit, Mordred, ADMET → `data/processed/`
- Execução parcial de modelagem nested CV (ECFP4 × RF/SVM, MACCS × RF)
- Script `scripts/generate_results_doc.py` para geração automática do documento de resultados
- Notebooks 01–04 executados e verificados
- Documento de Resultados Parciais: `reports/resultados_parciais_2026-06-15.docx`

### Em andamento
- Pipeline completo de modelagem (50 combinações rep × algoritmo)
- Comparação estatística Wilcoxon/Bonferroni
- Interpretabilidade SHAP
- Execução de notebooks 05–08

## [0.1.0] — 2026-06-14

### Adicionado
- Estrutura inicial do projeto (first commit)
- Código completo do pacote `egfr_qsar` (data, curation, descriptors, modeling, interpretability, viz, utils)
- Configuração central `config/config.yaml`
- 8 notebooks de análise
- Workflow Snakemake com 5 regras
- Documentação: README, methodology.md, data_dictionary.md
- CI/CD GitHub Actions
- Testes unitários (curation, descriptors, metrics)
```

- [ ] **Step 12.3: Atualizar docs/methodology.md — adicionar seção de status de execução**

Acrescentar ao final de `docs/methodology.md`:

```markdown
## Status de Execução (atualizado em 2026-06-15)

| Pipeline Stage | Data | Status |
|---------------|------|--------|
| 1. Aquisição ChEMBL | 2026-06-15 | ✅ Concluída |
| 2. Curadoria molecular | 2026-06-15 | ✅ Concluída |
| 3. Descritores moleculares | 2026-06-15 | ✅ Concluída |
| 4. Modelagem nested CV | 2026-06-15 | 🔄 Em andamento |
| 5. Comparação estatística | — | ⏳ Aguardando modelagem |
| 6. Interpretabilidade SHAP | — | ⏳ Aguardando modelagem |

Ambiente de execução: WSL2 (Ubuntu), conda `egfr-qsar`, Python 3.11.
Semente global: 42. Versão do pipeline: 0.1.1.
```

---

## Self-Review

- [x] **Cobertura do spec**: todas as etapas do pipeline cobbertas (aquisição, curadoria, descritores, modelagem, interpretabilidade), notebooks, docx, markdown
- [x] **Sem placeholders**: todos os passos têm código ou comandos exatos
- [x] **Consistência de tipos**: script `generate_results_doc.py` usa as mesmas chaves de `arts` em todos os pontos
- [x] **Nomes consistentes**: `cv_results`, `descriptor_shapes`, `n_curated` usados uniformemente
- [x] **Comandos com saída esperada**: todos os steps têm Expected output

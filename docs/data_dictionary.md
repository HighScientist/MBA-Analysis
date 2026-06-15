# Dicionário de Dados

Descreve as colunas dos artefatos de dados gerados pelo pipeline. Convenção: dados em
`data/raw` → `data/interim` → `data/processed`.

## `data/raw/egfr_chembl_raw.csv` — Bioatividades brutas (ChEMBL)

| Coluna | Tipo | Descrição |
|---|---|---|
| `molecule_chembl_id` | str | Identificador ChEMBL do composto |
| `canonical_smiles` | str | SMILES canônico fornecido pelo ChEMBL |
| `standard_type` | str | Tipo de atividade (esperado: `IC50`) |
| `standard_relation` | str | Relação da medida (`=`, `>`, `<`...) |
| `standard_value` | float | Valor da atividade (em `standard_units`) |
| `standard_units` | str | Unidade (esperado: `nM`) |
| `pchembl_value` | float | −log10 da atividade molar (quando disponível) |
| `assay_chembl_id` | str | Identificador do ensaio |
| `assay_type` | str | Tipo de ensaio (`B` = bioquímico) |
| `target_chembl_id` | str | Alvo (`CHEMBL203` = EGFR) |
| `target_organism` | str | Organismo do alvo |
| `document_chembl_id` | str | Documento-fonte |

## `data/interim/egfr_curated.csv` — Conjunto curado

| Coluna | Tipo | Descrição |
|---|---|---|
| `inchikey` | str | InChIKey canônico (chave de deduplicação) |
| `smiles` | str | SMILES padronizado (RDKit) |
| `molecule_chembl_id` | str | Identificador ChEMBL (primeiro da agregação) |
| `standard_value` | float | IC50 (nM) agregado por mediana das duplicatas |
| `pIC50` | float | −log10(IC50 em molar) = 9 − log10(IC50 em nM) |
| `active` | int | Rótulo binário: 1 se `pIC50 ≥ limiar` (padrão 6.0), senão 0 |

## `data/processed/{rep}.parquet` — Matrizes de descritores

Cada arquivo (`ecfp4`, `maccs`, `rdkit`, `mordred`, `admet`) contém as colunas de
metadados (`inchikey`, `smiles`, `pIC50`, `active`) seguidas das features da representação.

| Representação | Prefixo das colunas | Nº de colunas (aprox.) | Tipo |
|---|---|---|---|
| `ecfp4` | `ECFP4_0 … ECFP4_2047` | 2048 | binário (0/1) |
| `maccs` | `MACCS_0 … MACCS_166` | 167 | binário (0/1) |
| `rdkit` | `RDKit_*` | ~200 (após limpeza) | contínuo |
| `mordred` | `Mordred_*` | ~1800 (antes da limpeza) | contínuo |
| `admet` | `ADMET_*` | ~20 | contínuo + flags |

### Colunas ADMET (proxies locais)

`ADMET_MW`, `ADMET_LogP`, `ADMET_TPSA`, `ADMET_HBD`, `ADMET_HBA`, `ADMET_RotatableBonds`,
`ADMET_MolMR`, `ADMET_HeavyAtoms`, `ADMET_AromaticRings`, `ADMET_FractionCSP3`, `ADMET_QED`,
e flags de regras (`ADMET_Lipinski_pass`, `ADMET_Veber_pass`, `ADMET_Ghose_pass`,
`ADMET_Egan_pass`).

## `reports/tables/{task}__{rep}__{model}_cv.json` — Resultados de nested CV

Por combinação: `task`, `representation`, `model`, `n_samples`, `n_features`,
`fold_metrics` (lista por fold externo), `mean`, `std`, `best_params`.

## `reports/tables/model_comparison.csv` — Tabela consolidada

Uma linha por (tarefa × representação × algoritmo) com colunas `mean_*` e `std_*` de cada
métrica. Acompanha `wilcoxon_classification.csv` e `wilcoxon_regression.csv` (testes pareados).

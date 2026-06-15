# Notebooks

Análises documentadas, executadas em ordem. Consomem a lógica do pacote `egfr_qsar`
(não reimplementam nada) e leem parâmetros de `config/config.yaml`.

| # | Notebook | Etapa |
|---|----------|-------|
| 01 | `01_data_acquisition_chembl.ipynb` | Aquisição de bioatividades (ChEMBL) |
| 02 | `02_data_curation_standardization.ipynb` | Curadoria, padronização, pIC50, rótulo |
| 03 | `03_exploratory_data_analysis.ipynb` | EDA: distribuições, classes, espaço químico |
| 04 | `04_molecular_descriptors_fingerprints.ipynb` | ECFP4, MACCS, RDKit, Mordred, ADMET |
| 05 | `05_classification_modeling.ipynb` | Classificação + nested CV |
| 06 | `06_regression_modeling.ipynb` | Regressão + nested CV |
| 07 | `07_model_comparison_statistics.ipynb` | Comparação (Wilcoxon/Bonferroni) |
| 08 | `08_shap_interpretability.ipynb` | Interpretabilidade SHAP |

## Como executar

```bash
conda activate egfr-qsar
pip install -e .          # garante egfr_qsar importável
jupyter lab               # ou: make notebooks
```

Para varreduras completas (todas as combinações representação × algoritmo), prefira o
pipeline Snakemake (`make model`), que paraleliza e isola ambientes. Os notebooks
demonstram a lógica com exemplos pontuais.

> **Dica de versionamento:** o hook `nbstripout` (pre-commit) remove outputs dos notebooks
> antes do commit, mantendo o histórico Git limpo.

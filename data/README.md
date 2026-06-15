# Dados

Estrutura padrão (inspirada em Cookiecutter Data Science). O conteúdo **não é versionado**
(ver `.gitignore`); apenas a estrutura é preservada por `.gitkeep`.

| Pasta | Conteúdo | Origem |
|-------|----------|--------|
| `raw/` | Bioatividades brutas do ChEMBL | Notebook 01 / `make data` |
| `interim/` | Conjunto curado (pIC50, rótulos) | Notebook 02 / `make curate` |
| `processed/` | Matrizes de descritores (`.parquet`) | Notebook 04 / `make descriptors` |
| `external/` | Dados externos (ex.: ADMET pkCSM/SwissADME manual) | manual |

O esquema das colunas está em `docs/data_dictionary.md`.

## Compartilhamento de dados grandes

Para arquivamento/reprodutibilidade pública, recomenda-se **Zenodo** (DOI) ou **DVC**.
Não comitar arquivos grandes diretamente no Git.

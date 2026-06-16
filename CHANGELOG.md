# Changelog

## [Resultados Parciais] — 2026-06-15

### Adicionado
- **ChEMBL API Rewrite**: Substituição de `chembl_webresource_client` (instável) por REST API direta via `requests` em `src/egfr_qsar/data/chembl_client.py`
- **NumPy 2.0 Compatibility**: Monkey-patch para `numpy.product` → `numpy.prod` em `src/egfr_qsar/descriptors/physchem.py` (compatibilidade Mordred)
- **Pyarrow Dependency**: Adição de `pyarrow` para suporte a serialização Parquet
- **Generate Results Script**: `scripts/generate_results_doc.py` para construção dinâmica do .docx a partir de artefatos do pipeline
- **EDA Figures**: Script e figuras para distribuição de pIC50 e balanceamento de classes

### Corrigido
- **Snakemake `__future__` Import Error**: Remoção de `from __future__ import annotations` em todos os 6 scripts de workflow (incompatível com injeção de header do Snakemake)
- **ChEMBL API Timeout**: Migração para MCP ChEMBL tool para coleta robusta de bioatividades

### Pipeline Status
- **Dados**: 1.988 registros brutos → 1.385 compostos únicos (74.6% ativos, 25.4% inativos)
- **Descritores**: Todas 5 representações calculadas (ECFP4: 2048 bits; MACCS: 166 bits; RDKit: ~200 desc.; Mordred: 625 desc. limpos; ADMET: X features)
- **Modelagem**: Primeiras 4 combinações (prioritários) em nested CV (5×5 outer/inner folds)
- **Figuras**: pIC50 range [1.56, 17.30]; EDA completa

### Próximos Passos
- Completar nested CV para todas as 50 combinações (representação × algoritmo)
- Executar comparação estatística (Wilcoxon + Bonferroni)
- Gerar SHAP interpretability
- Consolidar documento de resultados parciais (.docx)
- Commit e push manual para GitHub (conforme CLAUDE.md)

---

## [Initial Commit] — 2026-06-11

- Repository setup, package structure, config-driven pipeline
- Snakemake orchestration with conda environments
- ChEMBL integration (preliminary version with webresource_client)
- Template docx for results

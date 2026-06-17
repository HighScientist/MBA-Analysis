# Changelog

## [Limpeza e Organização] — 2026-06-17

### Removido
- **`finalize_commit.sh`**: Script utilitário de sessão de agente já executado; sem valor permanente
- **`EXECUTION_STATUS.md`**: Log operacional com IDs de tarefas de sessão de agente (efêmeros); não pertence ao repositório
- **`docs/superpowers/`**: Diretório de planos de execução gerados por agente de IA; artefato efêmero
- **`data/processed.bak_0042/`**: Backup obsoleto de descritores processados (parquets rastreados indevidamente)

### Atualizado
- **`.gitignore`**: Adicionadas regras para `data/processed.bak*/`, `docs/superpowers/`, `EXECUTION_STATUS.md`
- **`README.md`**: Corrigidos números do dataset (18.363 registros brutos, 1.985 compostos curados) e status atual do pipeline
- **`CHANGELOG.md`**: Números alinhados com a execução real
- **`CLAUDE.md`**, **`AGENTS.md`**: Adicionadas restrições sobre artefatos de sessão de agentes

---

## [Resultados Parciais] — 2026-06-15

### Adicionado
- **ChEMBL API Rewrite**: Substituição de `chembl_webresource_client` (instável) por REST API direta via `requests` em `src/egfr_qsar/data/chembl_client.py`
- **NumPy 2.0 Compatibility**: Monkey-patch para `numpy.product` → `numpy.prod` em `src/egfr_qsar/descriptors/physchem.py` (compatibilidade Mordred)
- **Pyarrow Dependency**: Adição de `pyarrow` para suporte a serialização Parquet
- **Generate Results Script**: `scripts/generate_results_doc.py` para construção dinâmica do .docx a partir de artefatos do pipeline
- **EDA Figures**: Script e figuras para distribuição de pIC50 e balanceamento de classes

### Corrigido
- **Snakemake `__future__` Import Error**: Remoção de `from __future__ import annotations` em todos os 6 scripts de workflow (incompatível com injeção de header do Snakemake)
- **ChEMBL API Timeout**: Migração para requisições REST diretas para coleta robusta de bioatividades

### Pipeline Status
- **Dados**: 18.363 registros brutos (IC50, CHEMBL203, Homo sapiens) → 1.985 compostos únicos curados; pIC50 [1,56, 17,30]; 74,6% ativos / 25,4% inativos
- **Descritores**: Todas 5 representações calculadas (ECFP4: 2048 bits; MACCS: 167 bits; RDKit: ~200 desc.; Mordred: 625 desc. limpos; ADMET: ~20 features)
- **Modelagem**: ECFP4 × RF e XGBoost concluídos (nested CV 5×5); demais combinações em andamento
- **Figuras EDA**: pIC50 distribution, class balance gerados em `reports/figures/`

### Próximos Passos
- Completar nested CV para todas as 50 combinações (representação × algoritmo)
- Executar comparação estatística (Wilcoxon + Bonferroni)
- Gerar interpretabilidade SHAP
- Consolidar documento de resultados (.docx)
- Push manual para GitHub (conforme CLAUDE.md)

---

## [Initial Commit] — 2026-06-11

- Repository setup, package structure, config-driven pipeline
- Snakemake orchestration with conda environments
- ChEMBL integration (preliminary version with webresource_client)
- Template docx for results

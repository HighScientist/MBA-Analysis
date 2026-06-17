# CLAUDE.md — Guia para assistentes de IA neste repositório

Este arquivo orienta o Claude Code (e agentes derivados) ao trabalhar neste projeto.
Leia-o antes de propor mudanças.

## Contexto do projeto

TCC do MBA em Data Science & Analytics (USP/Esalq). Pipeline de **Ligand-Based Drug
Design** para modelagem **QSAR** de inibidores de **EGFR** (alvo `CHEMBL203`, NSCLC).
Compara representações moleculares (ECFP4, MACCS, RDKit, Mordred, ADMET) × algoritmos de
ML (RF, XGBoost, SVM, KNN, Naive Bayes, Ridge/Lasso) em classificação e regressão, com
interpretabilidade por SHAP.

O objetivo, a metodologia e o cronograma estão em `docs/methodology.md` e `project/`.

## Princípios de trabalho

- **Reprodutibilidade acima de tudo.** Nenhum parâmetro "mágico" no código: tudo vem de
  `config/config.yaml`. Semente global `42` propagada via `egfr_qsar.utils.seeds`.
- **Paridade notebook ↔ pipeline.** A lógica vive no pacote `src/egfr_qsar/`. Notebooks e
  regras Snakemake apenas orquestram chamadas a esse pacote. Não duplicar lógica.
- **Rigor científico.** Decisões metodológicas (limiares, métricas, validação) devem ser
  justificáveis pela literatura citada em `docs/references.bib`.

## Convenções de código

- Python ≥ 3.11. **Tipagem estática** em todas as funções públicas; **docstrings** no
  padrão NumPy. Tratamento explícito de exceções (sem `except: pass`).
- Estilo: `black` (linha 100) + `ruff`. Type-check com `mypy`. Rode `make format lint typecheck`
  antes de concluir qualquer tarefa.
- Idioma: **texto/documentação em pt-BR**; **código, nomes e termos técnicos em inglês**.
- Funções puras e modulares; I/O isolado em `egfr_qsar.utils.io`.

## Comandos úteis

| Ação | Comando |
|------|---------|
| Criar ambiente | `make env` |
| Instalar pacote | `make install` |
| Lint + format + types | `make format lint typecheck` |
| Testes | `make test` |
| Pipeline completo | `make pipeline` (ou `snakemake --use-conda --cores all`) |
| Etapa isolada | `make data` / `make curate` / `make descriptors` / `make model` / `make interpret` |

## Restrições importantes

- **NÃO executar ações git remotas** (push, pull request, etc.). O autor revisa e versiona
  manualmente. Commits locais só se solicitado explicitamente.
- **NÃO** comitar dados de `data/` nem modelos de `models/` (ver `.gitignore`).
- ADMET é calculado **localmente** (proxies RDKit + regras tipo Lipinski/Veber/QED). Há um
  slot opcional para importar saídas manuais de pkCSM/SwissADME — não tentar automatizar
  via scraping dessas ferramentas.
- Validação de modelos **sempre** por nested CV; nunca reportar métrica de teste obtida com
  hiperparâmetros ajustados no mesmo conjunto.
- **NÃO criar** arquivos de log operacional de sessão (`EXECUTION_STATUS.md`, etc.) nem
  diretórios de planos de execução (`docs/superpowers/`, etc.). Esses artefatos são
  efêmeros, poluem o repositório e são excluídos pelo `.gitignore`. Use comentários na
  conversa ou `docs/` para documentação permanente.

## Onde mexer

- Nova representação molecular → `src/egfr_qsar/descriptors/` + registrar em `config.yaml`.
- Novo algoritmo → `src/egfr_qsar/modeling/models.py` (factory) + `config.yaml`.
- Nova etapa de pipeline → `workflow/rules/*.smk` + script em `workflow/scripts/`.
- Texto do TCC / metodologia → `docs/`.

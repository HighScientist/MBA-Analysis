# AGENTS.md

Guia padronizado para agentes de codificação (Claude Code, Cursor, Copilot Workspace,
Codex, etc.). Segue a convenção [agents.md](https://agents.md/). Complementa o `CLAUDE.md`.

## Setup do ambiente

```bash
conda env create -f environment.yml
conda activate egfr-qsar
pip install -e .
pre-commit install
```

## Estrutura mental do projeto

- `src/egfr_qsar/` — **toda a lógica**. Importável como `import egfr_qsar`.
- `workflow/` — Snakemake orquestra etapas batch chamando o pacote.
- `notebooks/` — análise documentada; consomem o pacote, não reimplementam nada.
- `config/config.yaml` — **fonte única de verdade** para parâmetros.
- `docs/` — metodologia, dicionário de dados, referências (.bib).

## Verificações obrigatórias antes de finalizar

Execute e garanta que passam:

```bash
make format      # black + ruff --fix
make lint        # ruff check
make typecheck   # mypy
make test        # pytest
```

Para mudanças no pipeline, valide o DAG sem executar:

```bash
snakemake -n     # dry-run
```

## Convenções de código

- Python ≥ 3.11, tipagem estática, docstrings NumPy, tratamento explícito de exceções.
- `black` (linha 100) e `ruff`. Idioma: docs em pt-BR, código em inglês.
- Toda aleatoriedade passa por `egfr_qsar.utils.seeds.set_global_seed(seed)`.
- Funções de I/O centralizadas em `egfr_qsar.utils.io`.

## Regras de teste

- Testes em `tests/`, nomeados `test_*.py`.
- Marcar testes de rede com `@pytest.mark.network` e lentos com `@pytest.mark.slow`.
- Não fazer chamadas reais à API ChEMBL em testes unitários (usar fixtures/mocks).

## Restrições de versionamento (importante)

- **Proibido** executar `git push`, abrir pull requests ou qualquer ação em repositório
  remoto. O autor faz isso manualmente após revisar resultados.
- Não versionar `data/**`, `models/**`, `reports/figures/**`, `reports/tables/**`.
- **Não criar** arquivos de log operacional de sessão (ex.: `EXECUTION_STATUS.md`) nem
  diretórios de planos de execução (ex.: `docs/superpowers/`). Esses artefatos são
  efêmeros e indesejados no repositório.

## Segurança e escopo científico

- Apenas dados públicos (ChEMBL). Sem dados sensíveis ou de pacientes.
- ADMET local (proxies reprodutíveis). Não fazer scraping de SwissADME/pkCSM.
- Modelos são para pesquisa; não gerar conteúdo com implicação clínica direta.

## Estilo de commit (quando solicitado)

Conventional Commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`.
Exemplo: `feat(descriptors): adiciona cálculo de ECFP4 via RDKit`.

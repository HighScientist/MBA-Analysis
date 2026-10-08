# AGENTS.md

Guia padronizado para agentes de codificação (Claude Code, Cursor, Copilot Workspace,
Codex, etc.). Segue a convenção [agents.md](https://agents.md/). Complementa o `CLAUDE.md`,
que traz o contexto científico e as decisões de metodologia.

## Setup do ambiente

O ambiente é um **venv gerenciado por `uv`**, não conda. O executável é
`.venv/Scripts/python.exe` (Windows).

```bash
make env       # cria o venv, instala PyTorch com CUDA 12.8 e o resto do stack
make install   # pacote em modo editável + hooks de pre-commit
```

Duas dependências externas ao Python, necessárias só para parte do pipeline:

- **AutoDock-GPU**, compilado no WSL2 por `make dock-toolchain`, sem privilégio de root.
  As armadilhas de compilação já resolvidas estão no próprio script — não reintroduza GCC
  14 nem `cuda-driver-dev` sem pin de versão.
- **Microsoft Word, PowerPoint e uma distribuição TeX**, para `make pdf` e
  `make pagination`. Sem eles, esses alvos falham com mensagem explícita, em vez de passar
  em silêncio.

### Variável de ambiente obrigatória

A biblioteca externa de triagem **não** tem caminho no arquivo versionado:

```bash
export EGFR_SCREENING_CSV=/caminho/para/biblioteca_externa.csv
export EGFR_SCREENING_ID_COL=nome_da_coluna_de_identificador
```

Sem ela, a etapa 12 para com erro dizendo exatamente isso. O caminho saiu do
`config.yaml` porque publicava o nome de usuário da máquina e a localização de uma coleção
de terceiros que o trabalho declara não redistribuir.

## Estrutura mental do projeto

- `src/egfr_qsar/` — **toda a lógica**. Importável como `import egfr_qsar`.
- `scripts/pipeline/` — 18 etapas numeradas, executáveis e retomáveis.
- `scripts/reporting/` — geradores de documento e os seus verificadores.
- `workflow/` — Snakemake orquestra etapas chamando o pacote.
- `notebooks/` — análise documentada; **gerados** por `scripts/build_notebooks.py`.
- `config/config.yaml` — **fonte única de verdade** para parâmetros.
- `docs/` — metodologia, dicionário de dados, pareceres, bibliografia verificada.

Dois módulos de visualização, e a distinção é por **destino**, não por estilo:

| Módulo | Destino | Ferramenta |
|---|---|---|
| `viz.figures` | TCC, artigo, apresentação | matplotlib, largura de coluna, proveniência |
| `viz.explore` | notebooks | seaborn e Plotly, interativo, denso |

Nenhuma vista de `explore` entra num documento: um gráfico interativo não existe dentro de
um `.docx`. Quando uma vista exploratória revela algo publicável, a figura correspondente é
escrita em `figures`, com proveniência.

## Verificações obrigatórias antes de finalizar

```bash
make check       # ruff + mypy + pytest
```

Se tocou em documento ou figura:

```bash
make docs-strict     # regenera tudo e reprova com figura obsoleta, referência cruzada
                     # quebrada, português no artigo ou página fora do limite
make notebooks       # regenera, executa com as saídas e audita a exibição das figuras
```

Para mudanças no pipeline, valide o DAG sem executar:

```bash
snakemake -n
```

## Os portões, e o que cada um pega

Existem porque cada um deles nasceu de um defeito que passou. Vale saber qual:

| Portão | Pega |
|---|---|
| `check_pagination.py` | documento fora das 50 páginas, ou seção inicial acima de 2 |
| `check_latex.py` | ambiente desbalanceado, figura inexistente, símbolo sem comando |
| `export_pdf.py` | **compila** o LaTeX — o único teste definitivo dele |
| `check_article_language.py` | português residual no manuscrito em inglês |
| `check_notebooks.py` | célula que produz figura e não a exibe |
| `reporting.crossrefs` | citação sem destino **e** legenda sem citação |
| prontidão (`reporting.readiness`) | figura mais velha que a tabela que a originou |

A limitação conhecida está em `docs/methodology.md` §2.21 e §2.26: os portões conferem que
**o que está escrito é verdadeiro**; nenhum confere que **o que é verdadeiro está escrito**,
nem que o que está desenhado está legível.

## Convenções de código

- Python ≥ 3.11, tipagem estática, docstrings NumPy, tratamento explícito de exceções.
- `black` (linha 100) e `ruff`. Idioma: docs em pt-BR, código em inglês.
- Toda aleatoriedade passa por `egfr_qsar.utils.seeds.set_global_seed(seed)`.
- Funções de I/O centralizadas em `egfr_qsar.utils.io`.
- **Nenhum número de documento é digitado à mão**: todos vêm de
  `reporting.results_context.ResultsContext`, que os lê dos artefatos. Onde um resultado
  não existe entra um marcador `[PENDENTE: ...]`, nunca um valor plausível.
- **Nenhum número de figura ou tabela é digitado**: use `document.figure_count + 1`. Número
  digitado sobrevive à inserção de uma figura acima dele e passa a apontar para outra coisa.

## Regras de teste

- Testes em `tests/`, nomeados `test_*.py`.
- Marcar testes de rede com `@pytest.mark.network` e lentos com `@pytest.mark.slow`.
- Não fazer chamadas reais à API ChEMBL em testes unitários (usar fixtures/mocks).
- Testes que dependem dos templates oficiais usam `@pytest.mark.skipif` sobre a existência
  do arquivo: ele **não** é versionado (ver abaixo).

## Restrições de versionamento (importante)

- **Proibido** executar `git push`, abrir pull requests ou qualquer ação em repositório
  remoto. O autor faz isso manualmente após revisar resultados.
- **`utils/` nunca é versionado.** Os dois PDF institucionais dessa pasta — o Manual e as
  Metodologias — trazem o **CPF do estudante marcado em todas as páginas**, ao lado do nome
  completo. Versioná-los publica um documento de identificação. O `.gitignore` já os exclui;
  não os re-adicione, e desconfie de qualquer `git add -A` que os inclua.
- Também fora do versionamento: `data/**`, `models/**`, `reports/figures/**`,
  `reports/tables/**`, `reports/templates/**` e as entregas em `reports/tcc`,
  `reports/manuscript` e `reports/defesa`.
- Os notebooks **são** versionados **com as saídas executadas**, a pedido do autor: são
  lidos como documento. Custam cerca de 8 MB no total. `--strip-outputs` grava sem saídas.
- **Não criar** arquivos de log operacional de sessão (ex.: `EXECUTION_STATUS.md`) nem
  diretórios de planos de execução (ex.: `docs/superpowers/`). Esses artefatos são
  efêmeros e indesejados no repositório.

## Segurança e escopo científico

- Apenas dados públicos (ChEMBL) e a coleção externa de triagem, que **não é
  redistribuída** — nem o arquivo, nem o seu caminho.
- ADMET local (proxies reprodutíveis). Não fazer scraping de SwissADME/pkCSM.
- Modelos são para pesquisa; não gerar conteúdo com implicação clínica direta.
- Antes de qualquer preparação para publicação, varra o que entraria no commit em busca de
  CPF, credencial e caminho absoluto. Use `git status --porcelain -uall -z`: a saída padrão
  escapa nomes acentuados em octal, e uma varredura ingênua **pula em silêncio** todo
  arquivo de nome não-ASCII — que é exatamente onde estavam os PDF com o CPF.

## Estilo de commit (quando solicitado)

Conventional Commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`.
Exemplo: `feat(descriptors): adiciona cálculo de ECFP4 via RDKit`.

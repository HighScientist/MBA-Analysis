# CLAUDE.md — Guia para assistentes de IA neste repositório

Este arquivo orienta o Claude Code (e agentes derivados) ao trabalhar neste projeto.
Leia-o antes de propor mudanças.

## Contexto do projeto

TCC do MBA em Data Science & Analytics (USP/Esalq). Pipeline de **quimioinformática e
desenho de fármacos assistido por computador** aplicado a inibidores de **EGFR**
(`CHEMBL203`, NSCLC).

O trabalho mede, de forma controlada, o efeito de **quatro fatores**: 15 representações
moleculares (agrupadas em 1D, 2D, 3D e fingerprints) × algoritmos clássicos e
arquiteturas profundas × dois esquemas de partição (aleatório e por esqueleto de Murcko)
× três alvos de predição (atividade, pIC50 e ΔG de ancoragem). Inclui interpretabilidade
por SHAP e triagem prospectiva sobre biblioteca externa.

O objetivo, a metodologia e as decisões estão em `docs/methodology.md`; o plano de
execução, em `docs/plano_consolidacao.md`.

## Princípios de trabalho

- **Reprodutibilidade acima de tudo.** Nenhum parâmetro "mágico" no código: tudo vem de
  `config/config.yaml`. Semente global `42` propagada via `egfr_qsar.utils.seeds`.
- **Paridade notebook ↔ pipeline.** A lógica vive no pacote `src/egfr_qsar/`. Notebooks e
  regras Snakemake apenas orquestram chamadas a esse pacote. Não duplicar lógica. Os
  notebooks são **gerados** por `scripts/build_notebooks.py`; editá-los à mão é inútil.
  São 12, com 128 células, gravados **com as saídas executadas** — o autor os lê como
  documento. Toda célula que produz figura termina em `plt.show()`, e
  `check_notebooks.py` reprova quem não o fizer: uma célula que constrói figura e não a
  exibe **não falha**, só fica muda.
- **Nada é aceito sem gate.** Nenhum ΔG entra como variável-alvo antes de a reancoragem
  passar; nenhuma referência é citada sem o identificador resolver; nenhum número dos
  documentos é digitado à mão.
- **Rigor científico.** Decisões metodológicas devem ser justificáveis pela literatura
  verificada em `docs/references.bib` e `docs/research/`.

## Convenções de código

- Python ≥ 3.11. **Tipagem estática** em todas as funções públicas; **docstrings** no
  padrão NumPy. Tratamento explícito de exceções (sem `except: pass`).
- Estilo: `black` (linha 100) + `ruff`. Type-check com `mypy`. Rode `make check`
  antes de concluir qualquer tarefa.
- Idioma: **texto/documentação em pt-BR**; **código, nomes e termos técnicos em inglês**.
- Funções puras e modulares; I/O isolado em `egfr_qsar.utils.io`.

## Ambiente

- **venv gerenciado por `uv`**, não conda. `make env` cria e instala tudo, incluindo
  PyTorch com CUDA 12.8 para Blackwell. O executável é `.venv/Scripts/python.exe`.
- **AutoDock-GPU** é compilado no WSL2 por `make dock-toolchain`, sem privilégio de root.
  As armadilhas de compilação já resolvidas estão documentadas no próprio script — não
  reintroduza GCC 14 nem `cuda-driver-dev` sem pin de versão.

## Comandos úteis

| Ação | Comando |
|------|---------|
| Criar ambiente | `make env` |
| Compilar AutoDock-GPU | `make dock-toolchain` |
| Lint + tipos + testes | `make check` |
| Pipeline completo | `make pipeline` |
| Uma etapa | `make curate` / `descriptors` / `model` / `dock` / `deep` / `analysis` … |
| Documentos finais | `make docs` |
| Documentos com todos os portões | `make docs-strict` |
| Apresentação da defesa | `make deck` |
| PDF de entrega (exige TeX, Word e PowerPoint) | `make pdf` |
| Limites de página do Manual | `make pagination` |
| Regerar, executar e auditar notebooks | `make notebooks` |

Uma variável de ambiente é obrigatória para a etapa 12:

```bash
export EGFR_SCREENING_CSV=/caminho/para/o/csv/da/biblioteca/externa.csv
```

O caminho saiu do `config.yaml` porque publicava o nome de usuário da máquina e a
localização de uma coleção de terceiros que o trabalho declara não redistribuir.

## Onde mexer

- Nova representação → registre em `src/egfr_qsar/descriptors/featurizers.py` (`REGISTRY`)
  e em `config.yaml`. Não crie um módulo por representação.
- Novo algoritmo → `src/egfr_qsar/modeling/models.py` (fábrica + espaço de busca) e
  `config.yaml`.
- Nova arquitetura profunda → `src/egfr_qsar/deep/architectures.py` e o despacho em
  `scripts/pipeline/08_deep_learning.py`.
- Nova etapa → um script numerado em `scripts/pipeline/` e uma regra fina no
  `workflow/Snakefile`. São 18 hoje; a 13 ancora os candidatos priorizados sob o mesmo
  protocolo validado da 7.
- Nova vista de notebook → `src/egfr_qsar/viz/explore.py`. Nova figura **publicada** →
  `src/egfr_qsar/viz/figures.py`. A separação é por **destino, não por estilo**: `figures`
  produz o que entra nos documentos (matplotlib, largura de coluna, proveniência ao lado);
  `explore` produz o que se lê na tela (seaborn e Plotly, interativo). Um gráfico do Plotly
  não existe dentro de um `.docx`, e forçá-lo renderizaria imagem pior do que a que
  `figures` já entrega.
- Novo portão de documento → `scripts/reporting/check_*.py`, e o alvo correspondente no
  `Makefile` **sem** flag de tolerância no `docs-strict`.
- Texto do TCC → `scripts/reporting/build_tcc.py`; do artigo →
  `scripts/reporting/build_article.py`. **Não edite os `.docx` à mão**: eles são
  regerados e a edição se perde.
- Estrutura de seções do TCC → ela é imposta pelo template oficial em
  `reports/templates/`, não é escolha do autor. O aplicável a este trabalho é o de
  **Implementação de Algoritmo(s) de Machine Learning**, cuja sequência está travada por
  teste em `tests/test_reporting.py` e declarada em `config.yaml` (`reporting.tcc.sections`).

## Restrições importantes

- **NÃO executar ações git remotas** (push, pull request, etc.). O autor revisa e versiona
  manualmente. Commits locais só se solicitado explicitamente.
- **NÃO** comitar dados de `data/` nem modelos de `models/` (ver `.gitignore`).
- **`utils/` NUNCA é versionado.** Os dois PDF institucionais dessa pasta — o Manual e as
  Metodologias — trazem o **CPF do estudante marcado em todas as páginas**, ao lado do nome
  completo. Versioná-los publica um documento de identificação. O `.gitignore` já os
  exclui; desconfie de qualquer `git add -A` que os traga de volta.
- Antes de preparar publicação, varra o que entraria no commit com
  `git status --porcelain -uall -z`. A saída padrão escapa nomes acentuados em octal, e uma
  varredura ingênua **pula em silêncio** todo arquivo de nome não-ASCII — que é exatamente
  onde estavam os PDF com o CPF.
- **Tudo em `reports/` é derivado**, com uma exceção: `reports/templates/` guarda os
  modelos oficiais recebidos do MBA e é **entrada normativa**, nunca saída. Não regerar
  nem sobrescrever esses arquivos. A convenção da árvore está em `reports/README.md`.
- `reports/tables/_cv_busca_exaustiva_descartada/` guarda resultados de um orçamento de
  busca anterior. Eles não entram em análise nenhuma — ver a restrição sobre orçamentos
  abaixo — e ficam apenas como registro da decisão.
- Validação de modelos **sempre** por nested CV; nunca reportar métrica de teste obtida
  com hiperparâmetros ajustados no mesmo conjunto.
- **Não misture resultados obtidos com orçamentos de busca diferentes.** A diferença de
  orçamento se confunde com diferença de desempenho. Se o procedimento de busca mudar,
  os resultados anteriores são descartados.
- **NÃO criar** arquivos de log operacional de sessão (`EXECUTION_STATUS.md`, etc.) nem
  diretórios de planos de execução (`docs/superpowers/`, etc.). Esses artefatos são
  efêmeros, poluem o repositório e são excluídos pelo `.gitignore`. Use comentários na
  conversa ou `docs/` para documentação permanente.

## Etapas longas

`06_modeling.py`, `07_dock_ligands.py`, `08_deep_learning.py` e
`13_dock_candidates.py` levam horas e são **retomáveis**: pulam o que já está gravado. Interromper e recomeçar não perde trabalho.
A fila da etapa 6 é ordenada por custo de algoritmo, de modo que cada algoritmo concluído
já forma um bloco completo — o que os testes de comparação múltipla exigem.

# Representações moleculares e algoritmos para predizer a inibição do receptor do fator de crescimento epidérmico

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/RDKit-2025.09-orange.svg)](https://www.rdkit.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20cu128-ee4c2c.svg)](https://pytorch.org/)
[![AutoDock-GPU](https://img.shields.io/badge/AutoDock--GPU-sm__120-6a4c93.svg)](https://github.com/ccsb-scripps/AutoDock-GPU)
[![Snakemake](https://img.shields.io/badge/snakemake-%E2%89%A58.0-brightgreen.svg)](https://snakemake.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Trabalho de Conclusão de Curso — **MBA em Data Science & Analytics (USP/Esalq)**
> Autor: **Aryel José Alves Bezerra** · Orientador: **Edilson José Rodrigues**

---

## O que este trabalho mede

Modelos de relação entre estrutura e atividade para alvos de quinase são quase sempre
publicados com **uma** representação molecular, **um** algoritmo e **uma** partição
aleatória entre treino e teste. Nessas condições, a contribuição de cada escolha é
impossível de isolar, e o desempenho reportado é impossível de transferir.

Este repositório mede as duas escolhas separadamente, sobre o mesmo conjunto curado de
inibidores de EGFR, em três alvos de predição:

| Alvo | Tipo | Origem |
|---|---|---|
| Atividade (pIC50 ≥ 6) | classificação binária | ChEMBL |
| Potência (pIC50) | regressão | ChEMBL |
| Energia livre de ligação (ΔG) | regressão | AutoDock-GPU, três conformações do receptor |

O eixo experimental tem quatro fatores: **15 representações** agrupadas por
dimensionalidade (1D, 2D, 3D e fingerprints), **15 algoritmos clássicos** — 12 aplicáveis
a classificação, 13 a regressão — mais **7 arquiteturas profundas**, **2 esquemas de
partição** (aleatório e por esqueleto de Murcko) e os **3 alvos** da tabela acima. As duas
referências triviais (`dummy`, `knn1`) contam entre os algoritmos, por decisão de
delineamento: elas entram na comparação em pé de igualdade.

## Três decisões que definem o trabalho

**Referências triviais são obrigatórias.** Um preditor da classe maioritária e o vizinho
mais próximo entram na comparação em pé de igualdade. Em um conjunto dominado por séries
de análogos, métodos triviais chegam perto do estado da arte; sem essa régua, um ganho de
arquitetura é indistinguível de um ganho que qualquer coisa obteria.

**A partição por esqueleto é reportada ao lado da aleatória.** A diferença entre as duas
é a estimativa direta de quanto do desempenho aparente decorre de interpolação dentro de
série. É um resultado do trabalho, não um detalhe de método.

**Nada é aceito sem gate.** Nenhum ΔG entra como variável-alvo antes de a reancoragem
reproduzir a pose cristalográfica dentro de 2 Å; nenhuma referência é citada sem o seu
identificador resolver contra um registro externo; nenhum número dos documentos finais é
digitado à mão.

## Arquitetura

```
config/config.yaml          fonte única de parametrização; semente global 42
        │
        ▼
src/egfr_qsar/              a lógica vive aqui, e só aqui
  ├── data/                 coleta no ChEMBL, anotação de variante por ensaio
  ├── curation/             funil auditável com n a cada etapa
  ├── descriptors/          registro das 15 representações + confôrmeros + limpeza
  ├── modeling/             partições, estimadores, nested CV, comparação estatística
  ├── deep/                 datasets, arquiteturas e laço de treino comum
  ├── docking/              receptor, grades, ligantes, execução e leitura
  ├── screening/            domínio de aplicabilidade e filtros calibrados
  ├── interpretability/     SHAP + tradução de bits em subestrutura
  ├── analysis/             consolidação dos resultados
  ├── bibliography/         gate de resolução de identificador
  ├── viz/                  estilo de publicação + proveniência por figura
  └── reporting/            TCC (normas USP/Esalq) e artigo (IMRaD)
        │
        ├──► scripts/pipeline/    18 etapas executáveis e retomáveis
        ├──► workflow/Snakefile   invólucros finos sobre essas etapas
        └──► notebooks/           12 notebooks gerados, com as saídas gravadas
                    │
                    ▼
reports/                    tudo aqui é derivado; nada é editado à mão
  ├── templates/            modelos oficiais do MBA (entrada normativa)
  ├── tcc/                  documento do TCC
  ├── manuscript/           manuscrito em IMRaD
  ├── figures/              PDF + PNG + proveniência por figura
  └── tables/               tabelas e relatórios legíveis por máquina
```

O `reports/README.md` detalha a convenção de cada subdiretório e o que o template
oficial impõe ao documento.

## Instalação

Requer Python 3.11, [uv](https://docs.astral.sh/uv/) e, para a ancoragem, WSL2 com
passagem de GPU NVIDIA.

```bash
make env              # venv + stack completo (PyTorch cu128, RDKit, PyG, AutoDock deps)
make dock-toolchain   # compila AutoDock-GPU e AutoGrid no WSL, sem privilégio de root
make check            # ruff + mypy + pytest
```

A compilação do AutoDock-GPU tem três armadilhas já resolvidas no script: os cabeçalhos
da libstdc++ do GCC 14 quebram o `nvcc` 12.9 (usa-se GCC 13); instalar `cuda-driver-dev`
sem fixar a versão arrasta o runtime para outra série de CUDA; e os cabeçalhos ficam em
`targets/x86_64-linux/`, não em `include/`.

## Execução

```bash
make pipeline                       # tudo, de ponta a ponta
snakemake -s workflow/Snakefile -n  # mostra o DAG sem executar
```

### Pré-requisitos além do Python

- **AutoDock-GPU** no WSL2 (`make dock-toolchain`), para as etapas 5, 7 e 13.
- **Word, PowerPoint e uma distribuição TeX**, para `make pdf` e `make pagination`. Sem
  eles esses alvos falham com mensagem explícita, em vez de passar em silêncio.
- A biblioteca externa de triagem, apontada por variável de ambiente:

```bash
export EGFR_SCREENING_CSV=/caminho/para/a/biblioteca.csv
```

  O caminho não está no arquivo versionado: o valor absoluto publicava o nome de usuário da
  máquina e a localização de uma coleção de terceiros que o trabalho declara não
  redistribuir.

### Entradas normativas, fora do repositório

`utils/` guarda o Manual, as Metodologias e os templates oficiais do MBA. **Não são
versionados**: os dois PDF trazem o CPF do estudante marcado em todas as páginas, e são
material institucional. Os geradores que dependem deles falham com mensagem explícita
quando o arquivo não está presente — sem o template oficial não há entrega conforme.

Ou por etapa:

| Etapa | Alvo | Observação |
|---|---|---|
| 0 | `make environment` | versões de biblioteca e release do ChEMBL |
| 1 | `make curate` | funil auditável, com contagem por critério |
| 1b | `make variants` | classifica a variante de EGFR de cada ensaio |
| 2 | `make conformers` | ETKDGv3 + MMFF94s |
| 3 | `make descriptors` | as 15 representações |
| 4 | `make receptors` | PDBQT + mapas do AutoGrid |
| 5 | `make validate-docking` | **gate**: RMSD < 2 Å + PoseBusters |
| 6 | `make model` | nested CV; longa e retomável |
| 6b | `make scramble` | controle negativo por embaralhamento de rótulos |
| 6c | `make increment` | o ΔG acrescenta informação aos descritores? |
| 7 | `make dock` | campanha de ancoragem; longa e retomável |
| 8 | `make deep` | arquiteturas profundas nos mesmos folds |
| 9 | `make figures` | figuras descritivas com proveniência |
| 10 | `make analysis` | Friedman, Nemenyi, contrastes a priori |
| 10b | `make figures-controls` | embaralhamento, ganho incremental, predizibilidade |
| 11 | `make interpret` | SHAP sobre os melhores modelos |
| 12 | `make screening` | triagem prospectiva com domínio declarado |
| 13 | `make dock-candidates` | ancora os candidatos priorizados sob o protocolo validado |
| — | `make docs` | bibliografia + TCC (.docx e .tex) + artigo |
| — | `make docs-strict` | idem, reprovando se alguma figura embutida estiver obsoleta |
| — | `make pagination` | limites de página do Manual, medidos em renderizador real |
| — | `make deck` | apresentação da defesa sobre o template oficial |
| — | `make pdf` | compila o `.tex` e exporta os PDF de entrega |

As etapas 6, 7, 8 e 13 pulam o que já está gravado em disco: interromper e continuar
não perde trabalho.

## O que sai

| Artefato | Caminho |
|---|---|
| Conjunto curado | `data/interim/egfr_curated.csv` |
| Matrizes de representação | `data/processed/*.parquet` |
| Escores por fold | `reports/tables/cv/*.json` |
| Energias de ancoragem | `reports/tables/docking_scores.parquet` |
| Figuras (PDF + PNG + proveniência) | `reports/figures/` |
| Controle negativo | `reports/tables/controle_yscrambling.csv` |
| Candidatos priorizados e ancorados | `reports/tables/screening/candidatos_ancorados.csv` |
| TCC (.docx) | `reports/tcc/TCC_EGFR_QSAR.docx` |
| TCC (LaTeX) | `reports/tcc/TCC_EGFR_QSAR.tex` |
| Artigo (IMRaD, inglês) | `reports/manuscript/article_egfr_qsar_imrad.docx` |
| Apresentação da defesa | `reports/defesa/Apresentacao_TCC_EGFR.pptx` |
| PDF de entrega | `reports/tcc/`, `reports/manuscript/` e `reports/defesa/` — um por documento |
| Bibliografia verificada | `docs/bibliography/` |

## Reprodutibilidade

- Semente global **42**, propagada a todos os componentes estocásticos.
- Toda parametrização em `config/config.yaml`; sem valores mágicos no código.
- A etapa 0 registra em `reports/tables/ambiente.json` a versão de cada biblioteca
  que participa do cálculo e a release do ChEMBL corrente na consulta.
- Cada figura grava um `<figura>.provenance.json` com o SHA-256 da fonte, o `n`
  efetivamente plotado depois de filtros, e as mesmas versões de biblioteca.
- `make docs-strict` **consulta** esse registro e reprova a entrega se alguma figura
  embutida vier de uma versão anterior da tabela que a originou, e confere os limites
  de página do Manual abrindo o documento num renderizador real.
- A limpeza de descritores roda **dentro** do pipeline de validação cruzada; medianas de
  imputação e matrizes de correlação nunca veem o fold de teste.
- As normas de formatação do TCC são verificadas por testes automatizados
  (`tests/test_reporting.py`), e a integridade de citação é checada nas duas direções
  antes de o documento ser gravado.

## Documentação

- [`docs/methodology.md`](docs/methodology.md) — metodologia detalhada
- [`docs/plano_consolidacao.md`](docs/plano_consolidacao.md) — plano de execução
- [`docs/research/`](docs/research/) — levantamentos bibliográficos com DOI verificado
- [`docs/bibliography/verification-report.md`](docs/bibliography/verification-report.md) — a prova do gate de citação
- [`docs/data_dictionary.md`](docs/data_dictionary.md) — dicionário de dados

## Licença

MIT (código). Os dados de terceiros mantêm as licenças de origem:

- **ChEMBL** (bioatividade): CC BY-SA 3.0; cite Zdrazil et al. (2024).
- **Protein Data Bank** (estruturas 1M17, 1XKK e 3W2O): dados de domínio aberto do wwPDB,
  com atribuição aos autores de cada entrada.
- A biblioteca externa usada na triagem prospectiva é de terceiros e não é redistribuída
  aqui.

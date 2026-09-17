# Dados

Estrutura inspirada em Cookiecutter Data Science. O conteúdo **não é versionado** (ver
`.gitignore`); apenas a estrutura é preservada por `.gitkeep`.

| Pasta | Conteúdo | Produzido por |
|-------|----------|---------------|
| `raw/` | Bioatividades brutas do ChEMBL | `make curate` (etapa 1 baixa e grava) |
| `interim/` | Conjunto curado e `conformers.sdf` (ETKDGv3 + MMFF94s) | `make curate`, `make conformers` |
| `processed/` | Matrizes das 15 representações (`.parquet`) | `make descriptors` (etapa 3) |
| `processed/docking/` | Receptores, grades, PDBQT e resultados do AutoDock-GPU | `make receptors`, `make dock`, `make dock-candidates` |
| `external/` | Dados externos, quando houver | manual |

Os notebooks **não produzem dados**: eles leem estes artefatos. O esquema das colunas está
em [`docs/data_dictionary.md`](../docs/data_dictionary.md).

## A biblioteca externa de triagem

Não fica aqui, e não é redistribuída. O caminho vem da variável de ambiente
`EGFR_SCREENING_CSV` — ver [`config/README.md`](../config/README.md).

## Volume

A campanha de ancoragem gera dezenas de milhares de arquivos XML em
`processed/docking/results/` — 27.153 do conjunto curado e 1.500 dos candidatos
priorizados. As etapas longas são **retomáveis**: um ligante cujo XML já existe não é
redockado, de modo que interromper e continuar não perde trabalho.

## Resíduos conhecidos

Duas pastas guardam material de execuções anteriores e não entram em análise nenhuma:

| Pasta | Volume | O que é |
|---|---|---|
| `processed/_legacy_10372/` | 50,4 MB | matrizes do conjunto de 10.372 compostos, anterior à curadoria atual |
| `processed/docking/_smoke/` | 0,1 MB | saída do teste de fumaça do AutoDock-GPU |

Ambas estão fora do versionamento. Podem ser apagadas com segurança; ficam apenas porque
apagar dado bruto de uma execução passada é decisão do autor, não do pipeline.

## Compartilhamento

Para arquivamento e reprodutibilidade pública, **Zenodo** (com DOI) ou **DVC**. Não comitar
arquivos grandes diretamente no Git.

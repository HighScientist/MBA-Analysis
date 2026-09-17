# Notebooks

Os dez notebooks deste diretório são **gerados** por `scripts/build_notebooks.py`. Eles
orquestram o pacote `egfr_qsar`; não contêm lógica própria.

```bash
make notebooks     # regenera e executa todos, como prova de paridade com o pacote
```

Editá-los à mão é inútil: a próxima geração sobrescreve. Para mudar o que um notebook
faz, edite o dicionário `NOTEBOOKS` no gerador.

## Por que sem saídas embutidas

Os notebooks são versionados **sem saídas executadas**. A geração anterior tinha 8 MB de
imagens em base64; estes somam 56 KB. Saídas embutidas incham o repositório, poluem o
diff de cada commit e, pior, congelam números que podem já não corresponder aos artefatos
em disco — um notebook com um resultado antigo renderizado é indistinguível de um
notebook atual.

A execução em `make notebooks` grava a saída em diretório temporário: o notebook
versionado continua limpo, e a execução serve como prova de que cada célula chama uma API
que existe. Foi exatamente essa checagem que faltou à geração anterior, cujas células
importavam módulos já removidos.

## Ordem

| Notebook | O que cobre |
|---|---|
| `01_aquisicao_chembl` | bioatividades brutas e variante de EGFR por ensaio |
| `02_curadoria` | funil auditável, com contagem por critério |
| `03_analise_exploratoria` | potência, classes e estrutura de séries de análogos |
| `04_representacoes` | o registro das 15 representações e as matrizes calculadas |
| `05_modelagem_classica` | uma combinação de ponta a ponta, e o pódio consolidado |
| `06_deep_learning` | as arquiteturas e a dimensionalidade que cada uma enxerga |
| `07_docking` | receptores, gate de reancoragem, ΔG contra potência |
| `08_comparacao_estatistica` | Friedman, Nemenyi e o efeito do esquema de partição |
| `09_interpretabilidade` | SHAP e a tradução de bits em subestrutura |
| `10_triagem_prospectiva` | funil de triagem e candidatos priorizados |

Os notebooks resolvem a raiz do projeto automaticamente e trabalham a partir dela, de
modo que leem exatamente os mesmos arquivos que os scripts do pipeline.

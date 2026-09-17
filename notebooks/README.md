# Notebooks

Os **doze** notebooks deste diretório são **gerados** por `scripts/build_notebooks.py`.
Eles orquestram o pacote `egfr_qsar`; não contêm lógica própria.

```bash
make notebooks     # regenera, executa com as saídas e audita a exibição das figuras
```

Editá-los à mão é inútil: a próxima geração sobrescreve. Para mudar o que um notebook faz,
edite o dicionário `NOTEBOOKS` no gerador.

## Gravados com as saídas

Os notebooks são versionados **com as saídas executadas**, para que possam ser lidos como
documento sem reexecução. O custo é conhecido e aceito: cada imagem vai em base64 e o
conjunto soma cerca de 8 MB, contra 80 KB sem saídas. Cada reexecução produz um diff
grande.

```bash
python scripts/build_notebooks.py --execute --strip-outputs   # grava sem as saídas
```

A decisão anterior era o contrário, e a troca foi pedida pelo autor. Vale registrar o que
ela cria: **uma célula que constrói uma figura e não a exibe não falha.** Ela executa, não
levanta exceção, e deixa o notebook com uma célula silenciosa onde deveria haver um
gráfico — defeito que nenhum portão de execução pega, porque não há erro a pegar.

`scripts/reporting/check_notebooks.py` pega. Ele cruza, por célula: produz figura? chama
`plt.show()`? tem saída de imagem gravada? Na primeira passada encontrou quatro células
mudas em três notebooks.

## Duas fontes de figura, e por quê

| Módulo | Destino | Ferramenta |
|---|---|---|
| `viz.explore` | só os notebooks | seaborn e Plotly, interativo e denso |
| `viz.figures` | TCC, artigo, apresentação | matplotlib, largura de coluna, proveniência |

Nenhuma vista de `explore` entra num documento: um gráfico do Plotly não existe dentro de um
`.docx`, e forçá-lo renderizaria uma imagem estática pior do que a que `figures` já produz.

As figuras do Plotly são exibidas por `explore.show_interactive`, que emite **duas** saídas:
o tipo MIME nativo — renderizado offline pelo JupyterLab e pelo VS Code — e um PNG de
recuo, que é o que aparece em visualizador que não conhece esse tipo, como o do GitHub.
Faltando o primeiro o gráfico deixa de ser interativo; faltando o segundo, desaparece para
metade dos leitores.

> O renderizador é `plotly_mimetype`, e **não** `notebook_connected`: este último grava a
> figura como HTML que busca `plotly.js` e MathJax num CDN, de modo que a célula aparece
> vazia sem internet.

## Ordem

| Notebook | O que cobre |
|---|---|
| `01_aquisicao_chembl` | bioatividades brutas e variante de EGFR por ensaio |
| `02_curadoria` | funil auditável e o ruído que sobra no rótulo depois dele |
| `03_analise_exploratoria` | potência, propriedades, concentração em análogos, espaço químico |
| `04_representacoes` | custo, esparsidade e concordância de vizinhança entre as 15 |
| `05_modelagem_classica` | o fatorial completo e a dispersão entre folds que a média esconde |
| `06_deep_learning` | as sete arquiteturas contra o melhor clássico, nos mesmos folds |
| `07_docking` | gate de reancoragem, concordância entre receptores, ΔG contra potência |
| `08_comparacao_estatistica` | Friedman, Nemenyi e o teto de significância dos contrastes |
| `09_interpretabilidade` | os cinco braços de SHAP e os três limites da leitura |
| `10_controles_e_poder` | embaralhamento de rótulos e ganho incremental do ΔG |
| `11_energia_de_ancoragem` | a energia como alvo, e o teto que o ruído de rótulo impõe |
| `12_triagem_prospectiva` | funil, antagonismo novidade × domínio, ancoragem dos candidatos |

São 128 células, das quais 70 de texto — cinco delas com diagrama de fluxo em Mermaid — e
58 de código, com leitura interpretativa após cada análise.

## Paridade com o pipeline

Os notebooks **não recalculam nada**: leem os artefatos que as etapas de
`scripts/pipeline/` gravaram e chamam as mesmas funções do pacote. Um número visto num
notebook é o mesmo número do TCC, por construção.

Eles resolvem a raiz do projeto automaticamente e trabalham a partir dela, de modo que leem
exatamente os mesmos arquivos que os scripts. A execução como portão é o que garante a
paridade: foi ela que faltou à geração anterior, cujas células importavam módulos já
removidos — e foi ela que, nesta, encontrou quatro chamadas com assinatura errada e uma
chave de artefato inexistente.

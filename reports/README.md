# `reports/` — saídas do pipeline

Tudo aqui é **derivado**. Nenhum arquivo desta árvore é editado à mão: todos são
regenerados a partir de `config/config.yaml` e dos artefatos do pipeline. Editar um
`.docx` daqui é trabalho perdido — a próxima execução de `make docs` sobrescreve.

A única exceção é `templates/`, que guarda os arquivos oficiais recebidos do MBA e serve
de referência normativa, não de saída.

## Árvore

```
reports/
├── templates/     modelos oficiais do MBA USP/Esalq (entrada, não saída)
├── tcc/           documento do TCC e versões históricas
├── manuscript/    manuscrito em IMRaD, em inglês
├── defesa/        apresentação da defesa, gerada sobre o template oficial
├── figures/       figuras em PDF e PNG, cada uma com o seu registro de proveniência
└── tables/        tabelas e relatórios legíveis por máquina
    ├── cv/                              um JSON por combinação da varredura clássica
    ├── dl/                              idem, para as arquiteturas profundas
    ├── screening/                       triagem prospectiva e ancoragem dos candidatos
    └── _cv_busca_exaustiva_descartada/  resultados de um orçamento de busca anterior
```

## O que é versionado aqui

**Nada além deste README.** Todo o conteúdo de `reports/` é derivado — o pipeline regenera
figuras, tabelas e documentos —, e `templates/` é entrada normativa recebida do MBA, que
não cabe a este repositório redistribuir. As entregas em `tcc/`, `manuscript/` e `defesa/`
também ficam fora: contêm nome, e-mail e filiação do autor, o que é normal num trabalho
acadêmico, mas a publicação delas é escolha do autor e não do gerador.

Para publicá-las, comente as linhas correspondentes no `.gitignore`.

## `templates/`

| Arquivo | Uso |
|---|---|
| `Template TCC - Implementação de Algoritmo(s) de Machine Learning (251, 252).docx` | **o que se aplica a este trabalho** |
| `Template TCC_PT (251, 252).docx` | template genérico, para temas que não são implementação de algoritmo |

O template de Machine Learning difere do genérico em três pontos que o gerador precisa
respeitar, e que estão travados por teste em `tests/test_reporting.py`:

1. a primeira seção chama-se **Considerações Iniciais**, não "Introdução";
2. a segunda chama-se **Implementação de Algoritmo(s) de Machine Learning**, não
   "Metodologia" nem "Material e Métodos";
3. os **apêndices vêm depois das Referências**.

Ele também concede o limite de **50 páginas** (contra 30 do genérico) para os cursos de
Data Science & Analytics com esta temática, limita a Conclusão a **dois parágrafos sem
tabela nem figura**, o Agradecimento a **três linhas** e as Considerações Iniciais a
**duas páginas**.

## `tcc/`

| Arquivo | Origem |
|---|---|
| `TCC_EGFR_QSAR.docx` | `make tcc` — **este é o documento corrente** |
| `TCC_EGFR_QSAR.tex` | `make tcc-latex` — mesmo conteúdo, renderizado em LaTeX |
| `Resultados_Preliminares_TCC_AB.docx` | versão histórica, anterior à consolidação |
| `resultados_parciais_2026-06-15.docx` | idem |

Os dois últimos são registro histórico e não são regenerados por nenhuma etapa.

O `.tex` e o `.docx` saem das **mesmas funções de conteúdo**: `LatexDocument` expõe a
interface de `TccDocument`, de modo que corrigir uma frase corrige os dois formatos por
construção. Um teste confere essa paridade de interface. Compilar exige distribuição
TeX, que o gerador não invoca:

```bash
pdflatex -output-directory reports/tcc reports/tcc/TCC_EGFR_QSAR.tex
```

`make tcc-latex` gera e roda `check_latex.py`, que valida ambientes, chaves, existência
das figuras e símbolos sem comando — as quatro coisas que impedem a compilação e que
não se veem lendo o `.tex`.

## Versão sobre o template genérico

O Manual admite o template genérico (títulos "Introdução" e "Metodologia", 30 páginas) como alternativa ao de Machine Learning. `make tcc-generic` gera `tcc/TCC_EGFR_QSAR_template_generico.docx`, uma versão condensada do mesmo conteúdo: sem as listagens de código, sem a interpretabilidade e o controle de viés de tamanho, sem os apêndices de apoio e com figuras reduzidas. O limite de 30 páginas é conferido por `check_pagination.py --template generico`.

## `entrega/`

Cópias dos arquivos a enviar ao Sistema de TCCs, com o nome completo do estudante (item 9 do Manual). São montadas à mão a partir de `tcc/` e `defesa/` depois de `make docs-strict` e do export dos PDF; o Resultado do FDE, gerado no próprio sistema, não faz parte desta pasta.

## `manuscript/`

`article_egfr_qsar_imrad.docx`, gerado por `make article`. Estrutura IMRaD, em inglês,
formatado para *Journal of Cheminformatics* / *JCIM*. A geração é seguida de
`check_article_language.py`, que reprova português residual, vírgula decimal em texto
anglófono e identificador ausente escrito por extenso.

## `figures/`

Cada figura sai em três arquivos: `<nome>.pdf`, `<nome>.png` e
`<nome>.provenance.json`. O registro de proveniência traz o SHA-256 do arquivo de origem,
o `n` efetivamente plotado depois de filtros e as versões das bibliotecas.

Esse registro **é consultado**, não apenas gravado: `make docs-strict` recalcula o resumo
criptográfico de cada fonte e reprova a entrega se alguma figura embutida tiver vindo de
uma versão anterior da tabela que a originou.

## `tables/`

Convenção de nome: `<familia>__<alvo>__<esquema>[__<recorte>].csv`. Os arquivos
`cv_resultados_longo.csv` e `cv_resultados_resumo.csv` são as duas visões consolidadas —
uma linha por fold e por métrica na primeira, uma linha por combinação na segunda.

`_cv_busca_exaustiva_descartada/` guarda cinco resultados obtidos com **busca exaustiva**,
antes da troca para halving sucessivo. Eles não entram em nenhuma análise: o `CLAUDE.md`
proíbe misturar resultados de orçamentos de busca diferentes, porque a diferença de
orçamento se confunde com diferença de desempenho. Ficam pelo registro da decisão. Estar num
subdiretório basta para excluí-los: `load_cv_results` varre `*.json` no nível do
diretório, sem recursão.

## Como regenerar

```bash
make figures          # etapa 9
make analysis         # etapa 10, refaz as figuras de desempenho
make figures-controls # etapa 10b, controles e predizibilidade
make interpret        # etapa 11
make screening        # etapa 12
make dock-candidates  # etapa 13, ancora os candidatos priorizados
make docs             # bibliografia + TCC (.docx e .tex) + artigo
make docs-strict      # idem, reprovando com figura obsoleta e fora do limite de páginas
make deck             # apresentação da defesa
make pdf              # compila o .tex e exporta os PDF de entrega
```

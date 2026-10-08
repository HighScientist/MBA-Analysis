# Configuração

`config.yaml` é a **fonte única de verdade** para todos os parâmetros do pipeline:
aquisição, curadoria, descritores, modelagem, ancoragem, estatística, interpretabilidade,
triagem e geração dos documentos.

```python
from egfr_qsar.utils import load_config

cfg = load_config()                      # lê config/config.yaml
cfg.modeling.nested_cv.outer_folds       # acesso por atributo
cfg.reporting["tcc"]["max_pages"]        # ou por chave — os dois funcionam
```

Alterar um parâmetro aqui propaga para notebooks, scripts e regras do Snakemake, sem
editar código. Semente global `42`, propagada por `egfr_qsar.utils.seeds`.

## O que **não** está aqui

O caminho da biblioteca externa de triagem vem de variável de ambiente:

```bash
export EGFR_SCREENING_CSV=/caminho/para/biblioteca_externa.csv
export EGFR_SCREENING_ID_COL=nome_da_coluna_de_identificador
```

O valor saiu do arquivo versionado por dois motivos: o caminho absoluto publicava o nome de
usuário da máquina, e apontava para uma coleção de terceiros que o trabalho declara não
redistribuir. Sem a variável, a etapa 12 para com erro dizendo exatamente isso — em vez de
tentar abrir o literal `${EGFR_SCREENING_CSV}` e falhar de forma confusa.

Os templates oficiais do MBA são referenciados daqui (`reporting.tcc.template`,
`reporting.deck.template`) mas **não são versionados**: são entrada normativa recebida da
instituição, e os dois PDF da mesma pasta trazem o CPF do estudante em todas as páginas.
Os geradores falham com mensagem explícita quando o template não está presente, porque sem
ele não há entrega conforme.

## Restrição de orçamento de busca

Se `modeling.nested_cv.search` ou `n_iter` mudar, **os resultados anteriores são
descartados**. Diferença de orçamento se confunde com diferença de desempenho, e misturar
os dois invalida toda a comparação estatística. O histórico dessa decisão está em
`reports/tables/_cv_busca_exaustiva_descartada/`.

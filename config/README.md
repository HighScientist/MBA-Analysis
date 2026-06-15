# Configuração

`config.yaml` é a **fonte única de verdade** para todos os parâmetros do pipeline:
aquisição, curadoria, descritores, modelagem, estatística e interpretabilidade.

Carregue em código com:

```python
from egfr_qsar.utils import load_config
cfg = load_config()          # lê config/config.yaml
print(cfg.modeling.nested_cv.outer_folds)
```

Alterar um parâmetro aqui propaga para notebooks e pipeline Snakemake — sem editar código.

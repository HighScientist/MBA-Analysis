# =============================================================================
# Makefile — atalhos de desenvolvimento e execução do pipeline QSAR-EGFR
# =============================================================================
.PHONY: help env install lint format typecheck test data curate descriptors \
        model interpret pipeline clean notebooks

CONDA_ENV = egfr-qsar
SNAKE = snakemake --use-conda --cores all

help:  ## Lista os alvos disponíveis
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

env:  ## Cria o ambiente conda a partir de environment.yml
	conda env create -f environment.yml

install:  ## Instala o pacote em modo editável + hooks de pre-commit
	pip install -e .
	pre-commit install

lint:  ## Roda o linter (ruff)
	ruff check src tests

format:  ## Formata o código (black + ruff --fix)
	black src tests
	ruff check --fix src tests

typecheck:  ## Verificação de tipos (mypy)
	mypy src

test:  ## Roda a suíte de testes
	pytest

# --- Etapas do pipeline (via Snakemake) ---
data:  ## Coleta dados do ChEMBL
	$(SNAKE) data/raw/egfr_chembl_raw.csv

curate:  ## Curadoria e padronização molecular
	$(SNAKE) data/interim/egfr_curated.csv

descriptors:  ## Calcula descritores e fingerprints
	$(SNAKE) descriptors

model:  ## Treina e avalia todos os modelos
	$(SNAKE) models

interpret:  ## Análise de interpretabilidade (SHAP)
	$(SNAKE) interpret

pipeline:  ## Executa o pipeline completo de ponta a ponta
	$(SNAKE)

clean:  ## Remove artefatos intermediários (mantém data/raw)
	rm -rf data/interim/* data/processed/* models/* reports/figures/* reports/tables/*
	rm -rf .snakemake

notebooks:  ## Inicia o JupyterLab
	jupyter lab

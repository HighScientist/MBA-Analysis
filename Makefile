# =============================================================================
# Makefile — atalhos do pipeline QSAR/CADD para EGFR
# -----------------------------------------------------------------------------
# O ambiente é um venv gerenciado por uv (Python 3.11). A versão anterior usava
# conda; a troca foi feita porque o stack completo — incluindo PyTorch com CUDA
# para Blackwell — resolve de forma confiável por pip/uv nesta plataforma.
#
# As etapas longas (06, 07, 08) são retomáveis: rodá-las de novo pula o que já
# está gravado em disco. Interromper e continuar não perde trabalho.
# =============================================================================
.PHONY: help env install lint format typecheck test check \
        curate variants conformers descriptors receptors validate-docking \
        model deep dock analysis interpret screening \
        figures bibliography tcc article notebooks docs docs-strict \
        scramble increment environment dock-toolchain \
        tcc-latex tcc-generic figures-controls pagination dock-candidates pdf deck \
        notebooks-audit \
        pipeline clean clean-results

PY = .venv/Scripts/python.exe

help:  ## Lista os alvos disponíveis
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# --- ambiente ----------------------------------------------------------------

env:  ## Cria o ambiente virtual e instala todo o stack
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) torch torchvision --index-url https://download.pytorch.org/whl/cu128
	uv pip install --python $(PY) -r requirements-lock.in
	uv pip install --python $(PY) -e .

install:  ## Instala o pacote em modo editável + hooks de pre-commit
	$(PY) -m pip install -e .
	$(PY) -m pre_commit install

dock-toolchain:  ## Compila AutoDock-GPU e AutoGrid no WSL, sem privilégio de root
	wsl -d Ubuntu-24.04 -e bash -lc "cd '$(CURDIR)' && bash scripts/setup/wsl_autodock_gpu.sh"

# --- qualidade ----------------------------------------------------------------

format:  ## Formata o código
	$(PY) -m black src scripts tests
	$(PY) -m ruff check --fix src scripts tests

lint:  ## Roda o linter
	$(PY) -m ruff check src scripts tests

typecheck:  ## Verificação de tipos
	$(PY) -m mypy src

test:  ## Suíte de testes
	$(PY) -m pytest

check: lint typecheck test  ## Todos os portões de qualidade

# --- pipeline -----------------------------------------------------------------

curate:  ## Etapa 1: curadoria auditável
	$(PY) scripts/pipeline/01_curate.py

variants:  ## Etapa 1b: anotação da variante de EGFR por ensaio
	$(PY) scripts/pipeline/01b_annotate_variants.py

conformers:  ## Etapa 2: confôrmeros 3D (ETKDGv3 + MMFF94s)
	$(PY) scripts/pipeline/02_conformers.py

descriptors:  ## Etapa 3: as 15 representações moleculares
	$(PY) scripts/pipeline/03_descriptors.py

receptors:  ## Etapa 4: preparo dos receptores + mapas do AutoGrid
	$(PY) scripts/pipeline/04_prepare_receptors.py

validate-docking:  ## Etapa 5: gate de reancoragem (RMSD < 2 Å + PoseBusters)
	$(PY) scripts/pipeline/05_validate_docking.py

model:  ## Etapa 6: nested CV de todas as combinações (longa, retomável)
	$(PY) scripts/pipeline/06_modeling.py

dock:  ## Etapa 7: campanha de ancoragem (longa, retomável)
	$(PY) scripts/pipeline/07_dock_ligands.py

deep:  ## Etapa 8: arquiteturas profundas nos mesmos folds
	$(PY) scripts/pipeline/08_deep_learning.py

figures:  ## Etapa 9: figuras descritivas
	$(PY) scripts/pipeline/09_figures_eda.py

analysis:  ## Etapa 10: consolidação e testes estatísticos
	$(PY) scripts/pipeline/10_analysis.py

interpret:  ## Etapa 11: interpretabilidade por SHAP
	$(PY) scripts/pipeline/11_interpretability.py

screening:  ## Etapa 12: triagem virtual prospectiva
	$(PY) scripts/pipeline/12_screening.py

dock-candidates:  ## Etapa 13: ancora os candidatos priorizados sob o protocolo validado
	$(PY) scripts/pipeline/13_dock_candidates.py

# --- documentos ----------------------------------------------------------------

environment:  ## Registra versões de biblioteca e release do ChEMBL
	$(PY) scripts/pipeline/00_environment.py

increment:  ## Ganho incremental da energia de ancoragem sobre os descritores
	$(PY) scripts/pipeline/06c_docking_increment.py

scramble:  ## Controle negativo por embaralhamento de rótulos
	$(PY) scripts/pipeline/06b_yscrambling.py

bibliography:  ## Gate de bibliografia: resolve cada DOI e reprova se algum falhar
	$(PY) scripts/bibliography/build_bibliography.py
	$(PY) scripts/bibliography/enrich_crossref.py

tcc-generic:  ## Gera o TCC sobre o template genérico (30 páginas) e confere o limite
	$(PY) scripts/reporting/build_tcc.py --template generico
	$(PY) scripts/reporting/check_pagination.py --template generico --skip-if-unavailable

tcc-latex:  ## Gera o TCC em LaTeX e valida a estrutura
	$(PY) scripts/reporting/build_tcc_latex.py
	$(PY) scripts/reporting/check_latex.py

pagination:  ## Confere os limites de página do Manual sobre o documento renderizado
	$(PY) scripts/reporting/check_pagination.py

deck:  ## Gera a apresentação da defesa sobre o template oficial
	$(PY) scripts/reporting/build_deck.py

pdf:  ## Compila o .tex e exporta os PDF de entrega (exige TeX, Word e PowerPoint)
	$(PY) scripts/reporting/export_pdf.py

figures-controls:  ## Figuras dos controles e contrastes
	$(PY) scripts/pipeline/10b_figures_controls.py

tcc:  ## Gera o TCC (.docx, normas USP/Esalq) e confere os limites de página
	$(PY) scripts/reporting/build_tcc.py
	$(PY) scripts/reporting/check_pagination.py --skip-if-unavailable

article:  ## Gera o artigo (.docx, IMRaD em inglês)
	$(PY) scripts/reporting/build_article.py
	$(PY) scripts/reporting/check_article_language.py

notebooks:  ## Regenera, executa com as saídas e audita a exibição das figuras
	$(PY) scripts/build_notebooks.py --execute
	# Uma célula que constrói figura e não a exibe não falha: executa, não levanta
	# exceção, e deixa o notebook com uma célula silenciosa. Só esta checagem pega.
	$(PY) scripts/reporting/check_notebooks.py --require-outputs

notebooks-audit:  ## Audita só a exibição, sem reexecutar
	$(PY) scripts/reporting/check_notebooks.py --require-outputs

docs: bibliography tcc tcc-latex article deck  ## Todos os documentos finais

docs-strict: bibliography  ## Documentos finais, reprovando com figura obsoleta
	$(PY) scripts/reporting/build_tcc.py --strict
	$(PY) scripts/reporting/build_tcc_latex.py
	$(PY) scripts/reporting/check_latex.py
	$(PY) scripts/reporting/build_article.py --strict
	$(PY) scripts/reporting/check_article_language.py
	$(PY) scripts/reporting/build_deck.py --strict
	# Sem `--skip-if-unavailable`: no alvo estrito, paginação não medida reprova.
	$(PY) scripts/reporting/check_pagination.py
	# Compilar é o único teste definitivo do LaTeX: o primeiro defeito real encontrado
	# — acento dentro de listagem de código — nenhuma checagem sobre o texto veria.
	$(PY) scripts/reporting/export_pdf.py

# --- fluxos completos ------------------------------------------------------------

pipeline: curate variants conformers descriptors receptors validate-docking \
          model dock deep figures analysis interpret screening dock-candidates docs
	@echo "Pipeline completo executado."

clean:  ## Remove artefatos intermediários (preserva data/raw e os resultados)
	rm -rf data/interim/* data/processed/* .snakemake

clean-results:  ## Remove TAMBÉM os resultados de modelagem e as figuras
	rm -rf reports/tables/cv/* reports/tables/dl/* reports/figures/* models/*

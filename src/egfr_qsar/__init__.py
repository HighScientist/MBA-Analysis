"""egfr_qsar — pipeline LBDD/QSAR para inibidores de EGFR.

Pacote que reúne a lógica reutilizável do TCC: aquisição de dados do ChEMBL,
curadoria molecular, cálculo de descritores, modelagem supervisionada (QSAR) e
interpretabilidade. Notebooks e regras Snakemake apenas orquestram este pacote.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Aryel José Alves Bezerra"

__all__ = ["__version__", "__author__"]

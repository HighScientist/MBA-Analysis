"""Geração dos documentos finais: TCC (normas USP/Esalq) e artigo (IMRaD)."""

from egfr_qsar.reporting.citations import (
    CitationError,
    CitationResolver,
    format_author_list,
    format_reference_tcc,
    normalise_author,
    reference_inputs,
    sentence_case,
)
from egfr_qsar.reporting.crossrefs import EN, PT, check_cross_references
from egfr_qsar.reporting.docx_norms import TccDocument, format_number, spell_number
from egfr_qsar.reporting.imrad_docx import ArticleDocument
from egfr_qsar.reporting.latex_norms import LatexDocument, escape_latex
from egfr_qsar.reporting.readiness import Readiness, assess
from egfr_qsar.reporting.results_context import PENDING_PREFIX, ResultsContext

__all__ = [
    "PENDING_PREFIX",
    "ArticleDocument",
    "CitationError",
    "CitationResolver",
    "ResultsContext",
    "LatexDocument",
    "Readiness",
    "TccDocument",
    "assess",
    "escape_latex",
    "format_author_list",
    "format_reference_tcc",
    "reference_inputs",
    "sentence_case",
    "format_number",
    "normalise_author",
    "spell_number",
    "check_cross_references",
    "EN",
    "PT",
]

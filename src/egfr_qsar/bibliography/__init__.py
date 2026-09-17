"""Bibliografia com verificação obrigatória de DOI.

A regra do projeto é simples e não tem exceção: **se você não consegue apontar a
chamada que resolveu o identificador, você não cita**. Escreve-se a afirmação sem a
citação, ou não se faz a afirmação.
"""

from egfr_qsar.bibliography.registry import (
    Reference,
    load_references,
    to_bibtex,
    to_csl_json,
    verify_doi,
)

__all__ = ["Reference", "load_references", "to_bibtex", "to_csl_json", "verify_doi"]

"""Testes da checagem de limites de página.

O que se testa aqui é a **aritmética de comprimento de seção**, não o renderizador: medir
páginas exige Word ou LibreOffice, que não existem em toda máquina, e um teste que depende
disso vira um teste que ninguém roda.

A aritmética merece teste próprio porque já errou. A primeira versão contava o parágrafo
imediatamente anterior ao título seguinte, sem verificar se ele tinha texto — e cada seção
termina com uma quebra de página, que é um parágrafo vazio já na página seguinte. O
resultado foi acusar uma seção de duas páginas de ocupar três.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reporting" / "check_pagination.py"


def _load() -> ModuleType:
    """Carrega o script de checagem como módulo."""
    spec = importlib.util.spec_from_file_location("check_pagination", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # O módulo precisa estar em ``sys.modules`` antes de executar: o decorador
    # ``dataclass`` resolve as anotações adiadas procurando o módulo pelo nome, e sem o
    # registro ele encontra ``None``.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pagination_module() -> ModuleType:
    """Módulo do verificador, carregado uma vez."""
    return _load()


def _pagination(module: ModuleType, starts: dict[str, int]):  # noqa: ANN202
    """Monta um resultado de paginação sintético."""
    return module.Pagination(
        pages=sum(starts.values()) or 1,
        words=0,
        section_start_page=starts,
        renderer="teste",
    )


def test_section_span_counts_first_and_last_page(pagination_module: ModuleType) -> None:
    """Uma seção que começa na 3 e termina na 4 ocupa duas páginas, não uma."""
    resultado = _pagination(pagination_module, {"A": 3, "B::antes": 4})
    assert pagination_module.section_span(resultado, "A", "B") == 2


def test_section_span_ignores_trailing_page_break(pagination_module: ModuleType) -> None:
    """A quebra de página final não conta como página da seção.

    É exatamente o defeito que o verificador teve: com a quebra contando, a seção do TCC
    aparecia com três páginas e reprovava um documento que estava dentro da norma.
    """
    # O último parágrafo *com texto* está na página 4; o título seguinte, na 5.
    resultado = _pagination(pagination_module, {"A": 3, "B": 5, "B::antes": 4})
    assert pagination_module.section_span(resultado, "A", "B") == 2


def test_section_span_single_page(pagination_module: ModuleType) -> None:
    """Seção que começa e termina na mesma página ocupa uma."""
    resultado = _pagination(pagination_module, {"A": 7, "B::antes": 7})
    assert pagination_module.section_span(resultado, "A", "B") == 1


def test_section_span_absent_section(pagination_module: ModuleType) -> None:
    """Sem a medida da seção, devolve ``None`` em vez de inventar um número."""
    resultado = _pagination(pagination_module, {"A": 3})
    assert pagination_module.section_span(resultado, "A", "B") is None


def test_evaluate_flags_document_over_limit(pagination_module: ModuleType) -> None:
    """Documento acima do teto total é reprovado, com o número no texto."""
    resultado = pagination_module.Pagination(52, 0, {}, "teste")
    problemas = pagination_module.evaluate(
        resultado,
        max_pages=50,
        first_section=None,
        next_section=None,
        first_section_max_pages=None,
    )
    assert len(problemas) == 1
    assert "52" in problemas[0] and "50" in problemas[0]


def test_evaluate_flags_long_first_section(pagination_module: ModuleType) -> None:
    """Seção inicial acima do limite do template é reprovada."""
    resultado = _pagination(pagination_module, {"A": 3, "B::antes": 6})
    problemas = pagination_module.evaluate(
        resultado,
        max_pages=50,
        first_section="A",
        next_section="B",
        first_section_max_pages=2,
    )
    assert len(problemas) == 1
    assert "4 páginas" in problemas[0]


def test_evaluate_accepts_conforming_document(pagination_module: ModuleType) -> None:
    """Documento dentro dos dois limites não gera problema."""
    resultado = pagination_module.Pagination(36, 9929, {"A": 3, "B::antes": 4}, "teste")
    problemas = pagination_module.evaluate(
        resultado,
        max_pages=50,
        first_section="A",
        next_section="B",
        first_section_max_pages=2,
    )
    assert problemas == []

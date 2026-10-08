"""Gera o TCC em LaTeX, com o mesmo conteúdo do documento em ``.docx``.

Este script **não tem texto próprio**. Ele importa as funções de conteúdo de
``build_tcc.py`` e as executa contra um :class:`~egfr_qsar.reporting.latex_norms.
LatexDocument`, que expõe a mesma interface do gerador em ``.docx``.

A alternativa — manter duas versões do texto — quebra na primeira correção aplicada a
apenas uma delas, e a divergência não aparece em nenhum teste porque os dois arquivos
continuam válidos. Aqui, corrigir uma frase corrige os dois formatos por construção, e um
teste confere que as contagens de figura, tabela e listagem coincidem.

A compilação exige uma distribuição TeX:

    pdflatex -output-directory reports/tcc reports/tcc/TCC_EGFR_QSAR.tex

Uso
---
    python scripts/reporting/build_tcc_latex.py [--strict]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

from egfr_qsar.reporting import CitationResolver, LatexDocument, ResultsContext, assess
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.logging import configure_console, get_logger

logger = get_logger(__name__)


def load_content_module() -> Any:  # noqa: ANN401
    """Importa ``build_tcc.py`` como módulo, apesar do nome não ser identificador.

    O script vizinho não é importável por ``import build_tcc`` a partir de qualquer
    diretório de trabalho, e duplicar o texto para contornar isso seria o erro que este
    módulo existe para evitar.

    Returns
    -------
    module
        O módulo com as funções de conteúdo.
    """
    caminho = Path(__file__).with_name("build_tcc.py")
    spec = importlib.util.spec_from_file_location("build_tcc_content", caminho)
    if spec is None or spec.loader is None:  # pragma: no cover - ambiente quebrado
        raise ImportError(f"Não foi possível importar {caminho}")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def main() -> int:
    """Gera o ``.tex`` e devolve a quantidade de resultados pendentes."""
    configure_console()
    parser = argparse.ArgumentParser(description="Geração do TCC em LaTeX.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Falha se alguma figura embutida estiver obsoleta em relação à fonte.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcc_cfg = cfg.reporting["tcc"].to_dict()
    bibliography = cfg.reporting["bibliography"].to_dict()
    saida = Path(args.output or Path(tcc_cfg["output"]).with_suffix(".tex"))

    conteudo = load_content_module()
    resolver = CitationResolver.from_files(
        bibliography["csl_json"], Path(bibliography["csl_json"]).with_name("key-aliases.json")
    )
    context = ResultsContext(
        cfg, Path(cfg.reporting["tables_dir"]), Path(cfg.reporting["figures_dir"])
    )
    # As figuras entram por caminho relativo à pasta do `.tex`, de modo que a árvore possa
    # ser movida sem quebrar as referências.
    document = LatexDocument(
        "Data Science e Analytics", 2026, resolver=resolver, figures_relative_to=saida.parent
    )

    conteudo.write_title_page(document)
    conteudo.write_abstract(document, context)
    conteudo.write_initial_considerations(document)
    conteudo.write_implementation(document, context)
    conteudo.write_results(document, context)
    conteudo.write_conclusion(document, context)
    n_referencias = conteudo.write_references(document, resolver)
    conteudo.write_appendices(document, context)

    resolver.check(strict=True)
    caminho = document.save(saida)
    relatorio = assess(context)

    print(f"\n=== TCC em LaTeX gerado: {caminho} ===")
    print(
        f"  figuras: {document.total_figure_count} | tabelas: {document.total_table_count} | "
        f"listagens: {document.listing_count} | referências: {n_referencias}"
    )
    print("\n--- prontidão ---")
    print(relatorio.render())
    print("\n  Para compilar (exige distribuição TeX):")
    print(f"    pdflatex -output-directory {caminho.parent} {caminho}")
    if relatorio.blocking and args.strict:
        raise SystemExit(
            "Documento gerado, mas com figuras obsoletas. Rode as etapas 9 e 10 e gere de novo."
        )
    return len(relatorio.pending)


if __name__ == "__main__":
    raise SystemExit(0 if main() >= 0 else 1)

"""Constrói e verifica a bibliografia do trabalho.

Lê as tabelas de referência dos relatórios de pesquisa em ``docs/research/``, resolve
cada DOI contra o Crossref (com recuo para o DataCite, que cobre preprints), e grava:

- ``docs/bibliography/references.json`` — CSL-JSON, a **fonte** da bibliografia;
- ``docs/references.bib`` — BibTeX derivado, nunca editado à mão;
- ``docs/bibliography/verification-report.md`` — a prova de que cada entrada resolveu.

O script termina com código diferente de zero se alguma referência ficar em
``unresolved`` ou ``conflict``. A ausência do relatório é a ausência da prova.

Uso
---
    python scripts/bibliography/build_bibliography.py [--no-network]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from egfr_qsar.bibliography.registry import (
    Reference,
    deduplicate_by_doi,
    load_references,
    to_bibtex,
    to_csl_json,
    verify_doi,
)
from egfr_qsar.utils.io import ensure_dir
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def write_report(references: list[Reference], path: Path) -> tuple[int, int]:
    """Grava o relatório de verificação e devolve ``(citáveis, bloqueadas)``."""
    counts = Counter(r.status for r in references)
    blocked = [r for r in references if not r.is_citable()]

    lines = [
        "# Relatório de verificação da bibliografia",
        "",
        f"**Gerado em:** {time.strftime('%Y-%m-%d %H:%M')}  ",
        f"**Entradas:** {len(references)}  ",
        "**Método:** cada DOI foi resolvido contra `api.crossref.org` (com recuo para "
        "`api.datacite.org`), conferindo título e primeiro autor. Entradas sem DOI "
        "registrado — periódicos como JMLR e PMLR não emitem — são marcadas `no_doi` e "
        "foram conferidas na página oficial da publicação.",
        "",
        "## Resumo por estado",
        "",
        "| Estado | Entradas | Citável |",
        "|---|---:|---|",
    ]
    citable_states = {"verified": "sim", "no_doi": "sim", "library": "sim"}
    for status, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{status}` | {count} | {citable_states.get(status, '**não**')} |")

    if blocked:
        lines += [
            "",
            "## Entradas bloqueadas",
            "",
            "Estas **não podem ser citadas** enquanto não forem reconciliadas. Onde o "
            "registro externo diverge do que se supunha, o registro externo vence.",
            "",
            "| Chave | Estado | DOI | Observação |",
            "|---|---|---|---|",
        ]
        for reference in blocked:
            lines.append(
                f"| `{reference.key}` | {reference.status} | `{reference.doi or '—'}` | "
                f"{reference.note} |"
            )

    lines += [
        "",
        "## Entradas verificadas",
        "",
        "| Chave | Ano | Primeiro autor (registro) | DOI | Verificado em |",
        "|---|---|---|---|---|",
    ]
    for reference in sorted(references, key=lambda r: r.key):
        if not reference.is_citable():
            continue
        lines.append(
            f"| `{reference.key}` | {reference.year} | "
            f"{reference.verified_first_author or '—'} | `{reference.doi or '—'}` | "
            f"{reference.verified_at or '—'} |"
        )

    ensure_dir(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(references) - len(blocked), len(blocked)


def main() -> int:
    """Constrói a bibliografia e devolve o código de saída do gate."""
    parser = argparse.ArgumentParser(description="Construção e verificação da bibliografia.")
    parser.add_argument("--research-dir", default="docs/research")
    parser.add_argument("--csl-json", default="docs/bibliography/references.json")
    parser.add_argument("--bibtex", default="docs/references.bib")
    parser.add_argument("--report", default="docs/bibliography/verification-report.md")
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="Reaproveita o estado de verificação já gravado, sem consultar as APIs.",
    )
    args = parser.parse_args()

    research_files = sorted(Path(args.research_dir).glob("*.md"))
    references = load_references(list(research_files))
    if not references:
        logger.error("Nenhuma referência extraída de %s.", args.research_dir)
        return 1

    cache_path = Path(args.csl_json).with_name("verification-cache.json")
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    for index, reference in enumerate(references, start=1):
        cached = cache.get(reference.key)
        if cached and (args.no_network or cached.get("doi") == reference.doi):
            reference.status = cached.get("status", reference.status)
            reference.verified_title = cached.get("verified_title", "")
            reference.verified_first_author = cached.get("verified_first_author", "")
            reference.verified_authors = [(a[0], a[1]) for a in cached.get("verified_authors", [])]
            reference.verified_at = cached.get("verified_at", "")
            reference.note = cached.get("note", "")
            continue
        if args.no_network:
            reference.status = "unresolved"
            reference.note = "sem verificação em cache e rede desativada"
            continue
        verify_doi(reference)
        if index % 20 == 0:
            logger.info("  %d/%d referências verificadas...", index, len(references))

    cache = {
        r.key: {
            "doi": r.doi,
            "status": r.status,
            "verified_title": r.verified_title,
            "verified_first_author": r.verified_first_author,
            "verified_authors": [list(a) for a in r.verified_authors],
            "verified_at": r.verified_at,
            "note": r.note,
        }
        for r in references
    }
    ensure_dir(cache_path).write_text(
        json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8"
    )

    # A fusão ocorre depois da verificação: só é possível saber que duas chaves são a
    # mesma obra depois de os dois DOI resolverem.
    references, aliases = deduplicate_by_doi(references)
    if aliases:
        ensure_dir(Path(args.csl_json).with_name("key-aliases.json")).write_text(
            json.dumps(aliases, indent=1, ensure_ascii=False), encoding="utf-8"
        )

    csl_path = ensure_dir(Path(args.csl_json))
    csl_path.write_text(
        json.dumps(to_csl_json(references), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ensure_dir(Path(args.bibtex)).write_text(to_bibtex(references), encoding="utf-8")
    citable, blocked = write_report(references, Path(args.report))

    counts = Counter(r.status for r in references)
    print("\n=== Gate de verificação da bibliografia ===")
    for status, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {status:12s} {count:4d}")
    print(f"\n  citáveis: {citable}   bloqueadas: {blocked}")
    print(f"  CSL-JSON: {csl_path}")
    print(f"  BibTeX:   {args.bibtex}")
    print(f"  Relatório: {args.report}")

    if blocked:
        print("\nO gate REPROVOU: há referências não resolvidas ou em conflito.")
        for reference in references:
            if not reference.is_citable():
                print(f"  - {reference.key}: {reference.status} — {reference.note}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

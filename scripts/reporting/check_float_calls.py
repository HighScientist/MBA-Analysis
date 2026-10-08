"""Confere que toda figura e tabela é chamada no parágrafo que a antecede.

O sistema de TCCs do MBA alerta quando "Figura N é chamada no texto, mas não no parágrafo
imediatamente anterior à sua inserção". A regra é verificável sobre o ``.docx``: para cada
legenda, o último parágrafo de texto antes do objeto precisa conter o seu número.

Uso
---
    python scripts/reporting/check_float_calls.py [documento.docx ...]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import docx

from egfr_qsar.utils.config import load_config

_CAPTION = re.compile(r"^(Figura|Tabela) (\d+)\.")


def audit(path: Path) -> list[str]:
    """Devolve os problemas de um documento, um por figura ou tabela mal chamada."""
    paragraphs = docx.Document(str(path)).paragraphs
    stop = next((i for i, p in enumerate(paragraphs) if p.text.strip() == "Referências"), None)
    body = paragraphs[: stop if stop is not None else len(paragraphs)]
    problems: list[str] = []
    for index, paragraph in enumerate(body):
        found = _CAPTION.match(paragraph.text.strip())
        if not found:
            continue
        kind, number = found.group(1), found.group(2)
        previous = index - 1
        while previous >= 0 and (
            not body[previous].text.strip()
            or body[previous]._p.xpath(".//pic:pic")  # noqa: SLF001
            or _CAPTION.match(body[previous].text.strip())
            or body[previous].text.strip().startswith(("Fonte:", "Nota:"))
        ):
            previous -= 1
        text = body[previous].text if previous >= 0 else ""
        if not re.search(rf"\b{kind} {number}\b", text):
            problems.append(f"{kind} {number} não é chamada no parágrafo anterior ({text[:70]!r})")
    return problems


def main() -> int:
    """Audita os documentos dados, ou os dois TCC configurados."""
    cfg = load_config("config/config.yaml")
    targets = [Path(a) for a in sys.argv[1:]] or [
        Path(cfg.reporting["tcc"]["output"]),
        Path(cfg.reporting["tcc_generic"]["output"]),
    ]
    total = 0
    for target in targets:
        problems = audit(target)
        total += len(problems)
        print(f"=== {target.name}: {len(problems)} chamada(s) fora do parágrafo anterior ===")
        for problem in problems:
            print(f"  {problem}")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())

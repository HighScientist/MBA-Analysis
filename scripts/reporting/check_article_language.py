"""Varredura de português residual no manuscrito em inglês.

O artigo e o TCC compartilham o mesmo contexto de resultados, e é por ali que o português
vaza para o manuscrito: uma frase pronta, um rótulo de tabela, um separador decimal por
vírgula. Nenhum desses defeitos aparece em revisão de código — só na leitura do ``.docx``
final, que é justamente o artefato que ninguém relê inteiro antes de submeter.

Este script lê o documento gravado e reprova quando encontra:

* palavras funcionais do português (``não``, ``com``, ``sobre``, ``partição``…);
* números com vírgula decimal (``0,784``), que num texto anglófono leem-se como milhar;
* o conector ``e`` no lugar de ``and`` em citação de dois autores;
* ``DOI: sem`` ou ``https://doi.org/sem``, resquício de referência sem identificador.

Uso
---
    python scripts/reporting/check_article_language.py [--document reports/article.docx]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document

from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.logging import configure_console, get_logger

logger = get_logger(__name__)

#: Palavras que só existem em português e que não aparecem em nome próprio nem em termo
#: técnico legítimo do manuscrito. A lista é deliberadamente curta e específica: um
#: detector genérico de idioma acusaria "Piracicaba" e "São Paulo", que devem ficar.
PORTUGUESE_WORDS: tuple[str, ...] = (
    "não",
    "nao",
    "são",
    "sim",
    "partição",
    "esqueleto",
    "combinações",
    "unidades",
    "aleatória",
    "conformação",
    "peso molecular",
    "lipofilicidade",
    "referências",
    "triviais",
    "cumulativo",
    "aprovados",
    "domínio",
    "interseção",
    "quimiotipo",
    "biblioteca",
    "padronização",
    "estrutura",
    "filtro",
    "etapa",
    "critério",
    "pendente",
    # Vocabulário que vazou dentro de célula de tabela, onde a lista original não pegava.
    "similaridade",
    "média",
    "máximo",
    "treino",
    "vizinhos",
    "conjunção",
    "novidade",
    "antagônicas",
)

#: Letras que só o português usa entre os idiomas presentes no documento. Nomes próprios
#: de autores trazem acento agudo, grave, circunflexo e trema — "Cáceres", "Félix",
#: "Schütt", "Jänne" —, mas não til em vogal nem cedilha. A regra pega qualquer palavra
#: portuguesa que a lista de vocabulário não anteveja, que foi exatamente como
#: "similaridade média aos 5 vizinhos" chegou a uma tabela do manuscrito em inglês.
PORTUGUESE_LETTERS = re.compile(r"[ãõç]", re.IGNORECASE)

#: Vírgula decimal em texto anglófono. Detectar apenas ``dígito, vírgula, dígito``
#: acusaria ``9,074`` — milhar legítimo — e ``1,2,4-triazol``, que é nome químico. O
#: que não existe em inglês é um grupo de milhar começando por zero isolado, nem um
#: grupo com quatro ou mais dígitos: essas são exatamente as formas de ``0,784`` e
#: ``0,3372``, que é o defeito procurado.
DECIMAL_COMMA = re.compile(r"(?<![\d.])0,\d+|\d,\d{4,}")

#: Nomes próprios que contêm palavra da lista e não devem ser acusados.
ALLOWED_PHRASES: tuple[str, ...] = (
    "são paulo",
    "escola superior de agricultura",
    "luiz de queiroz",
    # Endereço institucional do autor correspondente, exigido pelo periódico.
    "ribeirão preto",
    "diagnósticos moleculares",
    "universidade de são paulo",
)

#: Citação com conector português entre dois sobrenomes.
PT_CITATION = re.compile(r"\b[A-Z][a-zà-ú]+ e [A-Z][a-zà-ú]+,\s*\d{4}")

#: Identificador ausente escrito por extenso.
BROKEN_DOI = re.compile(r"(?:DOI:\s*(?:sem|—)|doi\.org/(?:sem|—))")


def document_lines(path: Path) -> list[str]:
    """Extrai todo o texto do documento, parágrafos e células de tabela.

    Parameters
    ----------
    path : Path
        Caminho do ``.docx``.

    Returns
    -------
    list[str]
        Linhas de texto, na ordem em que aparecem.
    """
    document = Document(str(path))
    lines = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            lines.extend(cell.text for cell in row.cells if cell.text.strip())
    return lines


def scan(lines: list[str]) -> list[tuple[str, str]]:
    """Devolve as ocorrências suspeitas como pares ``(motivo, trecho)``."""
    findings: list[tuple[str, str]] = []
    for line in lines:
        lowered = line.lower()
        for phrase in ALLOWED_PHRASES:
            lowered = lowered.replace(phrase, "")
        for word in PORTUGUESE_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", lowered):
                findings.append((f"palavra em português: '{word}'", line.strip()[:160]))
                break
        achado = PORTUGUESE_LETTERS.search(lowered)
        if achado:
            termo = next(
                (t for t in lowered.split() if PORTUGUESE_LETTERS.search(t)), achado.group(0)
            )
            findings.append((f"grafia portuguesa: '{termo}'", line.strip()[:160]))
        if DECIMAL_COMMA.search(line):
            findings.append(("vírgula decimal", line.strip()[:160]))
        if PT_CITATION.search(line):
            findings.append(("citação com conector 'e'", line.strip()[:160]))
        if BROKEN_DOI.search(line):
            findings.append(("identificador ausente escrito por extenso", line.strip()[:160]))
    return findings


def main() -> int:
    """Varre o manuscrito e devolve a quantidade de ocorrências encontradas."""
    configure_console()
    parser = argparse.ArgumentParser(description="Português residual no manuscrito em inglês.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--document", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    path = Path(args.document or cfg.reporting["article"]["output"])
    if not path.is_file():
        logger.error("Manuscrito ausente: %s. Rode scripts/reporting/build_article.py.", path)
        return 0

    findings = scan(document_lines(path))
    if not findings:
        print(f"=== {path.name}: sem português residual ===")
        return 0

    print(f"=== {path.name}: {len(findings)} ocorrência(s) ===")
    for reason, excerpt in findings:
        print(f"  [{reason}] {excerpt}")
    return len(findings)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

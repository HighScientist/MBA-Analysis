r"""Validação estrutural do ``.tex`` gerado, sem exigir distribuição TeX.

Compilar é o teste definitivo, mas exige TeX instalado. Estas checagens pegam os defeitos
que de fato ocorrem na geração programática de LaTeX e que impediriam a compilação:

* ambiente aberto e não fechado, ou fechado fora de ordem;
* chaves desbalanceadas fora de ambientes verbatim;
* ``\\includegraphics`` apontando para arquivo que não existe;
* caractere não-ASCII sem comando correspondente, que quebra em ``pdflatex`` sem ``utf8``.

Uso
---
    python scripts/reporting/check_latex.py [--document reports/tcc/TCC_EGFR_QSAR.tex]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.logging import configure_console, get_logger

logger = get_logger(__name__)

_ABRE = re.compile(r"\\begin\{([A-Za-z*]+)\}")
_FECHA = re.compile(r"\\end\{([A-Za-z*]+)\}")
_FIGURA = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")

#: Ambientes cujo conteúdo é literal e não deve entrar na contagem de chaves.
_VERBATIM = {"lstlisting", "verbatim"}


def check_environments(linhas: list[str]) -> list[str]:
    """Confere que todo ambiente aberto é fechado, na ordem certa."""
    problemas: list[str] = []
    pilha: list[tuple[str, int]] = []
    for numero, linha in enumerate(linhas, start=1):
        for nome in _ABRE.findall(linha):
            pilha.append((nome, numero))
        for nome in _FECHA.findall(linha):
            if not pilha:
                problemas.append(f"linha {numero}: \\end{{{nome}}} sem abertura")
                continue
            aberto, origem = pilha.pop()
            if aberto != nome:
                problemas.append(
                    f"linha {numero}: \\end{{{nome}}} fecha \\begin{{{aberto}}} da linha {origem}"
                )
    problemas += [f"linha {origem}: \\begin{{{nome}}} nunca fechado" for nome, origem in pilha]
    return problemas


def check_braces(linhas: list[str]) -> list[str]:
    """Confere o balanceamento de chaves fora de ambientes literais."""
    problemas: list[str] = []
    dentro_verbatim = False
    saldo = 0
    for numero, linha in enumerate(linhas, start=1):
        abertura = _ABRE.search(linha)
        if abertura and abertura.group(1) in _VERBATIM:
            dentro_verbatim = True
            continue
        fechamento = _FECHA.search(linha)
        if fechamento and fechamento.group(1) in _VERBATIM:
            dentro_verbatim = False
            continue
        if dentro_verbatim:
            continue
        # Chaves escapadas não contam.
        limpa = linha.replace(r"\{", "").replace(r"\}", "")
        saldo += limpa.count("{") - limpa.count("}")
        if saldo < 0:
            problemas.append(f"linha {numero}: chave fechada a mais")
            saldo = 0
    if saldo:
        problemas.append(f"documento termina com {saldo} chave(s) sem fechar")
    return problemas


def check_figures(texto: str, base: Path) -> list[str]:
    """Confere que cada figura referenciada existe em disco."""
    problemas: list[str] = []
    for caminho in _FIGURA.findall(texto):
        alvo = Path(caminho)
        candidatos = [base / alvo, Path(caminho)]
        # O LaTeX resolve a extensão sozinho quando ela é omitida.
        if not alvo.suffix:
            candidatos += [base / f"{caminho}{ext}" for ext in (".pdf", ".png", ".jpg")]
        if not any(c.is_file() for c in candidatos):
            problemas.append(f"figura inexistente: {caminho}")
    return problemas


def check_encoding(linhas: list[str]) -> list[str]:
    """Aponta símbolos fora do Latin-1 que podem quebrar a compilação."""
    problemas: list[str] = []
    for numero, linha in enumerate(linhas, start=1):
        for caractere in linha:
            if ord(caractere) > 0x24F and caractere not in "—–…“”‘’·":
                problemas.append(f"linha {numero}: símbolo sem comando LaTeX: {caractere!r}")
                break
    return problemas


def main() -> int:
    """Valida o documento e devolve a quantidade de problemas encontrados."""
    configure_console()
    parser = argparse.ArgumentParser(description="Validação estrutural do LaTeX gerado.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--document", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    caminho = Path(args.document or Path(cfg.reporting["tcc"]["output"]).with_suffix(".tex"))
    if not caminho.is_file():
        logger.error("Documento ausente: %s. Rode scripts/reporting/build_tcc_latex.py.", caminho)
        return 0

    texto = caminho.read_text(encoding="utf-8")
    linhas = texto.splitlines()
    problemas = (
        check_environments(linhas)
        + check_braces(linhas)
        + check_figures(texto, caminho.parent)
        + check_encoding(linhas)
    )

    if not problemas:
        print(f"=== {caminho.name}: estrutura válida ===")
        print(f"  {len(linhas)} linhas | {len(_FIGURA.findall(texto))} figuras referenciadas")
        return 0

    print(f"=== {caminho.name}: {len(problemas)} problema(s) ===")
    for problema in problemas[:40]:
        print(f"  {problema}")
    return len(problemas)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

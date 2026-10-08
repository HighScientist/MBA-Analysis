"""Produz os PDF de entrega: o do ``.docx``, pelo Word, e o do ``.tex``, pelo pdfLaTeX.

Compilar é o único teste definitivo do LaTeX gerado. A validação estrutural de
``check_latex.py`` pega ambiente desbalanceado e figura inexistente, mas não pega o que
só aparece no compilador — e o primeiro defeito real encontrado aqui foi exatamente
desses: o pacote ``listings`` copia os bytes do arquivo sem decodificar, e a primeira
letra acentuada dentro de uma listagem de código derrubava a compilação inteira. Nenhuma
checagem sobre o texto do ``.tex`` veria isso.

Por isso este passo existe como etapa do harness, e não como comando que alguém digita
uma vez: um defeito que só o compilador vê precisa de um portão que chame o compilador.

Os dois caminhos são independentes e cada um falha por conta própria:

* **Word**, por automação local, converte o ``.docx`` — é o PDF que vai para a entrega,
  porque é o documento avaliado contra o Manual;
* **pdfLaTeX** compila o ``.tex`` em duas passadas, necessárias para as referências
  internas estabilizarem.

Uso
---
    python scripts/reporting/export_pdf.py [--only docx|tex]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.logging import configure_console, get_logger

logger = get_logger(__name__)

#: Locais onde o pdfLaTeX costuma ficar quando o MiKTeX é instalado no escopo do usuário
#: e o PATH da sessão ainda não foi recarregado.
_CANDIDATOS_PDFLATEX = (
    r"%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe",
    r"%PROGRAMFILES%\MiKTeX\miktex\bin\x64\pdflatex.exe",
    r"%PROGRAMFILES%\texlive\2025\bin\windows\pdflatex.exe",
)

_POWERSHELL_WORD = r"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $null
try {
    $doc = $word.Documents.Open('%%ENTRADA%%', $false, $true)
    # 17 = wdFormatPDF
    $doc.SaveAs([ref]'%%SAIDA%%', [ref]17)
} finally {
    if ($doc) { $doc.Close($false) }
    $word.Quit()
}
"""


_POWERSHELL_POWERPOINT = r"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$deck = $null
try {
    # O PowerPoint recusa abrir com a janela oculta; abrir sem janela (msoFalse) é o
    # equivalente suportado, e `WithWindow:=$false` é o que evita a janela piscar.
    $deck = $app.Presentations.Open('%%ENTRADA%%', $true, $false, $false)
    # 32 = ppSaveAsPDF. O 2 da enumeração é um formato do PowerPoint 95, que a versão
    # atual recusa — e a mensagem de erro não diz "constante errada", diz que não dá para
    # salvar como PowerPoint 95.
    $deck.SaveAs('%%SAIDA%%', 32)
} finally {
    if ($deck) { $deck.Close() }
    $app.Quit()
}
"""


def export_pptx(entrada: Path, saida: Path) -> bool:
    """Converte a apresentação em PDF pelo PowerPoint.

    O Manual pede o upload da apresentação **em PDF**, de modo que o ``.pptx`` sozinho não
    é entrega completa.
    """
    if shutil.which("powershell") is None:
        logger.error("PowerShell indisponível; o PDF da apresentação não pôde ser gerado.")
        return False
    script = _POWERSHELL_POWERPOINT.replace("%%ENTRADA%%", str(entrada.resolve())).replace(
        "%%SAIDA%%", str(saida.resolve())
    )
    with tempfile.TemporaryDirectory() as temporario:
        arquivo = Path(temporario) / "exportar_deck.ps1"
        arquivo.write_text(script, encoding="utf-8-sig")
        processo = subprocess.run(  # noqa: S603 — script gerado aqui, sem entrada externa
            ["powershell", "-NonInteractive", "-NoProfile", "-File", str(arquivo)],
            capture_output=True,
            check=False,
            timeout=900,
        )
    if processo.returncode != 0:
        logger.error(
            "PowerPoint falhou ao exportar: %s",
            processo.stderr.decode("utf-8", "replace")[:300],
        )
        return False
    return saida.is_file()


def find_pdflatex() -> str | None:
    """Localiza o ``pdflatex``, no PATH ou nos locais usuais de instalação."""
    encontrado = shutil.which("pdflatex")
    if encontrado:
        return encontrado
    for bruto in _CANDIDATOS_PDFLATEX:
        caminho = Path(os.path.expandvars(bruto))
        if caminho.is_file():
            return str(caminho)
    return None


def export_docx(entrada: Path, saida: Path) -> bool:
    """Converte o ``.docx`` em PDF pelo Word. Devolve se conseguiu."""
    if shutil.which("powershell") is None:
        logger.error("PowerShell indisponível; o PDF do .docx não pôde ser gerado.")
        return False
    script = _POWERSHELL_WORD.replace("%%ENTRADA%%", str(entrada.resolve())).replace(
        "%%SAIDA%%", str(saida.resolve())
    )
    with tempfile.TemporaryDirectory() as temporario:
        arquivo = Path(temporario) / "exportar.ps1"
        # UTF-8 com BOM: o Windows PowerShell 5.1 lê arquivo sem BOM na página ANSI, e os
        # caminhos deste projeto têm acento.
        arquivo.write_text(script, encoding="utf-8-sig")
        processo = subprocess.run(  # noqa: S603 — script gerado aqui, sem entrada externa
            ["powershell", "-NonInteractive", "-NoProfile", "-File", str(arquivo)],
            capture_output=True,
            check=False,
            timeout=900,
        )
    if processo.returncode != 0:
        logger.error(
            "Word falhou ao exportar: %s", processo.stderr.decode("utf-8", "replace")[:300]
        )
        return False
    return saida.is_file()


def compile_tex(entrada: Path, executavel: str) -> tuple[bool, list[str]]:
    """Compila o ``.tex`` em duas passadas. Devolve o sucesso e os erros do log.

    Duas passadas porque a numeração de página do cabeçalho e as referências internas só
    estabilizam na segunda. O código de saída do ``pdflatex`` não é confiável sozinho —
    ele reclama de avisos —, de modo que o veredito vem do PDF ter sido escrito e de o log
    não conter linha de erro.
    """
    destino = entrada.parent
    for passada in (1, 2):
        processo = subprocess.run(  # noqa: S603 — executável resolvido em disco
            [
                executavel,
                "-interaction=nonstopmode",
                f"-output-directory={destino}",
                str(entrada),
            ],
            capture_output=True,
            check=False,
            timeout=1800,
        )
        logger.info("pdflatex, passada %d: código %d.", passada, processo.returncode)

    log = entrada.with_suffix(".log")
    erros: list[str] = []
    if log.is_file():
        for linha in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if linha.startswith("! ") or "Fatal error" in linha:
                erros.append(linha.strip())
    pdf = entrada.with_suffix(".pdf")
    return pdf.is_file() and not erros, erros


def count_pages(pdf: Path) -> int:
    """Conta as páginas de um PDF sem dependência externa.

    Varrer o arquivo por ``/Type /Page`` funciona no PDF do pdfTeX e **falha em silêncio**
    no do Word, que guarda os objetos de página dentro de fluxos comprimidos: a contagem
    dava zero, um número errado com cara de número. A fonte confiável é o ``/Count`` da
    raiz da árvore de páginas, que os dois produtores escrevem em claro.
    """
    import re

    bruto = pdf.read_bytes()
    contagens = [int(n) for n in re.findall(rb"/Count\s+(\d+)", bruto)]
    if contagens:
        # A raiz da árvore de páginas é a maior contagem; nós internos contam subárvores.
        return max(contagens)
    return len(re.findall(rb"/Type\s*/Page(?![s/\w])", bruto))


def main() -> int:
    """Gera os PDF pedidos e devolve a quantidade de falhas."""
    configure_console()
    parser = argparse.ArgumentParser(description="Exportação dos PDF de entrega.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--only", choices=("docx", "tex"), default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    docx = Path(cfg.reporting["tcc"]["output"])
    tex = docx.with_suffix(".tex")
    limite = int(cfg.reporting["tcc"]["max_pages"])
    falhas = 0

    if args.only != "tex":
        if not docx.is_file():
            logger.error("Documento ausente: %s. Rode scripts/reporting/build_tcc.py.", docx)
            falhas += 1
        else:
            saida = docx.with_name(f"{docx.stem}_docx.pdf")
            if export_docx(docx, saida):
                paginas = count_pages(saida)
                print(f"=== PDF do .docx: {saida} ===")
                print(f"  {paginas} de {limite} páginas | gerado pelo Microsoft Word")
                # O limite do Manual vale sobre o arquivo entregue, e o arquivo entregue
                # é este PDF. Na versão conferida as duas contagens coincidem com a que o
                # Word reporta na tela, mas nada garante que coincidam sempre: a exportação
                # passa pelo driver de impressão, que decide quebras por conta própria.
                # Gatear aqui é gatear no artefato certo, coincidam ou não.
                if paginas > limite:
                    print(f"  ACIMA DO LIMITE do Manual ({limite} páginas).")
                    falhas += 1
            else:
                falhas += 1

    if args.only != "tex":
        generico = Path(cfg.reporting["tcc_generic"]["output"])
        if generico.is_file():
            saida = generico.with_name(f"{generico.stem}_docx.pdf")
            limite_generico = int(cfg.reporting["tcc_generic"]["max_pages"])
            if export_docx(generico, saida):
                paginas = count_pages(saida)
                print(f"\n=== PDF do .docx (template genérico): {saida} ===")
                print(f"  {paginas} de {limite_generico} páginas | gerado pelo Microsoft Word")
                if paginas > limite_generico:
                    print(f"  ACIMA DO LIMITE do Manual ({limite_generico} páginas).")
                    falhas += 1
            else:
                falhas += 1

    if args.only != "tex":
        artigo = Path(cfg.reporting["article"]["output"])
        if artigo.is_file():
            saida = artigo.with_suffix(".pdf")
            if export_docx(artigo, saida):
                # O artigo não responde ao limite do Manual: ele vai para periódico.
                print(f"\n=== PDF do artigo: {saida} ===")
                print(f"  {count_pages(saida)} páginas | gerado pelo Microsoft Word")
            else:
                falhas += 1
        else:
            logger.warning("Artigo ausente: %s.", artigo)

    if args.only != "tex":
        deck = Path(cfg.reporting["deck"]["output"])
        if deck.is_file():
            saida = deck.with_suffix(".pdf")
            if export_pptx(deck, saida):
                print(f"\n=== PDF da apresentação: {saida} ===")
                minutos = int(cfg.reporting["deck"].get("minutes", 20))
                paginas = count_pages(saida)
                print(f"  {paginas} slides | {minutos} minutos de defesa")
            else:
                falhas += 1
        else:
            logger.warning("Apresentação ausente: %s.", deck)

    if args.only != "docx":
        if not tex.is_file():
            logger.error("LaTeX ausente: %s. Rode scripts/reporting/build_tcc_latex.py.", tex)
            falhas += 1
        else:
            executavel = find_pdflatex()
            if executavel is None:
                logger.error(
                    "pdflatex não encontrado. Instale uma distribuição TeX (MiKTeX ou "
                    "TeX Live) — sem compilar, o .tex fica apenas validado na estrutura."
                )
                falhas += 1
            else:
                ok, erros = compile_tex(tex, executavel)
                if ok:
                    pdf = tex.with_suffix(".pdf")
                    paginas = count_pages(pdf)
                    print(f"\n=== PDF do .tex: {pdf} ===")
                    print(
                        f"  {paginas} de {limite} páginas | compilado por "
                        f"{Path(executavel).name}"
                    )
                    if paginas > limite:
                        print(f"  ACIMA DO LIMITE do Manual ({limite} páginas).")
                        falhas += 1
                else:
                    print(f"\n=== A compilação do LaTeX falhou ({len(erros)} erro(s)) ===")
                    for erro in erros[:10]:
                        print(f"  {erro}")
                    falhas += 1

    return falhas


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

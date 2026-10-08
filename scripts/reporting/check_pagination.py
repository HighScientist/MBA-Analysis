"""Confere os limites de página do Manual de TCC sobre o documento paginado.

O limite de 50 páginas é a única norma do Manual que **não pode ser verificada sobre o
arquivo**: a paginação não está no ``.docx``, ela é decidida pelo programa que renderiza.
``python-docx`` enxerga parágrafos, não páginas. Enquanto essa checagem não existiu, o
limite era uma norma que ninguém tinha medido — o documento podia cruzar as 50 páginas
numa geração qualquer e todos os outros gates continuariam verdes.

A contagem aqui vem de um renderizador real, acionado por automação local:

* **Microsoft Word**, via COM, que repagina e devolve ``wdStatisticPages``;
* **LibreOffice**, como alternativa, convertendo para PDF e contando as páginas.

Sem nenhum dos dois o script **falha**, em vez de passar. "Não verificado" não é
"aprovado", e foi justamente um gate desligado que já deixou número inválido chegar ao
documento neste projeto. Use ``--skip-if-unavailable`` para abrir mão da checagem de forma
explícita, num ambiente onde ela comprovadamente não pode rodar.

Uso
---
    python scripts/reporting/check_pagination.py
    python scripts/reporting/check_pagination.py --document reports/tcc/TCC_EGFR_QSAR.docx
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.logging import configure_console, get_logger

logger = get_logger(__name__)

#: Script que abre o documento no Word, repagina e devolve as estatísticas em JSON.
#: ``ComputeStatistics(2)`` é ``wdStatisticPages`` e ``Information(3)`` é
#: ``wdActiveEndPageNumber`` — a página onde um intervalo termina, que é como se mede o
#: comprimento de uma seção sem depender de quebras explícitas.
#:
#: Os marcadores usam ``%%…%%`` e não chaves: o script é cheio de blocos do PowerShell,
#: e ``str.format`` trataria cada um deles como campo de substituição.
_POWERSHELL = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$caminho = '%%DOCUMENTO%%'
$secoes  = '%%SECOES%%' -split '\|' | Where-Object { $_ -ne '' }
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $null
try {
    $doc = $word.Documents.Open($caminho, $false, $true)
    $doc.Repaginate()
    $resultado = @{
        paginas  = $doc.ComputeStatistics(2)
        palavras = $doc.ComputeStatistics(0)
        secoes   = @{}
    }
    # Uma passada só. Para cada título procurado guarda a sua página e a página do último
    # parágrafo com texto antes dele — que é onde a seção anterior de fato termina.
    #
    # "Com texto" exclui os parágrafos vazios que separam as seções e, principalmente, a
    # quebra de página com que cada seção se encerra: ela é um parágrafo, cai já na página
    # seguinte, e contá-la faz toda seção parecer uma página mais longa do que é.
    $paginaUltimoTexto = 1
    foreach ($p in $doc.Paragraphs) {
        $t = $p.Range.Text -replace "[`f`r`n]", ''
        $t = $t.Trim()
        if ($secoes -contains $t) {
            $resultado.secoes[$t]             = $p.Range.Information(3)
            $resultado.secoes[$t + '::antes'] = $paginaUltimoTexto
        }
        if ($t.Length -gt 0) {
            $paginaUltimoTexto = $p.Range.Information(3)
        }
    }
    $resultado | ConvertTo-Json -Compress -Depth 4
} finally {
    if ($doc) { $doc.Close($false) }
    $word.Quit()
}
"""


@dataclass(frozen=True)
class Pagination:
    """Resultado da paginação de um documento.

    Attributes
    ----------
    pages : int
        Total de páginas depois da repaginação.
    words : int
        Total de palavras contado pelo renderizador, que inclui tabelas e legendas.
    section_start_page : dict[str, int]
        Página em que cada seção procurada começa.
    renderer : str
        Nome do renderizador que produziu a contagem.
    """

    pages: int
    words: int
    section_start_page: dict[str, int]
    renderer: str


def paginate_with_word(document: Path, sections: list[str]) -> Pagination | None:
    """Pagina pelo Word, via COM. Devolve ``None`` se o Word não estiver disponível."""
    if shutil.which("powershell") is None:
        return None
    script = _POWERSHELL.replace("%%DOCUMENTO%%", str(document.resolve())).replace(
        "%%SECOES%%", "|".join(sections)
    )
    # O script vai para um arquivo em UTF-8 **com BOM**, e não pela linha de comando: os
    # títulos de seção têm acento, e o Windows PowerShell 5.1 lê um arquivo sem BOM na
    # página de código ANSI — "Considerações Iniciais" chegaria corrompido e a comparação
    # com o texto do parágrafo falharia em silêncio, devolvendo seção não encontrada.
    with tempfile.TemporaryDirectory() as temporario:
        arquivo = Path(temporario) / "paginacao.ps1"
        arquivo.write_text(script, encoding="utf-8-sig")
        processo = subprocess.run(  # noqa: S603 — script gerado aqui, sem entrada externa
            ["powershell", "-NonInteractive", "-NoProfile", "-File", str(arquivo)],
            capture_output=True,
            check=False,
            timeout=600,
        )
    if processo.returncode != 0:
        logger.debug("Word indisponível: %s", processo.stderr.decode("utf-8", "replace")[:200])
        return None
    saida = processo.stdout.decode("utf-8", "replace").strip()
    if not saida:
        return None
    dados = json.loads(saida)
    inicios = dados.get("secoes") or {}
    return Pagination(
        pages=int(dados["paginas"]),
        words=int(dados["palavras"]),
        section_start_page={str(k): int(v) for k, v in inicios.items()},
        renderer="Microsoft Word (COM)",
    )


def paginate_with_libreoffice(document: Path) -> Pagination | None:
    """Pagina convertendo para PDF pelo LibreOffice. Não mede seções.

    O caminho do LibreOffice existe para máquinas sem Word. Ele responde ao limite total,
    que é a norma que importa; o comprimento por seção fica sem verificação, e o relatório
    diz isso em vez de omitir.
    """
    executavel = shutil.which("soffice") or shutil.which("soffice.exe")
    if executavel is None:
        return None
    with tempfile.TemporaryDirectory() as temporario:
        processo = subprocess.run(  # noqa: S603 — executável resolvido pelo PATH
            [executavel, "--headless", "--convert-to", "pdf", "--outdir", temporario,
             str(document.resolve())],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
        )
        if processo.returncode != 0:
            logger.debug("LibreOffice falhou: %s", processo.stderr.strip()[:200])
            return None
        pdfs = list(Path(temporario).glob("*.pdf"))
        if not pdfs:
            return None
        bruto = pdfs[0].read_bytes()
        # O ``/Count`` da raiz da árvore de páginas, e não uma varredura por
        # ``/Type /Page``: produtores que guardam os objetos de página em fluxos
        # comprimidos devolvem zero nessa varredura — número errado com cara de número.
        contagens = [int(n) for n in re.findall(rb"/Count\s+(\d+)", bruto)]
        paginas = (
            max(contagens)
            if contagens
            else len(re.findall(rb"/Type\s*/Page(?![s/\w])", bruto))
        )
        if paginas <= 0:
            return None
    return Pagination(
        pages=paginas, words=0, section_start_page={}, renderer="LibreOffice (PDF)"
    )


def paginate(document: Path, sections: list[str]) -> Pagination | None:
    """Tenta cada renderizador disponível, na ordem de preferência."""
    return paginate_with_word(document, sections) or paginate_with_libreoffice(document)


def evaluate(
    pagination: Pagination,
    *,
    max_pages: int,
    first_section: str | None,
    next_section: str | None,
    first_section_max_pages: int | None,
) -> list[str]:
    """Compara a paginação medida com os limites do Manual."""
    problemas: list[str] = []
    if pagination.pages > max_pages:
        problemas.append(
            f"o documento tem {pagination.pages} páginas e o limite é {max_pages}"
        )
    if first_section and next_section and first_section_max_pages:
        extensao = section_span(pagination, first_section, next_section)
        if extensao is not None and extensao > first_section_max_pages:
            problemas.append(
                f'"{first_section}" ocupa {extensao} páginas e o limite é '
                f"{first_section_max_pages}"
            )
    return problemas


def section_span(pagination: Pagination, section: str, next_section: str) -> int | None:
    """Quantas páginas a seção ocupa, contando a primeira e a última.

    A última página da seção é a do parágrafo que antecede o título seguinte, e não a do
    próprio título: quando a seção seguinte começa numa página que a anterior já ocupava,
    a diferença entre os títulos conta uma página a menos do que o documento mostra.
    """
    inicio = pagination.section_start_page.get(section)
    fim = pagination.section_start_page.get(f"{next_section}::antes")
    if inicio is None or fim is None:
        return None
    return max(1, fim - inicio + 1)


def main() -> int:
    """Verifica o documento e devolve a quantidade de problemas encontrados."""
    configure_console()
    parser = argparse.ArgumentParser(description="Checagem dos limites de página do TCC.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--document", default=None)
    parser.add_argument(
        "--template",
        choices=("algoritmos", "generico"),
        default="algoritmos",
        help="Variante do template cujo limite de páginas conferir.",
    )
    parser.add_argument(
        "--skip-if-unavailable",
        action="store_true",
        help="não falhar quando nenhum renderizador estiver instalado",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcc = cfg.reporting["tcc_generic" if args.template == "generico" else "tcc"]
    caminho = Path(args.document or tcc["output"])
    if not caminho.is_file():
        logger.error("Documento ausente: %s. Rode scripts/reporting/build_tcc.py.", caminho)
        return 1

    secoes = list(tcc.get("sections") or [])
    primeira = secoes[0] if secoes else None
    seguinte = secoes[1] if len(secoes) > 1 else None
    procuradas = [s for s in (primeira, seguinte) if s]

    resultado = paginate(caminho, procuradas)
    if resultado is None:
        mensagem = (
            "Nenhum renderizador disponível (Word ou LibreOffice); a paginação não pôde "
            "ser medida. Não verificado não é aprovado."
        )
        if args.skip_if_unavailable:
            print(f"=== {caminho.name}: paginação NÃO VERIFICADA ===\n  {mensagem}")
            return 0
        logger.error(mensagem)
        return 1

    limite = int(tcc["max_pages"])
    problemas = evaluate(
        resultado,
        max_pages=limite,
        first_section=primeira,
        next_section=seguinte,
        first_section_max_pages=tcc.get("initial_considerations_max_pages"),
    )

    if problemas:
        print(f"=== {caminho.name}: {len(problemas)} problema(s) de paginação ===")
        for problema in problemas:
            print(f"  {problema}")
        return len(problemas)

    print(f"=== {caminho.name}: dentro dos limites de página ===")
    print(f"  {resultado.pages} de {limite} páginas | medido por {resultado.renderer}")
    # Esta é a repaginação de tela. Ela coincidiu com a do PDF exportado na versão
    # conferida, mas o arquivo entregue é o PDF, e é `export_pdf.py` que confere o limite
    # sobre ele — nada garante que o driver de impressão quebre as páginas igual.
    print("  (o limite também é conferido sobre o PDF entregue, em export_pdf.py)")
    if resultado.words:
        print(f"  {resultado.words} palavras")
    if primeira and seguinte and primeira in resultado.section_start_page:
        inicio = resultado.section_start_page[primeira]
        extensao = section_span(resultado, primeira, seguinte)
        limite_secao = tcc.get("initial_considerations_max_pages")
        sufixo = f" de {limite_secao} permitidas" if limite_secao else ""
        print(
            f'  "{primeira}": começa na página {inicio}, ocupa {extensao} página(s)'
            f"{sufixo}"
        )
    elif procuradas:
        print("  comprimento por seção não medido por este renderizador")
    return 0


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

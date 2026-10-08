"""Renderização do TCC em LaTeX, com as mesmas normas do documento em ``.docx``.

Este módulo expõe **a mesma interface** de :class:`~egfr_qsar.reporting.docx_norms.
TccDocument`. Isso não é coincidência de estilo: é o que permite que as mesmas funções de
conteúdo — ``write_abstract``, ``write_results`` e as demais — produzam os dois formatos
sem que o texto exista duas vezes. Duas cópias do texto divergem na primeira correção
aplicada a apenas uma delas, e a divergência não aparece em nenhum teste.

As normas traduzidas do manual da USP/Esalq:

- A4 retrato, margens de 2,5 cm nos quatro lados (``geometry``).
- Arial 11 preta. Em LaTeX, a família sem serifa padrão do ``helvet`` escalada para casar
  com o corpo 11; a Arial em si não é distribuída com o TeX.
- Espaçamento 1,5 no corpo, simples no resumo, tabelas, figuras e referências
  (``setspace``).
- Recuo de 1,25 cm na primeira linha, texto justificado.
- Títulos de seção em negrito, à esquerda, **sem numeração**.
- Tabelas com três linhas horizontais apenas (``booktabs``), sem bordas verticais.
- Figuras com legenda abaixo; fonte declarada logo em seguida.

A compilação exige uma distribuição TeX com ``pdflatex``; o gerador não a invoca, apenas
escreve o ``.tex`` e os caminhos das figuras.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from egfr_qsar.reporting.docx_norms import infer_numeric_columns, split_latin_runs

__all__ = ["LatexDocument", "escape_latex"]

#: Sequências que precisam de escape no corpo do texto LaTeX.
_ESCAPES: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

#: Símbolos que aparecem no texto científico e têm comando próprio em modo matemático.
_SIMBOLOS: dict[str, str] = {
    "≥": r"$\geq$",
    "≤": r"$\leq$",
    "±": r"$\pm$",
    "×": r"$\times$",
    "−": "-",
    "ρ": r"$\rho$",
    "σ": r"$\sigma$",
    "Δ": r"$\Delta$",
    "α": r"$\alpha$",
    "β": r"$\beta$",
    "²": r"\textsuperscript{2}",
    "³": r"\textsuperscript{3}",
    "⁻": r"\textsuperscript{-}",
    "⁰": r"\textsuperscript{0}",
    "¹": r"\textsuperscript{1}",
    "⁴": r"\textsuperscript{4}",
    "⁵": r"\textsuperscript{5}",
    "⁶": r"\textsuperscript{6}",
    "⁷": r"\textsuperscript{7}",
    "⁸": r"\textsuperscript{8}",
    "⁹": r"\textsuperscript{9}",
    "Å": r"\AA{}",
}


def escape_latex(text: str) -> str:
    """Torna um texto seguro para o LaTeX, preservando os símbolos científicos.

    A ordem importa: a barra invertida é substituída primeiro, senão os escapes gerados
    pelas substituições seguintes seriam eles próprios escapados.

    Parameters
    ----------
    text : str
        Texto de origem.

    Returns
    -------
    str
        Texto pronto para o corpo do documento.
    """
    # Normalização para NFC antes de tudo. Metadados externos trazem letras acentuadas
    # em forma decomposta — "Jänne" chega como `a` seguido de diérese combinante —, e o
    # `inputenc` do pdfLaTeX não trata marcas combinantes: a compilação falha numa linha
    # da lista de referências, longe de onde o problema foi introduzido.
    resultado = unicodedata.normalize("NFC", str(text))
    resultado = resultado.replace("\\", _ESCAPES["\\"])
    for bruto, escapado in _ESCAPES.items():
        if bruto == "\\":
            continue
        resultado = resultado.replace(bruto, escapado)
    for simbolo, comando in _SIMBOLOS.items():
        resultado = resultado.replace(simbolo, comando)
    return resultado


class LatexDocument:
    """Documento do TCC em LaTeX, com a mesma interface do gerador em ``.docx``.

    Parameters
    ----------
    course : str
        Nome do curso, usado no cabeçalho obrigatório.
    year : int
        Ano da defesa.
    resolver : CitationResolver | None, optional
        Resolvedor de marcadores ``[[chave]]``. Quando presente, todo texto passa por ele
        antes de ir para o documento.
    figures_relative_to : str | Path | None, optional
        Diretório a partir do qual os caminhos de figura são escritos. O ``.tex`` fica
        portátil se as figuras forem referenciadas por caminho relativo.
    """

    def __init__(
        self,
        course: str,
        year: int,
        resolver: Any = None,  # noqa: ANN401
        figures_relative_to: str | Path | None = None,
    ) -> None:
        self.course = course
        self.year = year
        self.resolver = resolver
        self.base = Path(figures_relative_to) if figures_relative_to else None
        self._corpo: list[str] = []
        self._figure_count = 0
        self._table_count = 0
        self._figure_total = 0
        self._table_total = 0
        self._listings = 0

    # -- utilitários internos ---------------------------------------------------------

    def _resolver_texto(self, texto: str) -> str:
        """Resolve marcadores de citação e escapa o resultado."""
        if self.resolver is not None and "[[" in texto:
            texto = self.resolver.resolve(texto)
        # Expressões em latim vão em itálico, como no documento em ``.docx``.
        return "".join(
            r"\textit{" + escape_latex(trecho) + "}" if latim else escape_latex(trecho)
            for trecho, latim in split_latin_runs(texto)
        )

    def _caminho_figura(self, caminho: str | Path) -> str:
        """Caminho da figura, relativo à raiz do documento quando possível."""
        alvo = Path(caminho)
        if self.base is not None:
            try:
                alvo = alvo.resolve().relative_to(self.base.resolve())
            except ValueError:
                alvo = alvo.resolve()
        # O LaTeX usa barra normal em qualquer plataforma.
        return str(alvo).replace("\\", "/")

    # -- interface compartilhada com o TccDocument ------------------------------------

    def title_page_field(
        self, text: str, *, bold: bool = False, size: int = 11, align: Any = None
    ) -> None:  # noqa: ANN401
        """Escreve uma linha da folha de rosto, em espaçamento simples e sem recuo."""
        conteudo = self._resolver_texto(text)
        if bold:
            conteudo = r"\textbf{" + conteudo + "}"
        tamanho = r"\small " if size <= 9 else ""
        alinhamento = "flushleft" if align == 0 else "center"
        self._corpo.append(
            f"\\begin{{{alinhamento}}}\n\\begin{{singlespace}}\n{tamanho}{conteudo}\n"
            f"\\end{{singlespace}}\n\\end{{{alinhamento}}}"
        )

    def _paragraph(
        self,
        text: str,
        *,
        bold: bool = False,
        align: Any = None,  # noqa: ANN401
        indent: float = 1.25,
        spacing: float = 1.5,
        size: int = 11,
    ) -> None:
        """Parágrafo com a formatação normativa aplicada."""
        conteudo = self._resolver_texto(text)
        if bold:
            conteudo = r"\textbf{" + conteudo + "}"
        recuo = "" if indent else r"\noindent "
        ambiente = "singlespace" if spacing <= 1.0 else "onehalfspace"
        if align == 0:
            conteudo = r"\raggedright " + conteudo
        self._corpo.append(f"\\begin{{{ambiente}}}\n{recuo}{conteudo}\n\\end{{{ambiente}}}")

    def mute(self, on: bool = True) -> None:
        """Mantém a interface do ``TccDocument``; a versão condensada só existe em ``.docx``."""
        if on:
            raise NotImplementedError("O modo mudo só existe no gerador de .docx.")

    def keywords(self, label: str, text: str) -> None:
        """Escreve as palavras-chave: rótulo em negrito, termos em texto corrido."""
        self._paragraph(f"{label} {text}", indent=0.0, spacing=1.0)

    def abstract(self, text: str, *, max_words: int = 250) -> None:
        """Escreve o resumo em parágrafo único, sem recuo e em espaçamento simples.

        Raises
        ------
        ValueError
            Se o resumo exceder o limite do manual.
        """
        n_palavras = len(re.findall(r"\S+", text))
        if n_palavras > max_words:
            raise ValueError(
                f"O resumo tem {n_palavras} palavras e o manual limita a {max_words} "
                f"(item 16.2). Excesso: {n_palavras - max_words} palavras."
            )
        self._paragraph(text, indent=0.0, spacing=1.0)

    def page_break(self) -> None:
        """Quebra de página."""
        self._corpo.append(r"\newpage")

    def section(self, title: str) -> None:
        """Título de seção: negrito, à esquerda, sem numeração.

        Apêndices e anexos reiniciam a numeração de figuras e tabelas (item 16.9).
        """
        if title.startswith(("Apêndice ", "Anexo ")):
            self._figure_count = 0
            self._table_count = 0
        self._corpo.append(
            "\\vspace{0.6\\baselineskip}\n\\noindent\\textbf{"
            + self._resolver_texto(title)
            + "}\n\\vspace{0.3\\baselineskip}"
        )

    def subsection(self, title: str) -> None:
        """Subtítulo: negrito, com recuo especial de 1,25 cm."""
        self._corpo.append(
            "\\vspace{0.4\\baselineskip}\n\\hspace*{1.25cm}\\textbf{"
            + self._resolver_texto(title)
            + "}\n\\vspace{0.2\\baselineskip}"
        )

    def body(self, text: str) -> None:
        """Parágrafo de texto corrido."""
        self._paragraph(text)

    def reference(self, text: str) -> None:
        """Entrada da lista de referências: sem recuo, espaçamento simples."""
        self._paragraph(text, indent=0.0, spacing=1.0)

    def figure(
        self,
        path: str | Path,
        caption: str,
        *,
        source: str = "",
        note: str | None = None,
        width_cm: float = 12.0,
    ) -> None:
        """Insere uma figura com legenda abaixo, precedida de ``Figura N.``.

        A assinatura espelha a de :meth:`TccDocument.figure`, ``note`` inclusive. As duas
        saídas rodam **as mesmas funções de conteúdo**, de modo que um parâmetro aceito por
        uma e não pela outra derruba a geração do LaTeX na primeira figura que o usar — foi
        o que aconteceu quando o diagrama de diferença crítica entrou com nota.
        """
        self._figure_count += 1
        self._figure_total += 1
        legenda = self._resolver_texto(caption)
        fonte = f"\n\\par\\noindent\\small Fonte: {escape_latex(source)}" if source else ""
        nota = (
            f"\n\\par\\noindent\\small Nota: {self._resolver_texto(note)}" if note else ""
        )
        self._corpo.append(
            "\\begin{figure}[htbp]\n\\centering\n"
            f"\\includegraphics[width={width_cm}cm]{{{self._caminho_figura(path)}}}\n"
            "\\begin{singlespace}\n\\small\n"
            f"\\par\\noindent Figura {self._figure_count}. {legenda}.{fonte}{nota}\n"
            "\\end{singlespace}\n\\end{figure}"
        )

    def table(
        self,
        frame: pd.DataFrame,
        caption: str,
        *,
        source: str = "",
        note: str = "",
        numeric_columns: set[str] | None = None,
    ) -> None:
        """Insere uma tabela com três linhas horizontais, sem bordas verticais."""
        self._table_count += 1
        self._table_total += 1
        numericas = infer_numeric_columns(frame, numeric_columns)
        alinhamentos = "".join("r" if c in numericas else "l" for c in frame.columns)
        cabecalho = " & ".join(escape_latex(str(c)) for c in frame.columns) + r" \\"
        linhas = [
            " & ".join(escape_latex(str(v)) for v in registro) + r" \\"
            for registro in frame.itertuples(index=False)
        ]
        rodape = []
        if note:
            rodape.append(r"\par\noindent\small Nota: " + escape_latex(note) + ".")
        if source:
            rodape.append(r"\par\noindent\small Fonte: " + escape_latex(source) + ".")
        self._corpo.append(
            "\\begin{table}[htbp]\n\\begin{singlespace}\n\\small\n"
            f"\\par\\noindent Tabela {self._table_count}. {self._resolver_texto(caption)}.\n"
            "\\par\\vspace{0.2\\baselineskip}\n"
            f"\\noindent\\begin{{tabular}}{{{alinhamentos}}}\n"
            "\\toprule\n"
            f"{cabecalho}\n\\midrule\n" + "\n".join(linhas) + "\n\\bottomrule\n"
            "\\end{tabular}\n" + "\n".join(rodape) + "\n\\end{singlespace}\n\\end{table}"
        )

    def code_listing(self, caption: str, code: str, *, size: int = 8) -> None:
        """Insere uma listagem de código em fonte monoespaçada."""
        self._listings += 1
        # Letras gregas dentro de `lstlisting` não têm tabela de impressão e quebram o
        # pdfLaTeX; no código elas só aparecem em comentários, e `Delta` as substitui.
        code = code.replace("Δ", "Delta ")
        self._corpo.append(
            "\\begin{singlespace}\n\\small\n"
            f"\\par\\noindent {self._resolver_texto(caption)}\n"
            "\\end{singlespace}\n"
            f"\\begin{{lstlisting}}[basicstyle=\\ttfamily\\fontsize{{{size}}}{{{size + 1}}}"
            "\\selectfont]\n" + code + "\n\\end{lstlisting}"
        )

    @property
    def figure_count(self) -> int:
        """Número da última figura da seção corrente (recomeça em cada apêndice)."""
        return self._figure_count

    @property
    def table_count(self) -> int:
        """Número da última tabela da seção corrente (recomeça em cada apêndice)."""
        return self._table_count

    @property
    def total_figure_count(self) -> int:
        """Figuras inseridas no documento inteiro."""
        return self._figure_total

    @property
    def total_table_count(self) -> int:
        """Tabelas inseridas no documento inteiro."""
        return self._table_total

    @property
    def listing_count(self) -> int:
        """Listagens de código inseridas até aqui."""
        return self._listings

    # -- gravação ---------------------------------------------------------------------

    def preamble(self) -> str:
        """Preâmbulo do documento, com as normas do manual."""
        return "\n".join(
            [
                r"\documentclass[11pt,a4paper]{article}",
                r"\usepackage[utf8]{inputenc}",
                r"\usepackage[T1]{fontenc}",
                r"\usepackage[brazilian]{babel}",
                r"\usepackage[margin=2.5cm]{geometry}",
                r"\usepackage{helvet}",
                r"\renewcommand{\familydefault}{\sfdefault}",
                r"\usepackage{setspace}",
                r"\usepackage{booktabs}",
                r"\usepackage{graphicx}",
                r"\usepackage{listings}",
                r"\usepackage{fancyhdr}",
                r"\usepackage{ragged2e}",
                "",
                r"% Recuo de 1,25 cm e texto justificado (item 15 do manual).",
                r"\setlength{\parindent}{1.25cm}",
                r"\setlength{\parskip}{0pt}",
                "",
                r"% Cabeçalho repetido em todas as páginas, em corpo 9.",
                r"\pagestyle{fancy}",
                r"\fancyhf{}",
                r"\renewcommand{\headrulewidth}{0pt}",
                r"\fancyhead[L]{\footnotesize Trabalho de Conclusão de Curso apresentado "
                f"para obtenção do título de especialista em {escape_latex(self.course)} "
                f"- {self.year}}}",
                r"\fancyfoot[C]{\footnotesize\thepage}",
                "",
                r"% O `listings` não lê UTF-8 sozinho: ele copia os bytes do arquivo e o",
                r"% `inputenc` reclama de sequência inválida na primeira letra acentuada",
                r"% dentro de uma listagem. O código deste trabalho tem comentários em",
                r"% português, de modo que isso é certeza, não risco. `extendedchars` liga o",
                r"% tratamento e a tabela `literate` diz como imprimir cada caractere.",
                r"\lstset{breaklines=true,columns=fullflexible,keepspaces=true,"
                r"showstringspaces=false,frame=none,extendedchars=true,inputencoding=utf8,"
                r"literate="
                r"{á}{{\'a}}1 {à}{{\`a}}1 {â}{{\^a}}1 {ã}{{\~a}}1 {ä}{{\"a}}1 "
                r"{é}{{\'e}}1 {ê}{{\^e}}1 {í}{{\'i}}1 {ó}{{\'o}}1 {ô}{{\^o}}1 "
                r"{õ}{{\~o}}1 {ú}{{\'u}}1 {ü}{{\"u}}1 {ç}{{\c c}}1 "
                r"{Á}{{\'A}}1 {À}{{\`A}}1 {Â}{{\^A}}1 {Ã}{{\~A}}1 "
                r"{É}{{\'E}}1 {Ê}{{\^E}}1 {Í}{{\'I}}1 {Ó}{{\'O}}1 {Ô}{{\^O}}1 "
                r"{Õ}{{\~O}}1 {Ú}{{\'U}}1 {Ç}{{\c C}}1 "
                r"{º}{{\textordmasculine}}1 {ª}{{\textordfeminine}}1 "
                r"{—}{{---}}1 {–}{{--}}1 {“}{{``}}1 {”}{{''}}1 {²}{{\textsuperscript{2}}}1}",
                "",
                r"% O cabeçalho de duas linhas não cabe na altura padrão, e o aviso do",
                r"% fancyhdr sai a cada página compilada.",
                r"\setlength{\headheight}{22pt}",
                r"\setlength{\headsep}{12pt}",
                "",
                r"\begin{document}",
                r"\onehalfspacing",
            ]
        )

    def save(self, path: str | Path) -> Path:
        """Grava o documento em ``.tex``.

        Parameters
        ----------
        path : str | Path
            Caminho de destino.

        Returns
        -------
        Path
            O caminho gravado.
        """
        destino = Path(path)
        destino.parent.mkdir(parents=True, exist_ok=True)
        conteudo = self.preamble() + "\n\n" + "\n\n".join(self._corpo) + "\n\n\\end{document}\n"
        destino.write_text(conteudo, encoding="utf-8")
        return destino

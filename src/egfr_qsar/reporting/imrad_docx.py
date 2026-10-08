"""Documento de artigo científico em IMRaD, para periódico de quimioinformática.

Um artigo não é um relatório com capítulos renomeados. IMRaD é uma estrutura
argumentativa em que cada seção responde a uma pergunta e só a ela:

===============  ======================================================  ==================
Seção            A pergunta que responde                                 Tempo verbal
===============  ======================================================  ==================
Introduction     Por que este problema importa, e o que ainda não se sabe Presente/passado
Methods          O que exatamente foi feito, em detalhe reproduzível      Passado, voz ativa
Results          O que foi observado — sem interpretar                    Passado
Discussion       O que isso significa, e onde falha                       Presente/passado
===============  ======================================================  ==================

Este módulo difere de :mod:`~egfr_qsar.reporting.docx_norms` em quase tudo o que é
formatação — o artigo usa numeração de seção, espaçamento duplo para revisão, linhas
numeradas — e o separa deliberadamente: as normas da USP/Esalq e as convenções de
periódico são requisitos distintos, e misturá-los produziria um documento que não
atende a nenhum dos dois.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

__all__ = ["ArticleDocument"]

FONT_NAME = "Times New Roman"
FONT_SIZE_PT = 12
LINE_SPACING = 2.0  # espaçamento duplo, como a maioria dos periódicos pede na submissão


class ArticleDocument:
    """Manuscrito em IMRaD com as convenções de submissão a periódico.

    Parameters
    ----------
    title : str
        Título declarativo, específico, sem abreviação não estabelecida.
    resolver : Any, optional
        Resolvedor de citações. Quando presente, todo texto passa por ele.
    line_numbers : bool, optional
        Numeração contínua de linhas, exigida por vários periódicos para revisão.
    """

    def __init__(self, title: str, resolver: Any = None, *, line_numbers: bool = True) -> None:  # noqa: ANN401
        self.document = Document()
        self.title = title
        self.resolver = resolver
        self._figure_count = 0
        self._table_count = 0
        self._section_count = 0
        self._subsection_count = 0
        self._configure(line_numbers=line_numbers)

    def _configure(self, *, line_numbers: bool) -> None:
        """Aplica página, estilo e numeração de linhas."""
        for section in self.document.sections:
            section.page_width = Cm(21.0)
            section.page_height = Cm(29.7)
            for attribute in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
                setattr(section, attribute, Cm(2.5))
            if line_numbers:
                # A numeração contínua de linhas é um requisito de submissão comum e
                # não existe na API do python-docx: precisa ir no XML da seção.
                properties = section._sectPr
                element = OxmlElement("w:lnNumType")
                element.set(qn("w:countBy"), "1")
                element.set(qn("w:restart"), "continuous")
                element.set(qn("w:distance"), "360")
                properties.append(element)

        style = self.document.styles["Normal"]
        style.font.name = FONT_NAME
        style.font.size = Pt(FONT_SIZE_PT)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
        style.paragraph_format.space_after = Pt(0)

    def _paragraph(
        self,
        text: str,
        *,
        bold: bool = False,
        italic: bool = False,
        align: Any = WD_ALIGN_PARAGRAPH.JUSTIFY,  # noqa: ANN401
        spacing: float = LINE_SPACING,
        size: int = FONT_SIZE_PT,
        indent: float = 0.0,
    ) -> Any:  # noqa: ANN401
        """Cria um parágrafo com a formatação de manuscrito."""
        if self.resolver is not None and "[[" in text:
            text = self.resolver.resolve(text)
        paragraph = self.document.add_paragraph()
        paragraph.alignment = align
        paragraph.paragraph_format.line_spacing = spacing
        paragraph.paragraph_format.space_after = Pt(6)
        if indent:
            paragraph.paragraph_format.first_line_indent = Cm(indent)
        run = paragraph.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.name = FONT_NAME
        run.font.size = Pt(size)
        return paragraph

    # -- estrutura ------------------------------------------------------------------

    def title_block(self, authors: str, affiliations: list[str], corresponding: str) -> None:
        """Escreve título, autores, afiliações e autor correspondente."""
        self._paragraph(
            self.title, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.5, size=14
        )
        self._paragraph(authors, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.5)
        for affiliation in affiliations:
            self._paragraph(affiliation, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0, size=10)
        self._paragraph(
            f"Corresponding author: {corresponding}" if corresponding else "",
            align=WD_ALIGN_PARAGRAPH.CENTER,
            spacing=1.0,
            size=10,
        )

    def section(self, title: str, *, numbered: bool = True) -> None:
        """Escreve um título de seção, numerado como é convenção em periódico."""
        if numbered:
            self._section_count += 1
            title = f"{self._section_count}. {title}"
        # Cada seção reinicia a contagem de subseções.
        self._subsection_count = 0
        self._paragraph(title, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.5)

    def subsection(self, title: str, *, numbered: bool = True) -> str:
        """Escreve um subtítulo e devolve o seu número, como ``"3.4"``.

        A numeração é **calculada**, não escrita à mão. Quando ela era digitada no texto,
        duas subseções de Resultados receberam o mesmo ``3.5`` e uma referência cruzada
        apontava para a seção errada — defeitos que nenhuma revisão de código pega e que
        voltam a aparecer na primeira subseção inserida no meio.

        Parameters
        ----------
        title : str
            Título sem número.
        numbered : bool, optional
            Quando ``False``, escreve o título como veio.

        Returns
        -------
        str
            Número atribuído, pronto para uma referência cruzada no texto.
        """
        numero = ""
        if numbered:
            self._subsection_count += 1
            numero = f"{self._section_count}.{self._subsection_count}"
            title = f"{numero} {title}"
        self._paragraph(title, bold=True, italic=True, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.5)
        return numero

    def body(self, text: str) -> None:
        """Escreve um parágrafo de texto corrido."""
        self._paragraph(text)

    def abstract(self, text: str, keywords: list[str], *, max_words: int = 250) -> None:
        """Escreve o resumo e as palavras-chave.

        Parameters
        ----------
        text : str
            Resumo. A sequência lógica é inegociável: contexto em uma frase, a lacuna,
            o que foi feito, **os números principais**, e o que isso permite.
        keywords : list[str]
            De cinco a oito termos, nenhum repetindo palavra do título — repetir
            desperdiça alcance de indexação.
        max_words : int, optional
            Limite de palavras.

        Raises
        ------
        ValueError
            Se o resumo exceder o limite ou uma palavra-chave repetir o título.
        """
        resolved = (
            self.resolver.resolve(text) if self.resolver is not None and "[[" in text else text
        )
        n_words = len(resolved.split())
        if n_words > max_words:
            raise ValueError(f"Abstract com {n_words} palavras; o limite é {max_words}.")

        title_words = {w.strip(",.:;").lower() for w in self.title.split() if len(w) > 4}
        repeated = [k for k in keywords if any(w.lower() in title_words for w in k.split())]
        if repeated:
            raise ValueError(
                "Palavras-chave repetem termos do título e desperdiçam alcance de "
                f"indexação: {repeated}"
            )

        self._paragraph("Abstract", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.5)
        self._paragraph(resolved, spacing=1.5)
        self._paragraph("Keywords: " + "; ".join(keywords), spacing=1.5)

    def statement(self, heading: str, text: str) -> None:
        """Escreve uma declaração obrigatória (dados, código, CRediT, conflito)."""
        self._paragraph(heading, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.5)
        self._paragraph(text, spacing=1.5)

    def figure_caption(self, caption: str) -> int:
        """Registra uma legenda de figura, agrupada ao final como pedem os periódicos."""
        self._figure_count += 1
        self._paragraph(f"Figure {self._figure_count}. {caption}", spacing=1.5)
        return self._figure_count

    def figure(self, image_path: str | Path, caption: str, *, width_cm: float = 15.0) -> int:
        """Insere uma figura com a legenda abaixo.

        Raises
        ------
        FileNotFoundError
            Se o arquivo da imagem não existir.
        """
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Figura não encontrada: {path}")
        self._figure_count += 1
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
        self._paragraph(f"Figure {self._figure_count}. {caption}", spacing=1.0, size=10)
        return self._figure_count

    def table(
        self,
        frame: Any,  # noqa: ANN401
        caption: str,
        *,
        note: str | None = None,
        number_label: str | None = None,
    ) -> int:
        """Insere uma tabela no estilo *booktabs*: três linhas horizontais apenas.

        Parameters
        ----------
        frame : Any
            Tabela a inserir.
        caption : str
            Legenda, sem o rótulo numérico.
        note : str | None, optional
            Nota de rodapé da tabela.
        number_label : str | None, optional
            Rótulo no lugar do número sequencial — ``"S1"`` produz ``Table S1``. Existe
            para as tabelas suplementares: elas eram citadas no texto como *Supplementary
            Table S1* e legendadas como *Table 6*, de modo que o leitor que procurasse a
            S1 encontrava uma tabela com outro nome. Tabelas com rótulo próprio não
            entram na contagem sequencial.

        Returns
        -------
        int
            Número sequencial atribuído, ou o corrente quando há rótulo próprio.
        """
        import pandas as pd

        if number_label is None:
            self._table_count += 1
            rotulo = str(self._table_count)
        else:
            rotulo = number_label
        self._paragraph(f"Table {rotulo}. {caption}", spacing=1.0, size=10)

        table = self.document.add_table(rows=len(frame) + 1, cols=len(frame.columns))
        table.autofit = True
        border = {"sz": 8}

        from egfr_qsar.reporting.docx_norms import _set_cell_border

        for column_index, name in enumerate(frame.columns):
            cell = table.cell(0, column_index)
            cell.text = str(name)
            _set_cell_border(cell, top=border, bottom=border, left=None, right=None)
        for row_index, (_, row) in enumerate(frame.iterrows(), start=1):
            for column_index, name in enumerate(frame.columns):
                cell = table.cell(row_index, column_index)
                value = row[name]
                cell.text = "" if pd.isna(value) else str(value)
                _set_cell_border(
                    cell,
                    top=None,
                    bottom=border if row_index == len(frame) else None,
                    left=None,
                    right=None,
                )
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.line_spacing = 1.0
                    for run in paragraph.runs:
                        run.font.name = FONT_NAME
                        run.font.size = Pt(10)

        if note:
            self._paragraph(f"Note: {note}", spacing=1.0, size=9)
        return self._table_count

    def page_break(self) -> None:
        """Insere uma quebra de página."""
        self.document.add_page_break()

    def save(self, path: str | Path) -> Path:
        """Grava o manuscrito."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.document.save(str(target))
        return target

    @property
    def figure_count(self) -> int:
        """Figuras inseridas até agora."""
        return self._figure_count

    @property
    def table_count(self) -> int:
        """Tabelas inseridas até agora."""
        return self._table_count

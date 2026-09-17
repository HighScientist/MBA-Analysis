"""Implementação das normas de formatação do Manual de TCC da USP/Esalq.

Este módulo traduz o manual em funções, de modo que o texto do trabalho nunca precise
saber de margens, recuos ou bordas. Cada regra implementada aqui vem de um item
específico do manual, e está anotada com ele — o que permite conferir a implementação
contra a fonte sem reler os dois documentos lado a lado.

Resumo das regras que o módulo garante (itens 15 e 16 do manual):

- A4 retrato, margens de 2,5 cm nos quatro lados, fonte Arial 11 preta.
- Paginação em algarismos arábicos, Arial 9, iniciada na folha de rosto.
- Cabeçalho repetido em todas as páginas.
- Texto justificado, com recuo de 1,25 cm na primeira linha de cada parágrafo —
  exceto no resumo e nas referências.
- Espaçamento 1,5 nas seções de texto corrido; simples na folha de rosto, no resumo,
  em figuras, tabelas, notas e referências.
- Títulos de seção em negrito, alinhados à esquerda, **sem numeração**.
- Subtítulos em negrito, com recuo especial de 1,25 cm.
- Tabelas com três linhas horizontais apenas — topo, sob o cabeçalho e base —, sem
  bordas internas ou externas, sem negrito e sem cor. Título acima; fonte abaixo.
- Figuras com legenda abaixo, precedida de "Figura N.", e fonte logo em seguida.
- Números de zero a dez por extenso, exceto quando seguidos de unidade; vírgula
  decimal e ponto de milhar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

__all__ = [
    "FONT_NAME",
    "MONO_FONT_NAME",
    "FONT_SIZE_PT",
    "SMALL_FONT_SIZE_PT",
    "MARGIN_CM",
    "INDENT_CM",
    "TccDocument",
    "format_number",
    "spell_number",
]

FONT_NAME = "Arial"
#: Fonte das listagens de código. O manual fixa Arial para o texto; código em fonte
#: proporcional perde o alinhamento de colunas, que é parte do que se está mostrando.
MONO_FONT_NAME = "Consolas"
#: Espaço não separável, usado para preservar a indentação das listagens.
_NBSP = " "
FONT_SIZE_PT = 11
SMALL_FONT_SIZE_PT = 9
MARGIN_CM = 2.5
INDENT_CM = 1.25
LINE_SPACING_BODY = 1.5
LINE_SPACING_COMPACT = 1.0

#: Números de zero a dez são grafados por extenso, exceto quando seguidos de unidade
#: (item 15, Tabela 6 do manual).
_SPELLED = (
    "zero",
    "um",
    "dois",
    "três",
    "quatro",
    "cinco",
    "seis",
    "sete",
    "oito",
    "nove",
    "dez",
)


def format_number(value: float, decimals: int = 2) -> str:
    """Formata um número com vírgula decimal e ponto de milhar.

    Parameters
    ----------
    value : float
        Valor a formatar.
    decimals : int, optional
        Casas decimais.

    Returns
    -------
    str
        Representação no padrão brasileiro exigido pelo manual.
    """
    if value != value:  # NaN
        return "—"
    text = f"{value:,.{decimals}f}"
    return text.replace(",", " ").replace(".", ",").replace(" ", ".")


def spell_number(value: int, *, followed_by_unit: bool = False) -> str:
    """Grafa por extenso os números de zero a dez, quando a norma exige.

    Parameters
    ----------
    value : int
        Número inteiro.
    followed_by_unit : bool, optional
        Se ``True``, o número é seguido de unidade e permanece em algarismo.

    Returns
    -------
    str
        Número por extenso ou em algarismo, conforme a regra.
    """
    if followed_by_unit or not 0 <= value <= 10:
        return format_number(value, decimals=0)
    return _SPELLED[value]


def _set_cell_border(cell: Any, **kwargs: Any) -> None:  # noqa: ANN401
    """Define as bordas de uma célula por manipulação direta do XML."""
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        spec = kwargs.get(edge)
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        if spec is None:
            element.set(qn("w:val"), "nil")
            continue
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), str(spec.get("sz", 6)))
        element.set(qn("w:color"), spec.get("color", "000000"))


class TccDocument:
    """Documento do TCC com as normas da USP/Esalq aplicadas.

    Parameters
    ----------
    course : str
        Nome do curso, usado no cabeçalho obrigatório.
    year : int
        Ano da defesa.
    logo : str | Path | None, optional
        Imagem do programa, inserida no canto superior direito do cabeçalho.
    """

    def __init__(
        self,
        course: str,
        year: int,
        logo: str | Path | None = None,
        resolver: Any = None,  # noqa: ANN401
    ) -> None:
        self.document = Document()
        self.course = course
        self.year = year
        self.logo = Path(logo) if logo else None
        # Resolvedor de citações. Quando presente, todo texto passa por ele antes de ir
        # para o documento, o que garante que nenhuma citação escrita à mão escape da
        # verificação de integridade contra a bibliografia.
        self.resolver = resolver
        self._figure_count = 0
        self._table_count = 0
        self._listings = 0
        self._configure_page()
        self._configure_styles()
        self._configure_header()
        self._configure_page_numbers()

    # -- configuração ------------------------------------------------------------

    def _configure_page(self) -> None:
        """Aplica A4 retrato e margens de 2,5 cm (item 15, Tabela 4)."""
        for section in self.document.sections:
            section.page_width = Cm(21.0)
            section.page_height = Cm(29.7)
            for attribute in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
                setattr(section, attribute, Cm(MARGIN_CM))
            section.header_distance = Cm(1.2)
            section.footer_distance = Cm(1.2)

    def _configure_styles(self) -> None:
        """Define Arial 11 preta como estilo normal do documento."""
        style = self.document.styles["Normal"]
        style.font.name = FONT_NAME
        style.font.size = Pt(FONT_SIZE_PT)
        style.font.color.rgb = RGBColor(0, 0, 0)
        # O Word exige que a fonte seja declarada também para o conjunto East Asian,
        # senão parte do texto cai em uma fonte substituta sem aviso.
        style.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
        style.paragraph_format.space_after = Pt(0)
        style.paragraph_format.space_before = Pt(0)

    def _configure_header(self) -> None:
        """Escreve o cabeçalho obrigatório, repetido em todas as páginas (item 16.1)."""
        header = self.document.sections[0].header
        paragraph = header.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.line_spacing = LINE_SPACING_COMPACT
        run = paragraph.add_run(
            "Trabalho de Conclusão de Curso apresentado para obtenção do título de "
            f"especialista em {self.course} - {self.year}"
        )
        run.font.name = FONT_NAME
        run.font.size = Pt(SMALL_FONT_SIZE_PT)

        if self.logo and self.logo.is_file():
            logo_paragraph = header.add_paragraph()
            logo_paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            logo_paragraph.add_run().add_picture(str(self.logo), width=Cm(3.5))

    def _configure_page_numbers(self) -> None:
        """Insere a paginação no rodapé, Arial 9, alinhada à direita (item 16.1)."""
        footer = self.document.sections[0].footer
        paragraph = footer.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = paragraph.add_run()
        run.font.name = FONT_NAME
        run.font.size = Pt(SMALL_FONT_SIZE_PT)
        # O número de página é um campo do Word, não um texto: precisa ser inserido
        # como instrução PAGE para que se atualize sozinho.
        for tag, attributes, text in (
            ("w:fldChar", {"w:fldCharType": "begin"}, None),
            ("w:instrText", {"xml:space": "preserve"}, "PAGE"),
            ("w:fldChar", {"w:fldCharType": "end"}, None),
        ):
            element = OxmlElement(tag)
            for key, value in attributes.items():
                element.set(qn(key), value)
            if text is not None:
                element.text = text
            run._r.append(element)

    # -- blocos de texto ---------------------------------------------------------

    def _paragraph(
        self,
        text: str,
        *,
        bold: bool = False,
        italic: bool = False,
        align: Any = WD_ALIGN_PARAGRAPH.JUSTIFY,  # noqa: ANN401
        indent: float = INDENT_CM,
        spacing: float = LINE_SPACING_BODY,
        size: int = FONT_SIZE_PT,
        space_after: float = 0.0,
    ) -> Any:  # noqa: ANN401
        """Cria um parágrafo já com a formatação normativa aplicada."""
        if self.resolver is not None and "[[" in text:
            text = self.resolver.resolve(text)
        paragraph = self.document.add_paragraph()
        paragraph.alignment = align
        paragraph.paragraph_format.first_line_indent = Cm(indent) if indent else None
        paragraph.paragraph_format.line_spacing = spacing
        paragraph.paragraph_format.space_after = Pt(space_after)
        run = paragraph.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.name = FONT_NAME
        run.font.size = Pt(size)
        return paragraph

    def title_page_field(
        self,
        text: str,
        *,
        bold: bool = False,
        size: int = FONT_SIZE_PT,
        align: Any = WD_ALIGN_PARAGRAPH.CENTER,
    ) -> None:  # noqa: ANN401
        """Escreve uma linha da folha de rosto (espaçamento simples, sem recuo)."""
        self._paragraph(
            text, bold=bold, align=align, indent=0.0, spacing=LINE_SPACING_COMPACT, size=size
        )

    def section(self, title: str) -> None:
        """Escreve um título de seção: negrito, à esquerda, sem recuo e sem numeração."""
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)
        self._paragraph(
            title,
            bold=True,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            indent=0.0,
            spacing=LINE_SPACING_BODY,
        )
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)

    def subsection(self, title: str) -> None:
        """Escreve um subtítulo: negrito, com recuo especial de 1,25 cm."""
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)
        self._paragraph(
            title,
            bold=True,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            indent=INDENT_CM,
            spacing=LINE_SPACING_BODY,
        )
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)

    def body(self, text: str) -> None:
        """Escreve um parágrafo de texto corrido (justificado, recuo 1,25 cm, 1,5)."""
        self._paragraph(text)

    def abstract(self, text: str, *, max_words: int = 250) -> None:
        """Escreve o resumo: parágrafo único, sem recuo, espaçamento simples.

        O manual limita o resumo a 250 palavras (item 16.2), e o comprimento aqui varia
        com os números resolvidos a partir dos resultados — o que significa que um
        resumo dentro do limite hoje pode ultrapassá-lo depois de a varredura avançar.
        Por isso a checagem é automática e falha alto.

        Parameters
        ----------
        text : str
            Texto do resumo, já com as citações resolvidas.
        max_words : int, optional
            Limite de palavras.

        Raises
        ------
        ValueError
            Se o resumo exceder o limite.
        """
        resolved = (
            self.resolver.resolve(text) if self.resolver is not None and "[[" in text else text
        )
        n_words = len(resolved.split())
        if n_words > max_words:
            raise ValueError(
                f"O resumo tem {n_words} palavras e o manual limita a {max_words} "
                f"(item 16.2). Excesso: {n_words - max_words} palavras."
            )
        self._paragraph(resolved, indent=0.0, spacing=LINE_SPACING_COMPACT)

    def code_listing(self, caption: str, code: str, *, size: int = 8) -> None:
        """Escreve uma listagem de código, com legenda acima.

        O template de Implementação de Algoritmo(s) de Machine Learning exige que o
        algoritmo apareça "em linguagem de programação, com comentários explicativos em
        cada passo". Prosa descrevendo o que o código faz não cumpre a exigência.

        A listagem sai em fonte monoespaçada, espaçamento simples e sem recuo de primeira
        linha, porque indentação de parágrafo sobre código indentado torna a estrutura
        ilegível. A fonte cai para 8 pt: o manual fixa Arial 11 para o corpo do texto, e
        uma listagem em 11 pt estoura a largura útil da página em qualquer linha de 100
        colunas, que é o limite de estilo deste projeto.

        Parameters
        ----------
        caption : str
            Legenda da listagem, escrita acima dela.
        code : str
            Código a exibir, já recortado.
        size : int, optional
            Corpo da fonte monoespaçada.
        """
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)
        self._paragraph(
            caption,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            indent=0.0,
            spacing=LINE_SPACING_COMPACT,
            size=SMALL_FONT_SIZE_PT,
        )
        for linha in code.splitlines():
            paragraph = self.document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.first_line_indent = None
            paragraph.paragraph_format.line_spacing = LINE_SPACING_COMPACT
            paragraph.paragraph_format.space_after = Pt(0)
            # Só a indentação vira espaço não separável: o Word colapsa espaços comuns
            # no início do parágrafo e a estrutura do código se perde. Os espaços
            # internos ficam separáveis de propósito, para que uma linha longa quebre
            # em vez de transbordar a margem.
            recuo = len(linha) - len(linha.lstrip(" "))
            texto = _NBSP * recuo + linha[recuo:] if linha.strip() else ""
            run = paragraph.add_run(texto)
            run.font.name = MONO_FONT_NAME
            run.font.size = Pt(size)
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)
        self._listings += 1

    @property
    def listing_count(self) -> int:
        """Quantidade de listagens de código escritas."""
        return self._listings

    def reference(self, text: str) -> None:
        """Escreve uma referência: alinhada à esquerda, sem recuo, espaçamento simples."""
        self._paragraph(
            text, align=WD_ALIGN_PARAGRAPH.LEFT, indent=0.0, spacing=LINE_SPACING_COMPACT
        )
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)

    def page_break(self) -> None:
        """Insere uma quebra de página."""
        self.document.add_page_break()

    # -- figuras e tabelas --------------------------------------------------------

    def figure(
        self,
        image_path: str | Path,
        caption: str,
        *,
        source: str = "Resultados originais da pesquisa",
        note: str | None = None,
        width_cm: float = 15.0,
    ) -> int:
        """Insere uma figura com legenda e fonte, conforme o item 15.1.

        A legenda vai **abaixo** da imagem, precedida de "Figura N." e sem ponto final;
        a fonte vem logo depois, também sem ponto final; a nota, quando existe, vem
        depois da fonte.

        Parameters
        ----------
        image_path : str | Path
            Arquivo da imagem.
        caption : str
            Legenda, clara e concisa o bastante para dispensar o texto.
        source : str, optional
            Fonte dos dados.
        note : str | None, optional
            Nota explicativa.
        width_cm : float, optional
            Largura na página. O padrão cabe entre as margens de 2,5 cm.

        Returns
        -------
        int
            Número atribuído à figura.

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
        paragraph.paragraph_format.line_spacing = LINE_SPACING_COMPACT
        paragraph.add_run().add_picture(str(path), width=Cm(width_cm))

        self._paragraph(
            f"Figura {self._figure_count}. {caption}",
            align=WD_ALIGN_PARAGRAPH.JUSTIFY,
            indent=0.0,
            spacing=LINE_SPACING_COMPACT,
        )
        self._paragraph(
            f"Fonte: {source}",
            align=WD_ALIGN_PARAGRAPH.LEFT,
            indent=0.0,
            spacing=LINE_SPACING_COMPACT,
        )
        if note:
            self._paragraph(
                f"Nota: {note}",
                align=WD_ALIGN_PARAGRAPH.LEFT,
                indent=0.0,
                spacing=LINE_SPACING_COMPACT,
            )
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)
        return self._figure_count

    def table(
        self,
        frame: Any,  # noqa: ANN401
        caption: str,
        *,
        source: str = "Resultados originais da pesquisa",
        note: str | None = None,
        numeric_columns: set[str] | None = None,
    ) -> int:
        """Insere uma tabela conforme o item 15.2.

        Três linhas horizontais apenas — topo, sob o cabeçalho e base —, sem bordas
        internas nem externas, sem negrito e sem cor. Título acima; fonte abaixo.
        A primeira coluna alinha à esquerda; os cabeçalhos das demais, ao centro; os
        números, à direita.

        Parameters
        ----------
        frame : pandas.DataFrame
            Dados a inserir. Os valores já devem estar formatados como texto.
        caption : str
            Título da tabela, sem ponto final.
        source : str, optional
            Fonte dos dados.
        note : str | None, optional
            Nota de rodapé da tabela.
        numeric_columns : set[str] | None, optional
            Colunas cujo conteúdo deve alinhar à direita. Se ``None``, infere pelas
            colunas numéricas do DataFrame.

        Returns
        -------
        int
            Número atribuído à tabela.
        """
        import pandas as pd

        self._table_count += 1
        self._paragraph(
            f"Tabela {self._table_count}. {caption}",
            align=WD_ALIGN_PARAGRAPH.LEFT,
            indent=0.0,
            spacing=LINE_SPACING_COMPACT,
        )

        if numeric_columns is None:
            numeric_columns = set(frame.select_dtypes(include=["number"]).columns)

        table = self.document.add_table(rows=len(frame) + 1, cols=len(frame.columns))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True

        top = {"sz": 8}
        for column_index, name in enumerate(frame.columns):
            cell = table.cell(0, column_index)
            cell.text = str(name)
            _set_cell_border(cell, top=top, bottom=top, left=None, right=None)
            self._style_cell(
                cell,
                align=WD_ALIGN_PARAGRAPH.LEFT if column_index == 0 else WD_ALIGN_PARAGRAPH.CENTER,
            )

        for row_index, (_, row) in enumerate(frame.iterrows(), start=1):
            is_last = row_index == len(frame)
            for column_index, name in enumerate(frame.columns):
                cell = table.cell(row_index, column_index)
                value = row[name]
                cell.text = "" if pd.isna(value) else str(value)
                _set_cell_border(
                    cell, top=None, bottom=top if is_last else None, left=None, right=None
                )
                if column_index == 0:
                    align = WD_ALIGN_PARAGRAPH.LEFT
                elif name in numeric_columns:
                    align = WD_ALIGN_PARAGRAPH.RIGHT
                else:
                    align = WD_ALIGN_PARAGRAPH.JUSTIFY
                self._style_cell(cell, align=align)

        self._paragraph(
            f"Fonte: {source}",
            align=WD_ALIGN_PARAGRAPH.LEFT,
            indent=0.0,
            spacing=LINE_SPACING_COMPACT,
        )
        if note:
            self._paragraph(
                f"Nota: {note}",
                align=WD_ALIGN_PARAGRAPH.LEFT,
                indent=0.0,
                spacing=LINE_SPACING_COMPACT,
            )
        self._paragraph("", indent=0.0, spacing=LINE_SPACING_COMPACT)
        return self._table_count

    def _style_cell(self, cell: Any, *, align: Any) -> None:  # noqa: ANN401
        """Aplica Arial 11 preta, espaçamento simples e alinhamento a uma célula."""
        for paragraph in cell.paragraphs:
            paragraph.alignment = align
            paragraph.paragraph_format.line_spacing = LINE_SPACING_COMPACT
            paragraph.paragraph_format.space_after = Pt(0)
            for run in paragraph.runs:
                run.font.name = FONT_NAME
                run.font.size = Pt(FONT_SIZE_PT)
                run.bold = False  # o manual proíbe realce em negrito nas tabelas
                run.font.color.rgb = RGBColor(0, 0, 0)

    def save(self, path: str | Path) -> Path:
        """Grava o documento."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.document.save(str(target))
        return target

    @property
    def figure_count(self) -> int:
        """Número de figuras inseridas até agora."""
        return self._figure_count

    @property
    def table_count(self) -> int:
        """Número de tabelas inseridas até agora."""
        return self._table_count

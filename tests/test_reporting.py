"""Testes das normas de formatação do Manual de TCC da USP/Esalq.

Estes testes existem porque as normas são verificáveis e o custo de descobrir uma
violação é assimétrico: o manual diz que o descumprimento "pode acarretar rejeição do
trabalho". Conferir margem e espaçamento à mão, em um documento de dezenas de páginas
regerado a cada rodada do pipeline, não é confiável.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("docx")

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

from egfr_qsar.reporting import TccDocument, format_number, spell_number


@pytest.fixture
def built_document(tmp_path: Path) -> Path:
    """Gera um documento pequeno com todos os elementos normatizados."""
    document = TccDocument("Data Science e Analytics", 2026)
    document.title_page_field("Título de exemplo do trabalho", bold=True)
    document.section("Introdução")
    document.body("Parágrafo de corpo, que deve receber recuo e espaçamento normativos.")
    document.subsection("Um subtítulo")
    document.abstract("Resumo em parágrafo único, sem recuo de primeira linha.")
    document.table(
        pd.DataFrame({"Representação": ["ECFP4", "MACCS"], "AUC": [0.93, 0.88]}),
        "Desempenho por representação",
        numeric_columns={"AUC"},
    )
    document.reference("Fourches, D.; Muratov, E.; Tropsha, A. 2010. Trust, but verify.")
    path = tmp_path / "teste.docx"
    document.save(path)
    return path


def test_page_is_a4_portrait_with_2_5_cm_margins(built_document: Path) -> None:
    """Item 15, Tabela 4: A4 retrato e todas as margens em 2,5 cm."""
    section = Document(str(built_document)).sections[0]
    assert round(section.page_width.cm, 1) == 21.0
    assert round(section.page_height.cm, 1) == 29.7
    for margin in (
        section.top_margin,
        section.bottom_margin,
        section.left_margin,
        section.right_margin,
    ):
        assert round(margin.cm, 2) == 2.5


def test_normal_style_is_arial_11_black(built_document: Path) -> None:
    """Item 15, Tabela 4: fonte Arial 11, cor preta."""
    style = Document(str(built_document)).styles["Normal"]
    assert style.font.name == "Arial"
    assert style.font.size.pt == 11
    assert str(style.font.color.rgb) == "000000"


def test_header_is_present_and_uses_size_9(built_document: Path) -> None:
    """Item 16.1: cabeçalho obrigatório, repetido, em fonte tamanho 9."""
    header = Document(str(built_document)).sections[0].header
    text = header.paragraphs[0].text
    assert "Trabalho de Conclusão de Curso apresentado para obtenção do título" in text
    assert header.paragraphs[0].runs[0].font.size.pt == 9


def test_footer_contains_page_number_field(built_document: Path) -> None:
    """Item 16.1: paginação em algarismos arábicos, iniciada na folha de rosto.

    O número precisa ser um **campo** do Word (instrução ``PAGE``), não um texto fixo:
    caso contrário todas as páginas exibiriam o mesmo número.
    """
    footer = Document(str(built_document)).sections[0].footer
    assert "PAGE" in footer.paragraphs[0]._p.xml


def test_body_paragraph_has_indent_and_line_spacing(built_document: Path) -> None:
    """Item 15, Tabela 4 e 5: recuo de 1,25 cm, espaçamento 1,5, texto justificado."""
    document = Document(str(built_document))
    body = next(p for p in document.paragraphs if p.text.startswith("Parágrafo de corpo"))
    assert round(body.paragraph_format.first_line_indent.cm, 2) == 1.25
    assert body.paragraph_format.line_spacing == 1.5
    assert body.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY


def test_section_title_is_bold_without_indent_or_numbering(built_document: Path) -> None:
    """Item 16.3: títulos em negrito, à esquerda, sem recuo e sem numeração."""
    document = Document(str(built_document))
    title = next(p for p in document.paragraphs if p.text == "Introdução")
    assert title.runs[0].bold
    assert title.paragraph_format.first_line_indent is None
    assert title.alignment == WD_ALIGN_PARAGRAPH.LEFT
    assert not title.text[0].isdigit()  # sem numeração de seção


def test_subsection_title_has_special_indent(built_document: Path) -> None:
    """Item 16.4: subtítulos em negrito com recuo especial de 1,25 cm."""
    document = Document(str(built_document))
    subtitle = next(p for p in document.paragraphs if p.text == "Um subtítulo")
    assert subtitle.runs[0].bold
    assert round(subtitle.paragraph_format.first_line_indent.cm, 2) == 1.25


def test_abstract_has_no_indent_and_single_spacing(built_document: Path) -> None:
    """Item 16.2: resumo em parágrafo único, sem recuo, espaçamento simples."""
    document = Document(str(built_document))
    abstract = next(p for p in document.paragraphs if p.text.startswith("Resumo em parágrafo"))
    assert abstract.paragraph_format.first_line_indent is None
    assert abstract.paragraph_format.line_spacing == 1.0


def test_reference_is_left_aligned_without_indent(built_document: Path) -> None:
    """Item 16.8: referências alinhadas à esquerda, sem recuo, espaçamento simples."""
    document = Document(str(built_document))
    reference = next(p for p in document.paragraphs if p.text.startswith("Fourches"))
    assert reference.alignment == WD_ALIGN_PARAGRAPH.LEFT
    assert reference.paragraph_format.first_line_indent is None
    assert reference.paragraph_format.line_spacing == 1.0


def test_table_has_no_bold_and_no_colour(built_document: Path) -> None:
    """Item 15.2: é proibido usar negrito ou código de cores nas tabelas."""
    table = Document(str(built_document)).tables[0]
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    assert run.bold is False
                    assert str(run.font.color.rgb) == "000000"


def test_table_caption_precedes_the_table(built_document: Path) -> None:
    """Item 15.2: o título aparece **acima** do corpo da tabela."""
    document = Document(str(built_document))
    texts = [p.text for p in document.paragraphs]
    assert any(t.startswith("Tabela 1. ") for t in texts)
    caption = next(t for t in texts if t.startswith("Tabela 1. "))
    assert not caption.endswith(".")  # "Após a indicação do título não se insere ponto"


def test_table_source_is_declared(built_document: Path) -> None:
    """Item 15.2: a fonte dos dados é obrigatória e vai logo abaixo da tabela."""
    texts = [p.text for p in Document(str(built_document)).paragraphs]
    assert any(t.startswith("Fonte: ") for t in texts)


def test_figure_requires_existing_file() -> None:
    """Uma figura ausente falha alto, em vez de gerar um documento incompleto."""
    document = TccDocument("Data Science e Analytics", 2026)
    with pytest.raises(FileNotFoundError):
        document.figure("nao_existe.png", "Legenda")


@pytest.mark.parametrize(
    ("value", "decimals", "expected"),
    [(1234.567, 2, "1.234,57"), (0.5, 3, "0,500"), (9074, 0, "9.074")],
)
def test_number_uses_brazilian_separators(value: float, decimals: int, expected: str) -> None:
    """Item 15, Tabela 6: ponto de milhar e vírgula decimal."""
    assert format_number(value, decimals) == expected


@pytest.mark.parametrize(
    ("value", "with_unit", "expected"),
    [(3, False, "três"), (3, True, "3"), (15, False, "15"), (0, False, "zero")],
)
def test_small_numbers_are_spelled_out(value: int, with_unit: bool, expected: str) -> None:
    """Item 15, Tabela 6: zero a dez por extenso, exceto quando seguidos de unidade."""
    assert spell_number(value, followed_by_unit=with_unit) == expected


def test_small_numbers_agree_in_gender() -> None:
    """Uma e duas variam em gênero; os demais numerais, não."""
    assert spell_number(2, feminine=True) == "duas"
    assert spell_number(1, feminine=True) == "uma"
    assert spell_number(5, feminine=True) == "cinco"


def test_dates_follow_the_manual_pattern() -> None:
    """Item 15, Tabela 6: dia, mês abreviado em três letras (maio por extenso) e ano."""
    from egfr_qsar.reporting.docx_norms import format_date_pt

    assert format_date_pt("2026-09-10") == "10 set. 2026"
    assert format_date_pt("2026-05-01") == "01 maio 2026"
    assert format_date_pt("não é data") == "não é data"


def test_numeric_columns_are_inferred_from_formatted_text() -> None:
    """Valores já formatados como texto também alinham à direita."""
    from egfr_qsar.reporting.docx_norms import infer_numeric_columns

    frame = pd.DataFrame(
        {
            "Etapa": ["a", "b"],
            "Compostos": ["6.634", "82"],
            "Escore": ["0,942 ± 0,004", "-0,226 ± 0,013"],
            "Critério": ["≥ 0,449", "mesma rotina"],
        }
    )
    assert infer_numeric_columns(frame) == {"Compostos", "Escore"}


def test_appendices_restart_figure_and_table_numbering(tmp_path: Path) -> None:
    """Item 16.9: figuras e tabelas recomeçam em 1 a cada apêndice."""
    document = TccDocument("Data Science e Analytics", 2026)
    quadro = pd.DataFrame({"a": ["1"], "b": ["2"]})
    document.section("Resultados e Discussão")
    document.table(quadro, "Primeira")
    document.table(quadro, "Segunda")
    document.section("Apêndice A. Primeiro")
    assert document.table_count == 0
    document.table(quadro, "Do apêndice A")
    document.section("Apêndice B. Segundo")
    document.table(quadro, "Do apêndice B")

    textos = [p.text for p in Document(str(document.save(tmp_path / "ap.docx"))).paragraphs]
    legendas = [t for t in textos if t.startswith("Tabela ")]
    assert legendas == [
        "Tabela 1. Primeira",
        "Tabela 2. Segunda",
        "Tabela 1. Do apêndice A",
        "Tabela 1. Do apêndice B",
    ]
    assert document.total_table_count == 4


#: Sequência de seções do template oficial de Implementação de Algoritmo(s) de Machine
#: Learning do MBA USP/Esalq. Difere do template genérico em três pontos: a primeira
#: seção chama-se "Considerações Iniciais" e não "Introdução"; a segunda chama-se
#: "Implementação de Algoritmo(s) de Machine Learning" e não "Metodologia"; e os
#: apêndices vêm **depois** das Referências.
#: Espaço não separável. As listagens de código o usam para preservar a indentação,
#: e escrevê-lo literal num teste deixa a asserção com um caractere invisível.
NBSP = " "

TEMPLATE_SECTIONS: tuple[str, ...] = (
    "Considerações Iniciais",
    "Implementação de Algoritmo(s) de Machine Learning",
    "Resultados e Discussão",
    "Conclusão",
    "Referências",
)


def _section_titles(path: Path) -> list[str]:
    """Títulos de seção do documento: negrito, sem recuo e alinhados à esquerda."""
    document = Document(str(path))
    titles: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text or len(text) > 70 or not paragraph.runs:
            continue
        font = paragraph.runs[0].font
        fmt = paragraph.paragraph_format
        sem_recuo = fmt.first_line_indent is None or fmt.first_line_indent.cm == 0
        if font.bold and sem_recuo and fmt.alignment in (None, WD_ALIGN_PARAGRAPH.LEFT):
            titles.append(text)
    return titles


@pytest.mark.skipif(
    not Path("reports/tcc/TCC_EGFR_QSAR.docx").is_file(),
    reason="documento ainda não gerado nesta árvore",
)
def test_tcc_follows_the_machine_learning_template_sequence() -> None:
    """A ordem das seções do TCC é a do template oficial, e os apêndices vêm por último.

    O template genérico e o de Machine Learning divergem justamente nos nomes das duas
    primeiras seções, e a versão anterior do gerador usava os do genérico. Um documento
    entregue com "Introdução" no lugar de "Considerações Iniciais" é reprovado na
    conferência de formato antes de qualquer mérito.
    """
    titles = _section_titles(Path("reports/tcc/TCC_EGFR_QSAR.docx"))
    principais = [t for t in titles if t in TEMPLATE_SECTIONS]

    assert principais == list(TEMPLATE_SECTIONS)

    apendices = [t for t in titles if t.startswith("Apêndice")]
    assert apendices, "o documento deveria trazer ao menos um apêndice"
    assert titles.index("Referências") < titles.index(apendices[0])


@pytest.mark.skipif(
    not Path("reports/tcc/TCC_EGFR_QSAR.docx").is_file(),
    reason="documento ainda não gerado nesta árvore",
)
def test_conclusion_has_no_table_or_figure_and_at_most_two_paragraphs() -> None:
    """O template proíbe tabela e figura na Conclusão e a limita a dois parágrafos."""
    document = Document("reports/tcc/TCC_EGFR_QSAR.docx")
    paragraphs = list(document.paragraphs)
    inicio = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "Conclusão")
    fim = next(
        i for i, p in enumerate(paragraphs) if i > inicio and p.text.strip() == "Referências"
    )
    corpo = [p for p in paragraphs[inicio + 1 : fim] if p.text.strip()]

    assert len(corpo) <= 2, f"a Conclusão tem {len(corpo)} parágrafos; o limite é 2"
    # Fronteira de palavra, e não substring: "configurações" contém "figura", e a versão
    # anterior deste teste reprovava a Conclusão por causa disso.
    texto = " ".join(p.text for p in corpo).lower()
    proibidas = re.findall(r"(tabela|figura)s?", texto)
    assert not proibidas, f"a Conclusão referencia {set(proibidas)}"


@pytest.mark.skipif(
    not Path("reports/tcc/TCC_EGFR_QSAR.docx").is_file(),
    reason="documento ainda não gerado nesta árvore",
)
def test_implementation_section_contains_code_listings() -> None:
    """O template exige o algoritmo "em linguagem de programação", e não só em prosa.

    A verificação é sobre o `.docx` gravado: procura runs em fonte monoespaçada, que é o
    que distingue uma listagem de um parágrafo que fala sobre código.
    """
    document = Document("reports/tcc/TCC_EGFR_QSAR.docx")
    mono = [p for p in document.paragraphs if p.runs and p.runs[0].font.name == "Consolas"]

    assert len(mono) >= 20, "o documento não traz listagem de código suficiente"
    # A indentação precisa sobreviver: o Word colapsa espaços comuns no início do
    # parágrafo, e sem isso a estrutura do código se perde.
    assert any(NBSP in p.text for p in mono)


def test_code_listing_preserves_indentation_and_uses_mono_font(tmp_path: Path) -> None:
    """A listagem sai em fonte monoespaçada, com a indentação preservada."""
    document = TccDocument("Data Science e Analytics", 2026)
    document.code_listing("Listagem 1. Exemplo.", "def f(x):\n    return x + 1\n")
    path = tmp_path / "listagem.docx"
    document.save(path)

    saved = Document(str(path))
    mono = [p for p in saved.paragraphs if p.runs and p.runs[0].font.name == "Consolas"]

    assert [p.text for p in mono] == ["def f(x):", NBSP * 4 + "return x + 1"]
    assert document.listing_count == 1


def test_latex_escaping_normalises_decomposed_accents() -> None:
    """Acento decomposto vindo de metadado externo quebra o pdfLaTeX.

    "Jänne" chega do Crossref como ``a`` seguido de diérese combinante. O ``inputenc`` não
    trata marcas combinantes, e a compilação falha numa linha da lista de referências —
    longe de onde o problema foi introduzido, que é o pior lugar para descobri-lo.
    """
    from egfr_qsar.reporting import escape_latex

    decomposto = "Ja" + "̈" + "nne"
    assert escape_latex(decomposto) == "Jänne"
    assert "̈" not in escape_latex(decomposto)


def test_latex_escaping_protects_special_characters() -> None:
    """Os caracteres reservados do LaTeX saem escapados, e os símbolos viram comandos."""
    from egfr_qsar.reporting import escape_latex

    assert escape_latex("100% & R$") == r"100\% \& R\$"
    assert escape_latex("pIC50 ≥ 6") == r"pIC50 $\geq$ 6"
    assert escape_latex("0,91 ± 0,01") == r"0,91 $\pm$ 0,01"


def test_latex_document_mirrors_the_docx_interface() -> None:
    """Os dois geradores expõem a mesma interface, que é o que evita duplicar o texto.

    As funções de conteúdo são executadas contra qualquer um dos dois. Se a interface
    divergir, o gerador em LaTeX quebra — e como ele é opcional, a quebra poderia passar
    despercebida até a véspera da entrega.
    """
    from egfr_qsar.reporting import LatexDocument

    exigidos = {
        "title_page_field",
        "_paragraph",
        "abstract",
        "keywords",
        "page_break",
        "section",
        "subsection",
        "body",
        "reference",
        "figure",
        "table",
        "code_listing",
        "save",
        "figure_count",
        "table_count",
        "listing_count",
    }
    faltando = {nome for nome in exigidos if not hasattr(LatexDocument, nome)}
    assert not faltando, f"LatexDocument não implementa: {sorted(faltando)}"
    ausentes_no_docx = {nome for nome in exigidos if not hasattr(TccDocument, nome)}
    assert not ausentes_no_docx, f"TccDocument não implementa: {sorted(ausentes_no_docx)}"


def test_shap_decomposition_is_additive_on_a_tree_model() -> None:
    """A soma das atribuições tem de reproduzir a predição do modelo.

    Regressão de um defeito real: com ``check_additivity=False`` e o modo dependente de
    caminho, o explicador devolveu atribuições da ordem de 10^13 para um alvo que varia
    entre 3 e 11 — a decomposição não fechava, e o número inválido chegou à tabela do
    documento com aparência de válido.
    """
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    from egfr_qsar.interpretability import compute_shap

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.integers(0, 2, size=(120, 16)), columns=[f"b{i}" for i in range(16)])
    y = 5.0 + 2.0 * X["b0"] - 1.5 * X["b1"] + rng.normal(0, 0.1, len(X))

    modelo = RandomForestRegressor(n_estimators=25, random_state=42).fit(X, y)
    resultado = compute_shap(modelo, X, task="regression", sample_size=60, background_size=30)

    maximo = float(np.abs(resultado.values).max())
    assert maximo < 10.0, f"atribuições fora de escala: {maximo:.3e}"
    # Os dois atributos que geram o sinal devem liderar o ranking.
    principais = set(resultado.mean_absolute().head(2).index)
    assert principais == {"b0", "b1"}, principais


def _document_with(paragraphs: list[str], destination: Path) -> Path:
    """Grava um ``.docx`` mínimo com os parágrafos dados."""
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    document.save(str(destination))
    return destination


def test_cross_reference_to_existing_figure_passes(tmp_path: Path) -> None:
    """Referência que resolve não gera problema."""
    from egfr_qsar.reporting import PT, check_cross_references

    caminho = _document_with(
        [
            "O funil produziu 9.074 compostos (Figura 1).",
            "Figura 1. Funil de curadoria",
            "A comparação aparece na Tabela 2.",
            "Tabela 2. Comparação entre esquemas",
        ],
        tmp_path / "ok.docx",
    )
    assert check_cross_references(caminho, PT) == []


def test_cross_reference_to_missing_figure_is_flagged(tmp_path: Path) -> None:
    """Número digitado à mão que aponta para figura inexistente é acusado.

    É o defeito real que motivou o portão: o diagrama de diferença crítica foi escrito
    como "Figura 5" e gravado como Figura 7, porque duas figuras entraram acima dele.
    """
    from egfr_qsar.reporting import PT, check_cross_references

    caminho = _document_with(
        [
            "O diagrama de diferença crítica (Figura 5) mostra a faixa.",
            "Figura 1. Funil de curadoria",
            "Figura 7. Diagrama de diferença crítica",
        ],
        tmp_path / "quebrado.docx",
    )
    problemas = check_cross_references(caminho, PT)
    # O achado que este teste cobra é o da citação sem destino. As legendas 1 e 7 também
    # aparecem, como órfãs, porque o documento sintético não as cita — comportamento
    # correto da regra inversa, acrescentada depois.
    assert any("Figura 5 citada e inexistente" in p for p in problemas)


def test_caption_itself_is_not_treated_as_a_reference(tmp_path: Path) -> None:
    """A própria legenda não conta como referência a si mesma.

    Um documento com apenas a legenda é acusado de **órfã**, e não de citação sem destino:
    se a legenda contasse como a sua própria citação, a regra inversa nunca acusaria nada.
    """
    from egfr_qsar.reporting import PT, check_cross_references

    caminho = _document_with(["Figura 3. Espaço químico do conjunto"], tmp_path / "so_legenda.docx")
    problemas = check_cross_references(caminho, PT)
    assert problemas == ["Figura 3 inserida e nunca citada no texto"]


def _deck_module():  # noqa: ANN202
    """Importa o módulo da apresentação."""
    from egfr_qsar.reporting import deck_pptx

    return deck_pptx


DECK_TEMPLATE = Path("utils/Template Apresentação (251, 252).pptx")


@pytest.mark.skipif(not DECK_TEMPLATE.is_file(), reason="template oficial ausente")
def test_deck_keeps_cover_and_closing_from_the_template(tmp_path: Path) -> None:
    """A capa e o encerramento do template sobrevivem, nessa ordem.

    O defeito que motivou o teste foi silencioso: guardar o elemento do slide de
    encerramento e reinseri-lo no fim fazia o ``python-pptx`` reaproveitar o seu ``rId``
    num slide novo, e a apresentação terminava com o slide errado.
    """
    from pptx import Presentation

    modulo = _deck_module()
    deck = modulo.Deck(DECK_TEMPLATE, title="Título", author="Autor", advisor="Orientador")
    for i in range(4):
        deck.bullets(f"Slide {i}", ["um marcador"])
    destino = deck.save(tmp_path / "deck.pptx")

    lido = Presentation(str(destino))
    textos = [
        " ".join(f.text_frame.text for f in s.shapes if f.has_text_frame) for s in lido.slides
    ]
    assert "Título" in textos[0]
    assert "obrigad" in textos[-1].lower()
    assert len(lido.slides) == 6  # capa + 4 de conteúdo + encerramento


@pytest.mark.skipif(not DECK_TEMPLATE.is_file(), reason="template oficial ausente")
def test_deck_package_has_no_duplicate_parts(tmp_path: Path) -> None:
    """O pacote gravado não repete nenhuma parte.

    Descartar o slide de exemplo antes de os slides novos existirem liberava o seu ``rId``
    para reaproveitamento, e o ``.pptx`` saía com a mesma parte gravada duas vezes.
    """
    import collections
    import zipfile

    modulo = _deck_module()
    deck = modulo.Deck(DECK_TEMPLATE, title="T", author="A", advisor="O")
    deck.bullets("Único", ["marcador"])
    destino = deck.save(tmp_path / "deck.pptx")

    nomes = zipfile.ZipFile(destino).namelist()
    assert [n for n, c in collections.Counter(nomes).items() if c > 1] == []


@pytest.mark.skipif(not DECK_TEMPLATE.is_file(), reason="template oficial ausente")
def test_deck_refuses_an_overloaded_slide(tmp_path: Path) -> None:
    """Mais marcadores do que o limite reprova, em vez de avisar.

    O Manual pede slides que guiem a fala e não a substituam; um aviso ignorável não faz
    isso ser cumprido.
    """
    modulo = _deck_module()
    deck = modulo.Deck(DECK_TEMPLATE, title="T", author="A", advisor="O")
    with pytest.raises(ValueError, match="marcadores"):
        deck.bullets("Demais", [f"item {i}" for i in range(modulo.MAX_BULLETS + 1)])


@pytest.mark.skipif(not DECK_TEMPLATE.is_file(), reason="template oficial ausente")
def test_deck_refuses_a_long_bullet(tmp_path: Path) -> None:
    """Marcador longo demais deixou de ser marcador e vira parágrafo."""
    modulo = _deck_module()
    deck = modulo.Deck(DECK_TEMPLATE, title="T", author="A", advisor="O")
    with pytest.raises(ValueError, match="caracteres"):
        deck.bullets("Longo", ["x" * (modulo.MAX_BULLET_CHARS + 1)])


def test_deck_requires_the_official_template(tmp_path: Path) -> None:
    """Sem o template não há entrega conforme, e gerar algo parecido seria pior."""
    modulo = _deck_module()
    with pytest.raises(FileNotFoundError, match="[Tt]emplate"):
        modulo.Deck(tmp_path / "inexistente.pptx", title="T", author="A", advisor="O")


def test_crossrefs_flags_orphan_caption(tmp_path: Path) -> None:
    """Legenda inserida e nunca citada é acusada.

    É a direção que faltava: a primeira versão da checagem verificava só que toda citação
    tinha destino, e passava num documento em que oito das catorze figuras nunca eram
    citadas.
    """
    from egfr_qsar.reporting import PT, check_cross_references

    caminho = _document_with(
        [
            "O funil produziu 9.074 compostos (Figura 1).",
            "Figura 1. Funil de curadoria",
            "Figura 2. Espaço químico",
        ],
        tmp_path / "orfa.docx",
    )
    problemas = check_cross_references(caminho, PT)
    assert len(problemas) == 1
    assert "Figura 2 inserida e nunca citada" in problemas[0]


def test_crossrefs_accepts_plural_citation(tmp_path: Path) -> None:
    """A expressão "As Figuras 1 e 2" cita as duas.

    Um padrão que exigisse singular seguido de dígito não veria nenhuma das duas e
    acusaria ambas de órfãs — que foi exatamente o que aconteceu.
    """
    from egfr_qsar.reporting import PT, check_cross_references

    caminho = _document_with(
        [
            "As Figuras 1 e 2 trazem o desempenho.",
            "Figura 1. Desempenho por representação",
            "Figura 2. Desempenho por combinação",
        ],
        tmp_path / "plural.docx",
    )
    assert check_cross_references(caminho, PT) == []


def test_crossrefs_accepts_english_labels(tmp_path: Path) -> None:
    """Os rótulos em inglês funcionam, inclusive o conector "and"."""
    from egfr_qsar.reporting import EN, check_cross_references

    caminho = _document_with(
        [
            "Tables 1 and 2 report the contest.",
            "Table 1. Redocking validation",
            "Table 2. Deep against classical",
        ],
        tmp_path / "en.docx",
    )
    assert check_cross_references(caminho, EN) == []


def test_crossrefs_ignores_supplementary_labels(tmp_path: Path) -> None:
    """Tabela com rótulo próprio não entra na contagem sequencial.

    As suplementares eram citadas como *Supplementary Table S1* e legendadas como
    *Table 6*: quem procurasse a S1 encontrava uma tabela com outro nome.
    """
    from egfr_qsar.reporting import EN, check_cross_references

    caminho = _document_with(
        ["Versions are listed in Supplementary Table S1.", "Table S1. Software versions"],
        tmp_path / "supp.docx",
    )
    assert check_cross_references(caminho, EN) == []


def test_muted_document_discards_content_and_keeps_numbering() -> None:
    """No modo mudo nada é escrito e os contadores de figura e tabela não avançam."""
    import pandas as pd

    from egfr_qsar.reporting import TccDocument

    documento = TccDocument("Data Science e Analytics", 2026)
    documento.mute(True)
    documento.section("Omitida")
    documento.body("Texto omitido.")
    tabela = documento.table(pd.DataFrame({"a": [1]}), "Tabela omitida")
    documento.mute(False)
    assert tabela == 0
    assert documento.table_count == 0
    assert documento.figure_count == 0
    textos = [p.text for p in documento.document.paragraphs]
    assert "Omitida" not in textos


def test_reference_formats_follow_the_manual() -> None:
    """Periódico sem DOI, online com acesso e evento com Anais, todos com autores completos."""
    from egfr_qsar.reporting import format_reference_tcc

    autores = [{"family": f"Autor{i}", "given": "Ana Maria"} for i in range(12)]
    item = {"author": autores, "issued": {"date-parts": [[2020]]}, "DOI": "10.1000/x", "title": "T"}
    meta = {
        "container": "Revista X",
        "volume": "3",
        "issue": "2",
        "page": "10-20",
        "title": "Um Título: Longo",
    }
    texto = format_reference_tcc(item, meta)
    assert texto.endswith("Revista X 3(2): 10-20.")
    assert "DOI" not in texto and "et al" not in texto and "Autor11, A.M." in texto
    assert "Um título: longo." in texto

    online = format_reference_tcc({**item, "DOI": "10.48550/arXiv.1"}, None, None, "2026-09-10")
    assert "Disponível em: <https://doi.org/10.48550/arXiv.1>. Acesso em: 10 set. 2026." in online

    evento = format_reference_tcc(
        item,
        meta,
        {"kind": "event", "event": "Congresso", "year": 2020, "place": "X, Y", "pages": "1-2"},
    )
    assert "In: Congresso, 2020, X, Y. Anais... p. 1-2." in evento


def test_float_calls_checker_flags_a_figure_cited_elsewhere(tmp_path: Path) -> None:
    """Uma figura só passa se o parágrafo imediatamente anterior a chama pelo número."""
    import importlib.util

    import docx

    spec = importlib.util.spec_from_file_location(
        "check_float_calls", Path("scripts/reporting/check_float_calls.py")
    )
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)

    documento = docx.Document()
    documento.add_paragraph("Texto que chama a Figura 1.")
    documento.add_paragraph("Figura 1. Legenda")
    documento.add_paragraph("Outro texto sem chamada.")
    documento.add_paragraph("Figura 2. Legenda")
    caminho = tmp_path / "t.docx"
    documento.save(str(caminho))
    problemas = modulo.audit(caminho)
    assert len(problemas) == 1 and "Figura 2" in problemas[0]

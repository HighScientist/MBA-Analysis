"""Apresentação da defesa, construída **sobre** o template oficial do MBA.

O Manual é explícito quanto a esta entrega: *"não há norma específica, apenas a exigência
do uso do Template da Apresentação disponibilizado"*. Daí a decisão central deste módulo:
a apresentação **abre o arquivo do template e escreve dentro dele**, em vez de criar um
``.pptx`` do zero e imitar a identidade visual. Recriar significaria reproduzir à mão o
slide-mestre, o logotipo, a paleta e a tipografia — e qualquer divergência seria uma
violação da única exigência que existe.

Duas outras regras do Manual viram restrição de código, não conselho:

**"A elaboração da apresentação deve ser baseada estritamente no conteúdo do TCC,
abstendo-se os autores da utilização de informações que não constam no trabalho."** Por
isso o conteúdo vem do mesmo :class:`~egfr_qsar.reporting.results_context.ResultsContext`
que alimenta o TCC, e as figuras são as mesmas já embutidas no documento. Nenhum número é
digitado aqui.

**"Recomenda-se evitar a utilização de slides com muitas informações."** O método
:meth:`Deck.bullets` recusa mais marcadores do que ``MAX_BULLETS`` e texto mais longo que
``MAX_BULLET_CHARS``. Um limite que avisa é um limite que se ignora; este interrompe.

O template traz três slides: capa, um slide de conteúdo vazio que serve de exemplo, e o
encerramento. A capa e o encerramento são preservados como vieram — só o texto da capa é
substituído —, o slide de exemplo é descartado, e os slides de conteúdo entram entre os
dois.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.oxml import parse_xml
from pptx.util import Cm, Emu, Pt

__all__ = ["Deck", "MAX_BULLETS", "MAX_BULLET_CHARS", "MAX_TABLE_ROWS"]

#: Marcadores por slide. Acima disso o slide deixa de guiar a fala e passa a competir com
#: ela, que é exatamente o que o Manual pede para evitar.
MAX_BULLETS = 6

#: Caracteres por marcador. Um marcador que não cabe em uma linha virou parágrafo.
MAX_BULLET_CHARS = 160

#: Linhas de tabela por slide, contando o cabeçalho. O PowerPoint faz a linha crescer
#: para caber o texto, de modo que a altura calculada não avisa quando a tabela passa
#: da borda — a do funil de triagem saiu cortada e por cima do logotipo.
MAX_TABLE_ROWS = 9

#: Índices dos layouts do template oficial.
_LAYOUT_TITULO_CONTEUDO = 1
_LAYOUT_SECAO = 2
_LAYOUT_DUAS_PARTES = 3
_LAYOUT_BRANCO = 4

#: Espaço reservado do número de slide, em todos os layouts do template.
_PLACEHOLDER_NUMERO = 4

#: Faixa superior do slide, ocupada pelo título.
_TOPO_FIGURA = Cm(2.8)

#: Cores das tabelas, alinhadas ao cinza e preto do template oficial.
_CABECALHO = RGBColor(0x3F, 0x3F, 0x3F)
_TEXTO_CABECALHO = RGBColor(0xFF, 0xFF, 0xFF)
_LINHA_IMPAR = RGBColor(0xFF, 0xFF, 0xFF)
_LINHA_PAR = RGBColor(0xF2, 0xF2, 0xF2)
_TEXTO_CORPO = RGBColor(0x1A, 0x1A, 0x1A)

#: Faixa inferior a preservar: legenda mais o rodapé com o logotipo do template.
_RODAPE_COM_LEGENDA = Cm(3.8)
_RODAPE_SEM_LEGENDA = Cm(2.2)


class Deck:
    """Apresentação da defesa, escrita sobre o template oficial.

    Parameters
    ----------
    template : str | Path
        Caminho do ``.pptx`` oficial. É entrada normativa: nunca é sobrescrito.
    title : str
        Título do trabalho, para a capa.
    author : str
        Nome do estudante.
    advisor : str
        Nome do orientador.

    Raises
    ------
    FileNotFoundError
        Se o template não existir. Sem ele não há entrega conforme, e gerar um arquivo
        parecido seria pior do que não gerar.
    """

    def __init__(
        self, template: str | Path, *, title: str, author: str, advisor: str
    ) -> None:
        caminho = Path(template)
        if not caminho.is_file():
            raise FileNotFoundError(
                f"Template da apresentação ausente: {caminho}. O Manual exige o uso do "
                "template oficial; não há substituto aceitável."
            )
        self.presentation = Presentation(str(caminho))
        self.title = title
        self.author = author
        self.advisor = advisor
        self._descartaveis: list[Any] = []
        self._encerramento = self._extrair_encerramento()
        self._preencher_capa()

    # -- manipulação da estrutura do template ----------------------------------------

    @property
    def _lista_de_slides(self) -> Any:  # noqa: ANN401
        """Elemento XML que ordena os slides."""
        return self.presentation.slides._sldIdLst  # noqa: SLF001

    def _extrair_encerramento(self) -> Any | None:  # noqa: ANN401
        """Identifica os slides do template, sem mexer nas suas relações.

        A primeira versão deste método tirava o encerramento da ordem no construtor e o
        reinseria em :meth:`save`. Isso quebrou de um jeito silencioso: o elemento guardado
        carrega um ``rId``, e o ``python-pptx`` reaproveitou esse identificador ao criar um
        dos slides novos — a apresentação terminava com o slide errado e o pacote gravava a
        mesma parte duas vezes.

        Nada de identificadores, portanto. Os dois slides do template são apenas
        localizados aqui; a reordenação acontece em :meth:`save`, sobre elementos que nunca
        saíram da árvore, e o descarte do slide de exemplo acontece depois de todos os
        slides novos existirem, quando já não há ``rId`` a reaproveitar.
        """
        slides = list(self.presentation.slides)
        elementos = list(self._lista_de_slides)
        # O encerramento é identificado pelo próprio texto, e não por posição: o template
        # pode ganhar um slide de exemplo a mais sem que este código quebre.
        for posicao, slide in enumerate(slides):
            if posicao == 0:
                continue
            textos = " ".join(
                forma.text_frame.text.lower() for forma in slide.shapes if forma.has_text_frame
            )
            if "obrigad" in textos:
                self._descartaveis = [e for p, e in enumerate(elementos) if p not in (0, posicao)]
                return elementos[posicao]
        self._descartaveis = elementos[1:]
        return None

    def _preencher_capa(self) -> None:
        """Substitui o texto de exemplo da capa, preservando a formatação de cada linha."""
        capa = self.presentation.slides[0]
        conteudo = (self.title, self.author, self.advisor)
        for forma in capa.shapes:
            if not forma.has_text_frame:
                continue
            paragrafos = [p for p in forma.text_frame.paragraphs if p.text.strip()]
            if len(paragrafos) != len(conteudo):
                continue
            for paragrafo, texto in zip(paragrafos, conteudo, strict=True):
                # Escrever no primeiro run e esvaziar os demais preserva a fonte, o corpo
                # e a cor que o template define — reconstruir o parágrafo os perderia.
                if not paragrafo.runs:
                    continue
                paragrafo.runs[0].text = texto
                for extra in paragrafo.runs[1:]:
                    extra.text = ""
            return

    def _novo_slide(self, layout: int) -> Any:  # noqa: ANN401
        """Acrescenta um slide com um dos layouts do template, já numerado."""
        slide = self.presentation.slides.add_slide(self.presentation.slide_layouts[layout])
        self._numerar(slide)
        return slide

    def _numerar(self, slide: Any) -> None:  # noqa: ANN401
        """Insere o campo de número de slide no espaço reservado do template.

        O template traz o espaço reservado em todos os layouts, e o ``python-pptx`` o
        copia vazio: a apresentação saía inteira sem numeração, que é o que a banca usa
        para pedir "volte ao slide tal".
        """
        for forma in slide.placeholders:
            if forma.placeholder_format.idx != _PLACEHOLDER_NUMERO:
                continue
            paragrafo = forma.text_frame.paragraphs[0]
            run = paragrafo.add_run()
            run.text = " "
            # O número de slide é um campo, não um texto: escrito como texto, ele não
            # acompanha a reordenação dos slides.
            campo = parse_xml(
                '<a:fld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'id="{1F1E2C48-0C1A-4E9C-9D2E-2B7F4A6D5C31}" type="slidenum">'
                "<a:t>1</a:t></a:fld>"
            )
            run._r.addprevious(campo)  # noqa: SLF001
            run.text = ""
            return

    # -- interface de conteúdo --------------------------------------------------------

    def section(self, title: str, subtitle: str = "") -> None:
        """Slide divisor de seção."""
        slide = self._novo_slide(_LAYOUT_SECAO)
        slide.shapes.title.text = title
        if subtitle and len(slide.placeholders) > 1:
            slide.placeholders[1].text_frame.text = subtitle

    def bullets(self, title: str, items: list[str], *, size_pt: int = 20) -> None:
        """Slide de marcadores.

        Parameters
        ----------
        title : str
            Título do slide.
        items : list[str]
            Marcadores. Um item iniciado por ``"- "`` vira subitem.
        size_pt : int, optional
            Corpo do texto.

        Raises
        ------
        ValueError
            Se houver marcadores demais ou um marcador longo demais. O Manual pede slides
            enxutos, e um aviso ignorável não faz cumprir isso.
        """
        principais = [i for i in items if not i.startswith("- ")]
        if len(principais) > MAX_BULLETS:
            raise ValueError(
                f"O slide '{title}' tem {len(principais)} marcadores e o limite é "
                f"{MAX_BULLETS}. O Manual pede slides que guiem a fala, não que a "
                "substituam."
            )
        longos = [i for i in items if len(i) > MAX_BULLET_CHARS]
        if longos:
            raise ValueError(
                f"O slide '{title}' tem marcador com {len(longos[0])} caracteres, acima de "
                f"{MAX_BULLET_CHARS}: {longos[0][:80]}…"
            )

        slide = self._novo_slide(_LAYOUT_TITULO_CONTEUDO)
        slide.shapes.title.text = title
        quadro = slide.placeholders[1].text_frame
        quadro.clear()
        for posicao, item in enumerate(items):
            subitem = item.startswith("- ")
            texto = item[2:] if subitem else item
            paragrafo = quadro.paragraphs[0] if posicao == 0 else quadro.add_paragraph()
            paragrafo.text = texto
            paragrafo.level = 1 if subitem else 0
            for run in paragrafo.runs:
                run.font.size = Pt(size_pt - 2 if subitem else size_pt)

    def figure(self, title: str, image: str | Path, caption: str = "") -> None:
        """Slide de figura, centralizada e ajustada à área útil."""
        slide = self._novo_slide(_LAYOUT_BRANCO)
        largura_slide = self.presentation.slide_width
        altura_slide = self.presentation.slide_height

        caixa = slide.shapes.add_textbox(Cm(1.5), Cm(0.8), largura_slide - Cm(3.0), Cm(1.6))
        paragrafo = caixa.text_frame.paragraphs[0]
        paragrafo.text = title
        paragrafo.runs[0].font.size = Pt(26)
        paragrafo.runs[0].font.bold = True

        # A imagem é escalada para caber na área útil preservando a proporção: passar
        # apenas a largura estoura a altura em figuras de painel, e passar as duas
        # distorce o gráfico.
        # A altura disponível desconta as três faixas que não são da figura: a margem
        # superior com o título, o espaço da legenda e o rodapé com o logotipo. A versão
        # anterior descontava só a legenda, e a legenda ia parar em cima do logotipo.
        disponivel_largura = largura_slide - Cm(4.0)
        disponivel_altura = altura_slide - _TOPO_FIGURA - (
            _RODAPE_COM_LEGENDA if caption else _RODAPE_SEM_LEGENDA
        )
        imagem = slide.shapes.add_picture(str(image), Cm(2.0), _TOPO_FIGURA)
        # Sem teto de ampliação. As figuras são exportadas na largura de coluna de
        # periódico — 85 a 174 mm —, e mantê-las no tamanho nativo faz a figura ocupar um
        # terço da área útil de um slide de 33 cm, com o texto do gráfico ilegível a
        # distância. Elas são PNG de 600 dpi: há resolução de sobra para ampliar.
        escala = min(disponivel_largura / imagem.width, disponivel_altura / imagem.height)
        imagem.width = Emu(int(imagem.width * escala))
        imagem.height = Emu(int(imagem.height * escala))
        imagem.left = Emu(int((largura_slide - imagem.width) / 2))
        imagem.top = _TOPO_FIGURA

        if caption:
            topo = Emu(int(imagem.top + imagem.height)) + Cm(0.3)
            rodape = slide.shapes.add_textbox(
                Cm(2.0), topo, largura_slide - Cm(4.0), Cm(1.4)
            )
            linha = rodape.text_frame.paragraphs[0]
            linha.text = caption
            linha.runs[0].font.size = Pt(13)
            rodape.text_frame.word_wrap = True

    def table(self, title: str, frame: Any, *, size_pt: int = 13) -> None:  # noqa: ANN401
        """Slide de tabela, a partir de um ``DataFrame``.

        Raises
        ------
        ValueError
            Se a tabela tiver mais linhas do que ``MAX_TABLE_ROWS``. Uma tabela de dezesseis
            linhas não é lida em um minuto de fala, e o PowerPoint a deixa transbordar sem
            avisar: a altura das formas continua dentro do slide enquanto o texto renderizado
            já saiu pela borda.
        """
        if frame.shape[0] + 1 > MAX_TABLE_ROWS:
            raise ValueError(
                f"A tabela do slide '{title}' tem {frame.shape[0] + 1} linhas e o limite é "
                f"{MAX_TABLE_ROWS}. Leve o recorte inteiro para o TCC e traga aqui as linhas "
                "que decidem."
            )
        slide = self._novo_slide(_LAYOUT_BRANCO)
        largura_slide = self.presentation.slide_width

        caixa = slide.shapes.add_textbox(Cm(1.5), Cm(0.8), largura_slide - Cm(3.0), Cm(1.6))
        paragrafo = caixa.text_frame.paragraphs[0]
        paragrafo.text = title
        paragrafo.runs[0].font.size = Pt(26)
        paragrafo.runs[0].font.bold = True

        linhas, colunas = frame.shape[0] + 1, frame.shape[1]
        forma = slide.shapes.add_table(
            linhas,
            colunas,
            Cm(1.5),
            Cm(2.8),
            largura_slide - Cm(3.0),
            Cm(1.0) * linhas,
        )
        tabela = forma.table
        # O estilo padrão de tabela do PowerPoint é amarelo-alaranjado, e o template do MBA
        # é cinza e preto: a tabela chegava ao slide gritando numa paleta que não é a do
        # trabalho. O Manual pede cuidado com cor, e a correção é pintar as células em vez
        # de aceitar o tema herdado.
        tabela.first_row = True
        tabela.horz_banding = False
        for j, nome in enumerate(frame.columns):
            celula = tabela.cell(0, j)
            celula.text = str(nome)
            celula.fill.solid()
            celula.fill.fore_color.rgb = _CABECALHO
            for p in celula.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size_pt)
                    run.font.bold = True
                    run.font.color.rgb = _TEXTO_CABECALHO
        for i, (_, linha) in enumerate(frame.iterrows(), start=1):
            for j, valor in enumerate(linha):
                celula = tabela.cell(i, j)
                celula.text = "" if valor is None else str(valor)
                celula.fill.solid()
                celula.fill.fore_color.rgb = _LINHA_PAR if i % 2 == 0 else _LINHA_IMPAR
                for p in celula.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(size_pt)
                        run.font.color.rgb = _TEXTO_CORPO

    # -- gravação ---------------------------------------------------------------------

    @property
    def slide_count(self) -> int:
        """Slides que a apresentação terá, descontando o exemplo do template."""
        return len(self.presentation.slides._sldIdLst) - len(self._descartaveis)  # noqa: SLF001

    def save(self, path: str | Path) -> Path:
        """Ordena os slides do template e grava a apresentação.

        Nesta ordem, e por um motivo: descartar o slide de exemplo antes de os slides
        novos existirem liberava o seu ``rId`` para reaproveitamento, e o pacote saía com
        parte duplicada. Aqui o descarte é a última coisa que acontece.
        """
        if self._encerramento is not None:
            # `append` move o elemento dentro da própria árvore: ele nunca sai, de modo
            # que o `rId` continua apontando para a parte certa.
            self._lista_de_slides.append(self._encerramento)
        for elemento in self._descartaveis:
            self.presentation.part.drop_rel(elemento.rId)
            self._lista_de_slides.remove(elemento)
        self._descartaveis = []
        # Os metadados herdados do template identificam outra pessoa como autora.
        props = self.presentation.core_properties
        props.author = self.author
        props.last_modified_by = self.author
        props.title = self.title
        props.comments = ""
        destino = Path(path)
        destino.parent.mkdir(parents=True, exist_ok=True)
        self.presentation.save(str(destino))
        return destino

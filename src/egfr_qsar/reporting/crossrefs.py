"""Integridade das referências cruzadas de figura e tabela, nas duas direções.

As duas, e é o ponto deste módulo. A primeira versão desta checagem verificava apenas que
toda "Figura N" citada no texto existia como legenda — e passava num documento em que
**oito das catorze figuras nunca eram citadas**. Uma figura que o texto não chama é uma
figura que o leitor não sabe quando olhar, e nenhum outro portão do projeto via isso.

Os dois defeitos que o módulo pega têm causas diferentes:

*Citação sem destino* aparece quando o número é digitado à mão e uma figura é inserida
acima dele — o número sobrevive e passa a apontar para outra coisa. Foi o que aconteceu com
o diagrama de diferença crítica, escrito como "Figura 5" e gravado como Figura 7.

*Legenda sem citação* aparece quando a figura é acrescentada ao gerador sem que o parágrafo
vizinho a mencione, que é o caminho natural de quem está resolvendo a lacuna de uma figura
que faltava.

O plural conta como citação: "as Figuras 5 e 6 trazem…" chama duas figuras, e um padrão que
exigisse singular seguido de dígito não veria nenhuma das duas.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["CrossRefLabels", "check_cross_references"]


class CrossRefLabels:
    """Rótulos de figura e tabela no idioma do documento.

    Attributes
    ----------
    figure, table : str
        Forma singular, como aparece no início da legenda.
    plural_suffix : str
        Sufixo que forma o plural. Em português e em inglês é ``"s"``.
    """

    def __init__(self, figure: str, table: str, plural_suffix: str = "s") -> None:
        self.figure = figure
        self.table = table
        self.plural_suffix = plural_suffix

    @property
    def both(self) -> tuple[str, str]:
        """Os dois rótulos, na ordem em que são reportados."""
        return (self.figure, self.table)


#: Rótulos do TCC, em português.
PT = CrossRefLabels("Figura", "Tabela")

#: Rótulos do artigo, em inglês.
EN = CrossRefLabels("Figure", "Table")


def check_cross_references(path: str | Path, labels: CrossRefLabels) -> list[str]:
    """Confere as referências cruzadas de um ``.docx`` gravado, nas duas direções.

    Parameters
    ----------
    path : str | Path
        Caminho do documento já gravado. A checagem é feita sobre o arquivo, e não sobre o
        objeto em memória: é o arquivo que vai para a banca.
    labels : CrossRefLabels
        Rótulos no idioma do documento.

    Returns
    -------
    list[str]
        Uma descrição por problema: citação sem destino, ou legenda sem citação.
    """
    from docx import Document

    documento = Document(str(path))
    textos = [paragrafo.text.strip() for paragrafo in documento.paragraphs]

    figura, tabela = labels.both
    sufixo = labels.plural_suffix
    inicio_legenda = re.compile(rf"^({figura}|{tabela})\s+(\d+)[.\s]")
    # Uma citação pode trazer vários números: "Figuras 5 e 6", "Tables 2, 3 and 4".
    citacao = re.compile(
        rf"\b({figura}|{tabela}){sufixo}?\s+((?:\d+)(?:\s*(?:,|e|and)\s*\d+)*)"
    )

    legendas: dict[str, set[int]] = {figura: set(), tabela: set()}
    for texto in textos:
        encontrado = inicio_legenda.match(texto)
        if encontrado:
            legendas[encontrado.group(1)].add(int(encontrado.group(2)))

    problemas: list[str] = []
    citadas: dict[str, set[int]] = {figura: set(), tabela: set()}
    for texto in textos:
        if inicio_legenda.match(texto):
            continue
        for tipo, lista in citacao.findall(texto):
            for numero in re.findall(r"\d+", lista):
                citadas[tipo].add(int(numero))
                if int(numero) not in legendas[tipo]:
                    problemas.append(
                        f"{tipo} {numero} citada e inexistente, em: {texto[:80]}..."
                    )

    for tipo in (figura, tabela):
        for numero in sorted(legendas[tipo] - citadas[tipo]):
            problemas.append(f"{tipo} {numero} inserida e nunca citada no texto")
    return problemas

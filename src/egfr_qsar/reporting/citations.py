"""Citações no estilo "autor, ano" e verificação bidirecional com as referências.

O manual da USP/Esalq exige que **todo trabalho citado no texto conste das Referências
e que todo trabalho referenciado esteja citado no texto** (itens 17 e 18). As duas
direções são fáceis de violar em um documento gerado por programa: basta acrescentar
uma referência à bibliografia e esquecer de citá-la, ou citar uma chave que não existe.

Este módulo resolve as duas de uma vez. O texto carrega marcadores ``[[chave]]``; o
resolvedor os substitui pela citação formatada, registra a chave como usada, e ao final
compara o conjunto de chaves citadas com o conjunto de chaves disponíveis. Uma chave
citada e inexistente vira erro; uma referência nunca citada é excluída da lista final,
que é o comportamento que o manual pede.

Formas de citação, conforme o item 17.2:

- ``[[chave]]`` no fim da frase, entre parênteses: ``(Fourches et al., 2010)``
- ``[[chave|n]]`` no meio da frase, forma narrativa: ``Fourches et al. (2010)``
- ``[[a;b;c]]`` para várias obras, em ordem alfabética e separadas por ponto e vírgula
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "format_author_list",
    "format_reference_tcc",
    "reference_inputs",
    "normalise_author",
    "sentence_case",
    "CitationResolver",
    "CitationError",
]

_MARKER = re.compile(r"\[\[([^\]|]+)(\|n)?\]\]")


class CitationError(RuntimeError):
    """Erro de integridade de citação: chave citada que não existe na bibliografia."""


def normalise_author(author: dict[str, Any]) -> dict[str, str]:
    """Devolve ``{"family", "given"}`` a partir de um registro de autoria heterogêneo.

    O Crossref separa sobrenome e prenome; o DataCite, usado para software e preprints,
    frequentemente devolve o nome completo no campo de sobrenome. A separação aqui é
    deliberadamente conservadora: só divide nomes de duas partes, ou de três em que a do
    meio é uma inicial. "World Health Organization" não é dividido, e é isso que se quer.

    Parameters
    ----------
    author : dict
        Registro de autoria em CSL-JSON.

    Returns
    -------
    dict[str, str]
        Sobrenome e prenome, este possivelmente vazio no caso de autoria corporativa.
    """
    family = str(author.get("family", "")).strip()
    given = str(author.get("given", "")).strip()
    if given or not family:
        return {"family": family, "given": given}

    tokens = family.split()
    is_initial = (
        len(tokens) == 3 and tokens[1].rstrip(".").isalpha() and len(tokens[1].rstrip(".")) == 1
    )
    if len(tokens) == 2 or is_initial:
        return {"family": tokens[-1], "given": " ".join(tokens[:-1])}
    return {"family": family, "given": ""}


def format_author_list(authors: list[dict[str, Any]], *, style: str = "tcc") -> str:
    """Formata a lista de autoria de uma referência.

    ``style="tcc"`` produz ``Sobrenome, I.I.; Sobrenome, I.`` (iniciais coladas, como nos
    exemplos do item 19); ``style="article"``
    produz ``Sobrenome II, Sobrenome I``. Autoria corporativa sai sem vírgula pendurada
    nos dois estilos.

    Parameters
    ----------
    authors : list[dict]
        Registros de autoria em CSL-JSON.
    style : str, optional
        ``tcc`` ou ``article``.

    Returns
    -------
    str
        Lista formatada, ou string vazia se não houver autoria.
    """
    parts: list[str] = []
    for raw in authors:
        person = normalise_author(raw)
        if not person["family"]:
            continue
        initials = "".join(token[0].upper() for token in person["given"].split() if token)
        if not initials:
            parts.append(person["family"])
        elif style == "article":
            parts.append(f"{person['family']} {initials}")
        else:
            parts.append(person["family"] + ", " + "".join(f"{c}." for c in initials))
    return ("; " if style == "tcc" else ", ").join(parts)


#: Palavras que mantêm a inicial maiúscula na caixa de frase: nomes próprios que aparecem
#: em títulos da bibliografia deste trabalho.
_PROPER_NOUNS = frozenset(
    {
        "python", "bayesian", "gaussian", "murcko", "tanimoto", "lipinski", "shapley",
        "nemenyi", "friedman", "wilcoxon", "morgan", "tensorflow", "pytorch", "kaggle",
        "ki", "chembl", "pubchem", "zenodo",
    }
)  # fmt: skip


_SELF_REPORTED = re.compile(r"^(?P<j>.+?)\s+(?P<v>\d+)(?:\((?P<n>[^)]*)\))?:(?P<p>\S+)$")
_JOURNALS = {
    "JMLR": "Journal of Machine Learning Research",
    "NeurIPS": "Advances in Neural Information Processing Systems",
    "PMLR": "Proceedings of Machine Learning Research",
    "NIPS": "Advances in Neural Information Processing Systems",
    "ICLR": "International Conference on Learning Representations",
    "Scand J Stat": "Scandinavian Journal of Statistics",
    "arXiv": "arXiv preprint",
}


def sentence_case(title: str) -> str:
    """Converte título em Caixa Alta de Palavras para caixa de frase (item 19.1).

    O Manual pede só a primeira letra maiúscula. Siglas, termos com maiúscula interna
    (``ChEMBL``, ``AutoDock``), números e nomes próprios conhecidos são preservados. Um
    título que já está em caixa de frase passa sem alteração.
    """
    title = re.sub(r"\s*</?(?:sub|sup)>", "", title)
    title = re.sub(r"</i>\s*<i>", "", title)
    title = re.sub(r"</?[^>]+>", "", title)
    words = " ".join(title.split()).split(" ")
    long_words = [w for w in words if len(w) > 3 and w.isalpha()]
    capitalised = sum(1 for w in long_words if w[0].isupper())
    if long_words and capitalised / len(long_words) < 0.6:
        return " ".join(words)
    out: list[str] = []
    new_sentence = True
    for word in words:
        core = word.strip("()[]{}\"'“”:;,.")
        pieces = core.split("-")
        keep = (
            len(core) > 1
            and (
                any(len(piece) > 1 and any(ch.isupper() for ch in piece[1:]) for piece in pieces)
                or any(ch.isdigit() for ch in core)
            )
        ) or core.lower() in _PROPER_NOUNS
        if keep:
            out.append(word)
        elif "-" in word:
            head, *rest = word.split("-")
            head = head[:1].upper() + head[1:].lower() if new_sentence else head.lower()
            out.append("-".join([head] + [t.lower() for t in rest]))
        elif new_sentence and word:
            out.append(word[0].upper() + word[1:].lower())
        else:
            out.append(word.lower())
        new_sentence = word.endswith((".", "?"))
    return " ".join(out)


_MONTHS_PT = (
    "jan.", "fev.", "mar.", "abr.", "maio", "jun.",
    "jul.", "ago.", "set.", "out.", "nov.", "dez.",
)  # fmt: skip

#: Autores corporativos citados por sigla. A primeira citação traz o nome por extenso com a
#: sigla entre colchetes e as seguintes só a sigla (itens 17.2 e 19.2 do Manual).
_CORPORATE = {"OECD": "Organisation for Economic Co-operation and Development [OECD]"}


def _access_date(iso: str | None) -> str:
    """Converte ``2026-09-10`` em ``10 set. 2026``, o formato de data do Manual."""
    try:
        year, month, day = (int(x) for x in str(iso).split("-")[:3])
        return f"{day:02d} {_MONTHS_PT[month - 1]} {year}"
    except (ValueError, IndexError):
        return "04 out. 2026"


def format_reference_tcc(
    item: dict[str, Any],
    meta: dict[str, Any] | None = None,
    override: dict[str, Any] | None = None,
    accessed: str | None = None,
) -> str:
    """Formata uma referência conforme o item 19 do Manual.

    Três modelos: periódico (19.1), ``Autor. Ano. Título. Periódico volume(número):
    páginas.``; relatório ou documento online (19.2), ``... Disponível em: <url>. Acesso
    em: dd mês. aaaa.``; e trabalho em evento (19.6), ``... In: Evento, ano, Cidade, UF,
    País. Anais... p. X-Y.`` Todos os autores entram na lista, sem "et al.".

    Parameters
    ----------
    item : dict
        Entrada em CSL-JSON.
    meta : dict, optional
        Metadados do Crossref: ``container``, ``volume``, ``issue``, ``page``, ``title``.
    override : dict, optional
        Dados que o Crossref não traz (evento, cidade, páginas, título completo).
    accessed : str, optional
        Data de verificação do DOI, ``AAAA-MM-DD``, usada em "Acesso em".

    Returns
    -------
    str
        A referência, sem quebra de linha.
    """
    meta = meta or {}
    override = override or {}
    people = item.get("author", [])
    corporate = _CORPORATE.get(str((people[0] if people else {}).get("family", "")))
    authors = corporate or format_author_list(people, style="tcc")
    parts = item.get("issued", {}).get("date-parts", [[]])
    year = str(parts[0][0]) if parts and parts[0] else "s.d."
    raw = override.get("title") or meta.get("title") or item.get("title", "")
    title = sentence_case(" ".join(str(raw).split()).rstrip("."))
    stop = "" if title.endswith(("?", "!")) else "."
    head = f"{authors}. {year}. {title}{stop}".replace("..", ".")
    doi = str(item.get("DOI", ""))
    container = override.get("container") or meta.get("container")
    self_reported = _SELF_REPORTED.match(str(item.get("container-title", "")).strip())
    kind = override.get("kind")
    if kind is None:
        online = doi.lower().startswith(("10.48550/", "10.5281/")) or not (
            container or self_reported
        )
        kind = "online" if online else "journal"

    if kind == "event":
        place = override["place"]
        return (
            f"{head} In: {override['event']}, {override['year']}, {place}. "
            f"Anais... p. {override['pages']}."
        )
    if kind == "online":
        link = f"https://doi.org/{doi}" if doi else ""
        return f"{head} Disponível em: <{link}>. Acesso em: {_access_date(accessed)}."

    volume = override.get("volume") or meta.get("volume")
    issue = override.get("issue") or meta.get("issue")
    pages = str(override.get("pages") or meta.get("page") or "").replace("–", "-")
    if not container and self_reported:
        journal = _JOURNALS.get(self_reported["j"], self_reported["j"])
        volume, issue = self_reported["v"], self_reported["n"]
        pages = pages or self_reported["p"].replace("–", "-")
    else:
        container = html.unescape(str(container))
        journal = _JOURNALS.get(container, container)
    text = f"{head} {journal}"
    if volume:
        text += f" {volume}"
        text += f"({issue})" if issue else ""
    if pages:
        text += f": {pages}"
    return text + "."


def reference_inputs(root: str | Path = "docs/bibliography") -> tuple[dict, dict, dict]:
    """Lê os três arquivos de apoio das referências: Crossref, ajustes e datas de verificação.

    Returns
    -------
    tuple[dict, dict, dict]
        Metadados do Crossref por DOI, ajustes por chave e data de verificação por DOI.
    """
    base = Path(root)

    def load(name: str) -> dict:
        path = base / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    cache = load("verification-cache.json")
    verified = {v["doi"]: v.get("verified_at") for v in cache.values() if v.get("doi")}
    return load("crossref-metadata.json"), load("reference-overrides.json"), verified


@dataclass
class CitationResolver:
    """Resolve marcadores de citação e registra o uso de cada chave.

    Parameters
    ----------
    entries : dict[str, dict]
        Bibliografia em CSL-JSON, indexada pela chave.
    aliases : dict[str, str]
        Mapa de chaves absorvidas na deduplicação por DOI para a chave sobrevivente.
    language : str
        Idioma do documento. Define o conector entre dois sobrenomes — ``Rogers e Hahn``
        no TCC, ``Rogers and Hahn`` no manuscrito em inglês. O mesmo resolvedor serve aos
        dois documentos, e é por aqui que o conector português vaza para o artigo.
    """

    entries: dict[str, dict[str, Any]]
    aliases: dict[str, str] = field(default_factory=dict)
    used: set[str] = field(default_factory=set)
    introduced: set[str] = field(default_factory=set)
    unknown: set[str] = field(default_factory=set)
    language: str = "pt"

    @classmethod
    def from_files(
        cls,
        csl_json: str | Path,
        aliases_path: str | Path | None = None,
        *,
        language: str = "pt",
    ) -> CitationResolver:
        """Constrói o resolvedor a partir dos artefatos da bibliografia.

        Parameters
        ----------
        csl_json : str | Path
            Arquivo CSL-JSON gerado pelo verificador de bibliografia.
        aliases_path : str | Path | None, optional
            Mapa de chaves fundidas, se existir.
        language : str, optional
            ``pt`` ou ``en``; define o conector entre dois sobrenomes.

        Returns
        -------
        CitationResolver

        Raises
        ------
        FileNotFoundError
            Se o CSL-JSON não existir — sem bibliografia verificada não se cita nada.
        """
        path = Path(csl_json)
        if not path.is_file():
            raise FileNotFoundError(
                f"Bibliografia verificada não encontrada: {path}. "
                "Rode scripts/bibliography/build_bibliography.py antes."
            )
        items = json.loads(path.read_text(encoding="utf-8"))
        entries = {item["id"]: item for item in items}

        aliases: dict[str, str] = {}
        if aliases_path and Path(aliases_path).is_file():
            aliases = json.loads(Path(aliases_path).read_text(encoding="utf-8"))
        return cls(entries=entries, aliases=aliases, language=language)

    # -- formatação ----------------------------------------------------------------

    def _authors_and_year(self, key: str) -> tuple[str, str]:
        """Devolve o texto de autoria e o ano de uma chave, conforme o item 17.2."""
        entry = self.entries[key]
        families = [
            normalise_author(a)["family"] for a in entry.get("author", []) if a.get("family")
        ]
        parts = entry.get("issued", {}).get("date-parts", [[]])
        year = str(parts[0][0]) if parts and parts[0] else "n.d."

        if not families:
            return entry.get("container-title", key), year
        if len(families) == 1:
            return families[0], year
        if len(families) == 2:
            connector = "and" if self.language == "en" else "e"
            return f"{families[0]} {connector} {families[1]}", year
        # Três ou mais: apenas o primeiro sobrenome seguido de "et al." (sem itálico).
        return f"{families[0]} et al.", year

    def _sort_key(self, key: str) -> tuple[str, str]:
        """Chave de ordenação alfabética por sobrenome e ano, para citações múltiplas."""
        authors, year = self._authors_and_year(key)
        return authors.lower(), year

    def _resolve_key(self, key: str) -> str:
        """Aplica o mapa de chaves fundidas e valida a existência."""
        resolved = self.aliases.get(key, key)
        if resolved not in self.entries:
            self.unknown.add(key)
            return key
        self.used.add(resolved)
        return resolved

    def _format(self, keys: list[str], *, narrative: bool) -> str:
        """Formata uma citação com uma ou mais obras."""
        resolved = [self._resolve_key(k.strip()) for k in keys]
        valid = [k for k in resolved if k in self.entries]
        if not valid:
            return "[CITAÇÃO NÃO RESOLVIDA: " + ", ".join(keys) + "]"

        # Item 17.2: várias obras são citadas em ordem alfabética, separadas por ponto
        # e vírgula, com as de autor único precedendo as de autores múltiplos.
        valid.sort(key=lambda k: (("et al." in self._authors_and_year(k)[0]), self._sort_key(k)))

        def shown(key: str) -> str:
            who = self._authors_and_year(key)[0]
            if who in _CORPORATE and who not in self.introduced and self.language == "pt":
                self.introduced.add(who)
                return _CORPORATE[who]
            return who

        if narrative and len(valid) == 1:
            return f"{shown(valid[0])} ({self._authors_and_year(valid[0])[1]})"
        body = "; ".join(f"{shown(k)}, {self._authors_and_year(k)[1]}" for k in valid)
        return f"({body})"

    def resolve(self, text: str) -> str:
        """Substitui todos os marcadores de citação de um texto.

        Parameters
        ----------
        text : str
            Texto com marcadores ``[[chave]]`` ou ``[[chave|n]]``.

        Returns
        -------
        str
            Texto com as citações formatadas no estilo "autor, ano".
        """

        def replace(match: re.Match[str]) -> str:
            keys = match.group(1).split(";")
            return self._format(keys, narrative=match.group(2) is not None)

        return _MARKER.sub(replace, text)

    # -- verificação ---------------------------------------------------------------

    def cited_entries(self) -> list[dict[str, Any]]:
        """Entradas efetivamente citadas, em ordem alfabética de autoria."""
        return sorted(
            (self.entries[k] for k in self.used),
            key=lambda item: (
                (item.get("author") or [{}])[0].get("family", "").lower(),
                str(item.get("issued", {}).get("date-parts", [[""]])[0][0]),
            ),
        )

    def check(self, *, strict: bool = True) -> dict[str, Any]:
        """Verifica a integridade nas duas direções exigidas pelo manual.

        Parameters
        ----------
        strict : bool, optional
            Se ``True``, levanta exceção quando há chave citada e inexistente.

        Returns
        -------
        dict
            ``citadas``, ``disponiveis``, ``nao_citadas`` e ``inexistentes``.

        Raises
        ------
        CitationError
            Se ``strict`` e houver citação para uma chave que não existe.
        """
        uncited = sorted(set(self.entries) - self.used)
        report = {
            "citadas": len(self.used),
            "disponiveis": len(self.entries),
            "nao_citadas": uncited,
            "inexistentes": sorted(self.unknown),
        }
        if self.unknown and strict:
            raise CitationError(
                "Citação para chaves inexistentes na bibliografia verificada: "
                + ", ".join(sorted(self.unknown))
            )
        logger.info(
            "Integridade de citação: %d chaves citadas de %d disponíveis; "
            "%d referências não citadas serão excluídas da lista final.",
            len(self.used),
            len(self.entries),
            len(uncited),
        )
        return report

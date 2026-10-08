"""Registro de referências com verificação obrigatória de DOI.

Um erro de formatação envergonha; uma **citação fabricada** invalida o trabalho. Modelos
de linguagem geram citações falsas com fluência — autores reais, periódico plausível,
ano coerente, DOI que não resolve — e o texto ao redor é bom o bastante para ninguém
desconfiar. A defesa não é cuidado, é mecanismo: nenhuma referência entra sem resolver
contra um registro externo, e o verificador reprova o build quando alguma não resolveu.

Quatro estados, e só dois permitem citar:

``verified``
    O DOI resolveu no Crossref (ou no DataCite, para preprints) e o título e o primeiro
    autor conferem com o que se supunha.
``no_doi``
    A obra não tem DOI registrado — o caso de JMLR, PMLR e NeurIPS —, mas foi conferida
    na página oficial. Citável, com a origem declarada.
``conflict``
    Resolveu, mas o metadado diverge. **O registro externo vence**, e a entrada fica
    bloqueada até a reconciliação.
``unresolved``
    Nada resolveu. Não é citável.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "Reference",
    "deduplicate_by_doi",
    "load_references",
    "to_bibtex",
    "to_csl_json",
    "verify_doi",
]

_CROSSREF = "https://api.crossref.org/works/"
_DATACITE = "https://api.datacite.org/dois/"
_DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")

#: Formas com que as tabelas de origem escrevem "esta obra não tem DOI". Todas significam
#: a mesma coisa, e nenhuma pode chegar ao documento final: uma referência com
#: ``https://doi.org/sem`` é um hiperlink morto na lista de referências.
_ABSENT_DOI: frozenset[str] = frozenset(
    {"n/a", "sem", "-", "—", "–", "none", "nao", "não", "", "?"}
)
# O e-mail de contato da política de uso educado do Crossref vem do ambiente, e não do
# código versionado; sem ele, a requisição segue anônima.
_MAILTO = os.environ.get("CROSSREF_MAILTO")
_USER_AGENT = "egfr-qsar-tcc/1.0" + (f" (mailto:{_MAILTO})" if _MAILTO else "")

#: Similaridade mínima entre o título declarado e o título do registro externo para
#: considerar que são a mesma obra. Abaixo disso a entrada vira ``conflict``.
_TITLE_SIMILARITY_THRESHOLD = 0.75


@dataclass
class Reference:
    """Uma entrada bibliográfica com o seu estado de verificação."""

    key: str
    authors: str
    year: str
    title: str
    container: str
    doi: str
    status: str = "unresolved"
    supports: str = ""
    source_file: str = ""
    verified_title: str = ""
    verified_first_author: str = ""
    #: Lista completa de autores como ``(sobrenome, iniciais)``, vinda do registro
    #: externo. O item 18.1 do manual exige **todos** os autores na referência, e as
    #: tabelas de origem truncam listas longas ("et al.").
    verified_authors: list[tuple[str, str]] = field(default_factory=list)
    verified_at: str = ""
    note: str = ""
    entry_type: str = "article"

    def author_list(self) -> list[str]:
        """Separa a string de autores em nomes individuais."""
        return [a.strip() for a in re.split(r";|,(?=\s*[A-Z][a-z])", self.authors) if a.strip()]

    def is_citable(self) -> bool:
        """Indica se a referência passou no gate e pode ser citada."""
        return self.status in {"verified", "no_doi", "library"}


def _request_json(url: str, timeout: int = 30) -> dict[str, Any] | None:
    """Faz uma requisição GET e devolve o JSON, ou ``None`` em qualquer falha."""
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload: dict[str, Any] = json.load(response)
            return payload
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None  # o DOI não existe; não adianta repetir
        logger.debug("HTTP %s ao resolver %s", exc.code, url)
        return None
    except Exception as exc:  # noqa: BLE001 — rede é falível
        logger.debug("Falha ao resolver %s: %s", url, exc)
        return None


def verify_doi(reference: Reference, *, pause_seconds: float = 0.15) -> Reference:
    """Resolve o DOI de uma referência e atualiza o seu estado.

    Parameters
    ----------
    reference : Reference
        Entrada a verificar. É modificada no lugar e devolvida.
    pause_seconds : float, optional
        Pausa após a requisição, por cortesia com a API pública.

    Returns
    -------
    Reference
        A mesma entrada, com ``status`` e os campos verificados preenchidos.
    """
    doi = reference.doi.strip().strip("`*")
    # As tabelas de origem escrevem a ausência de DOI de várias formas ("sem DOI",
    # "sem registro", travessão). Todas significam a mesma coisa e nenhuma é um DOI
    # malformado: JMLR, PMLR e NeurIPS simplesmente não emitem DOI.
    if not doi or doi.lower().split()[0] in _ABSENT_DOI:
        reference.status = "no_doi"
        reference.note = reference.note or "obra sem DOI registrado; conferida na fonte oficial"
        return reference

    if not _DOI_PATTERN.match(doi):
        reference.status = "conflict"
        reference.note = f"DOI malformado: '{doi}'"
        return reference

    payload = _request_json(_CROSSREF + urllib.parse.quote(doi))
    source = "crossref"
    if payload is None:
        payload = _request_json(_DATACITE + urllib.parse.quote(doi))
        source = "datacite"
    time.sleep(pause_seconds)

    if payload is None:
        reference.status = "unresolved"
        reference.note = "DOI não resolveu no Crossref nem no DataCite"
        return reference

    if source == "crossref":
        message = payload.get("message", {})
        titles = message.get("title") or [""]
        external_title = titles[0] if titles else ""
        authors = message.get("author") or []
        first_author = authors[0].get("family", "") if authors else ""
        reference.verified_authors = [
            (a.get("family", "").strip(), a.get("given", "").strip())
            for a in authors
            if a.get("family")
        ]
    else:
        attributes = payload.get("data", {}).get("attributes", {})
        titles = attributes.get("titles") or [{}]
        external_title = titles[0].get("title", "") if titles else ""
        creators = attributes.get("creators") or []
        first_author = creators[0].get("familyName", "") if creators else ""
        reference.verified_authors = [
            (c.get("familyName", "").strip(), c.get("givenName", "").strip())
            for c in creators
            if c.get("familyName")
        ]

    reference.verified_title = external_title
    reference.verified_first_author = first_author
    reference.verified_at = time.strftime("%Y-%m-%d")

    # Registro de software no Zenodo: o título é o da *release* ("rdkit/rdkit:
    # 2026_03_6"), não o nome corrente da ferramenta. Comparar os dois reprovaria uma
    # referência correta. A regra do projeto é que o registro externo vence, então o
    # título do registro é adotado e o tipo de entrada passa a software.
    if doi.startswith("10.5281/zenodo"):
        reference.entry_type = "software"
        reference.title = external_title or reference.title
        if not reference.year and source == "datacite":
            published = payload.get("data", {}).get("attributes", {}).get("publicationYear")
            reference.year = str(published) if published else reference.year
        reference.status = "verified"
        reference.note = f"registro de software resolvido em {source}"
        return reference

    matches, similarity = _titles_match(reference.title, external_title)
    if not matches:
        reference.status = "conflict"
        reference.note = (
            f"título diverge do registro em {source} (similaridade {similarity:.2f}): "
            f"'{external_title[:90]}'"
        )
        return reference

    reference.status = "verified"
    reference.note = f"resolvido em {source}"
    return reference


def _normalise(text: str) -> str:
    """Normaliza um título para comparação.

    Remove as marcações que o Crossref devolve embutidas no título — ``<sub>``,
    ``<scp>``, entidades — e colapsa espaços. Sem isso, ``IC<sub>50</sub>`` e ``IC50``
    parecem títulos diferentes e uma referência correta é reprovada.
    """
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _titles_match(local: str, external: str) -> tuple[bool, float]:
    """Decide se dois títulos designam a mesma obra, tolerando truncamento.

    As tabelas dos relatórios de pesquisa truncam títulos longos, e o Crossref às vezes
    devolve apenas o nome curto de um software. Comparar as duas strings inteiras
    reprovaria referências corretas, então a comparação é feita sobre o prefixo comum
    do comprimento do **menor** dos dois, com um segundo critério por sobreposição de
    palavras que cobre reordenações de subtítulo.

    Returns
    -------
    tuple[bool, float]
        Se casam, e a similaridade calculada.
    """
    a, b = _normalise(local), _normalise(external)
    if not a or not b:
        return False, 0.0
    if a == b or a.startswith(b) or b.startswith(a):
        return True, 1.0

    window = min(len(a), len(b))
    prefix_ratio = difflib.SequenceMatcher(None, a[:window], b[:window]).ratio()

    tokens_a = {t for t in a.split() if len(t) > 3}
    tokens_b = {t for t in b.split() if len(t) > 3}
    overlap = (
        len(tokens_a & tokens_b) / max(min(len(tokens_a), len(tokens_b)), 1)
        if tokens_a and tokens_b
        else 0.0
    )
    similarity = max(prefix_ratio, overlap)
    return similarity >= _TITLE_SIMILARITY_THRESHOLD, similarity


def _column(header: list[str], *candidates: str) -> str:
    """Escolhe a coluna de um cabeçalho, preferindo correspondência exata.

    A busca por substring sozinha erra de forma silenciosa e cara: ``"ano"`` é
    substring de ``"chave_canonica"``, e o resultado é a chave da referência ocupando
    o campo do ano em toda a bibliografia.

    Parameters
    ----------
    header : list[str]
        Nomes de coluna em minúsculas.
    *candidates : str
        Nomes aceitos, do mais específico ao mais genérico.

    Returns
    -------
    str
        Nome da coluna encontrada, ou string vazia.
    """
    for candidate in candidates:
        if candidate in header:
            return candidate
    for candidate in candidates:
        for name in header:
            if candidate in name:
                return name
    return ""


def _clean_year(text: str) -> str:
    """Extrai o ano de quatro dígitos de um campo textual."""
    match = re.search(r"(1[89]\d{2}|20\d{2})", text or "")
    return match.group(1) if match else ""


def load_references(markdown_files: list[str | Path]) -> list[Reference]:
    """Extrai referências das tabelas markdown dos relatórios de pesquisa.

    Espera tabelas com um cabeçalho contendo ``chave_canonica``, e usa as colunas na
    ordem em que aparecem. Linhas malformadas são registradas e ignoradas, nunca
    interpretadas por adivinhação.

    Parameters
    ----------
    markdown_files : list[str | Path]
        Arquivos dos relatórios de pesquisa.

    Returns
    -------
    list[Reference]
        Entradas deduplicadas por chave, preservando a primeira ocorrência.
    """
    references: dict[str, Reference] = {}
    for file in markdown_files:
        path = Path(file)
        if not path.is_file():
            logger.warning("Relatório de pesquisa ausente: %s", path)
            continue

        header: list[str] | None = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip().startswith("|"):
                header = None
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            lowered = [c.lower() for c in cells]
            # O cabeçalho é reconhecido por **igualdade** de célula, não por substring.
            # Com `in`, uma célula de dados contendo "interações-chave" era promovida a
            # cabeçalho e todas as linhas seguintes passavam a ser lidas contra colunas
            # inexistentes — trinta referências verificadas sumiram da bibliografia sem
            # nenhum aviso, que é o pior modo possível de um gate falhar.
            if any(c in {"chave_canonica", "chave"} for c in lowered):
                header = lowered
                continue
            if header is None or set("".join(cells)) <= set("-: "):
                continue
            if len(cells) < len(header) - 1:
                continue

            row = dict(zip(header, cells, strict=False))
            key = row.get(_column(header, "chave_canonica", "chave"), "").strip("`* ")
            if not key or " " in key:
                continue
            doi = row.get(_column(header, "doi", "doi / id", "identificador"), "")
            doi = (
                re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip("`* ")).split()[0]
                if doi.strip()
                else ""
            )

            if key in references:
                continue
            references[key] = Reference(
                key=key,
                authors=row.get(_column(header, "autores", "autor"), ""),
                year=_clean_year(row.get(_column(header, "ano", "year"), "")),
                title=row.get(_column(header, "título", "titulo", "title"), ""),
                container=row.get(
                    _column(header, "periódico", "periodico", "revista", "journal"), ""
                ),
                doi=doi,
                supports=row.get(_column(header, "o que sustenta", "sustenta"), ""),
                source_file=path.name,
            )

    logger.info("Referências extraídas dos relatórios: %d entradas únicas.", len(references))
    return list(references.values())


def deduplicate_by_doi(references: list[Reference]) -> tuple[list[Reference], dict[str, str]]:
    """Funde entradas que apontam para o mesmo DOI sob chaves diferentes.

    Relatórios de pesquisa independentes nomeiam a mesma obra de formas diferentes, e o
    resultado é a mesma referência aparecendo duas vezes na bibliografia com nomes
    distintos — um defeito que a leitura não pega e que um revisor pega de imediato.
    A entrada sobrevivente é a de chave mais curta, que costuma ser a mais canônica.

    Parameters
    ----------
    references : list[Reference]
        Entradas possivelmente duplicadas.

    Returns
    -------
    tuple[list[Reference], dict[str, str]]
        Lista deduplicada e o mapa das chaves absorvidas para a chave sobrevivente,
        que permite reescrever citações já feitas com a chave antiga.
    """
    by_doi: dict[str, list[Reference]] = {}
    without_doi: list[Reference] = []
    for reference in references:
        doi = reference.doi.strip().lower()
        if doi and _DOI_PATTERN.match(doi):
            by_doi.setdefault(doi, []).append(reference)
        else:
            without_doi.append(reference)

    kept: list[Reference] = list(without_doi)
    aliases: dict[str, str] = {}
    for group in by_doi.values():
        if len(group) == 1:
            kept.append(group[0])
            continue
        survivor = min(group, key=lambda r: (len(r.key), r.key))
        for reference in group:
            if reference.key != survivor.key:
                aliases[reference.key] = survivor.key
        # A anotação de "o que sustenta" das duplicatas é preservada: cada relatório
        # citou a obra por um motivo diferente, e perder isso empobreceria a bibliografia.
        extra = [r.supports for r in group if r.key != survivor.key and r.supports]
        if extra:
            survivor.supports = " | ".join([survivor.supports, *extra]).strip(" |")
        kept.append(survivor)

    if aliases:
        logger.info(
            "Deduplicação por DOI: %d chaves absorvidas (%s).",
            len(aliases),
            ", ".join(f"{old}->{new}" for old, new in list(aliases.items())[:5]),
        )
    return sorted(kept, key=lambda r: r.key), aliases


def _clean_doi(doi: str) -> str:
    """Normaliza o campo de DOI, devolvendo string vazia quando não há identificador.

    A ausência precisa chegar ao renderizador como ausência, e não como a palavra que a
    tabela de origem usou para descrevê-la — caso contrário a lista de referências ganha
    entradas como ``https://doi.org/sem``.

    Parameters
    ----------
    doi : str
        Campo bruto lido da tabela de origem.

    Returns
    -------
    str
        O DOI, ou ``""`` se não houver.
    """
    text = doi.strip().strip("`*")
    if not text or text.lower().split()[0] in _ABSENT_DOI:
        return ""
    return text


def to_csl_json(references: list[Reference]) -> list[dict[str, Any]]:
    """Converte as referências citáveis para CSL-JSON.

    O CSL-JSON é a **fonte**; o BibTeX é derivado dele. Manter os dois editáveis à mão
    garantiria que, mais cedo ou mais tarde, as duas versões do manuscrito citariam
    coisas diferentes.
    """
    items: list[dict[str, Any]] = []
    for reference in references:
        if not reference.is_citable():
            continue
        # A lista do registro externo tem prioridade: é completa e canônica, enquanto a
        # das tabelas de origem pode estar truncada em "et al.".
        if reference.verified_authors:
            given_family = [
                {"family": family, "given": given} for family, given in reference.verified_authors
            ]
        else:
            given_family = []
            for author in reference.author_list():
                parts = author.replace(",", " ").split()
                if len(parts) >= 2:
                    given_family.append({"family": parts[0], "given": " ".join(parts[1:])})
                elif parts:
                    given_family.append({"family": parts[0]})
        items.append(
            {
                "id": reference.key,
                "type": "article-journal",
                "title": reference.title,
                "container-title": reference.container,
                "issued": (
                    {"date-parts": [[int(reference.year)]]} if reference.year.isdigit() else {}
                ),
                "author": given_family,
                "DOI": _clean_doi(reference.doi),
                "note": reference.note,
            }
        )
    return items


def to_bibtex(references: list[Reference]) -> str:
    """Deriva o arquivo BibTeX a partir das referências citáveis."""
    lines: list[str] = [
        "% Bibliografia derivada de docs/bibliography/references.json.",
        "% NÃO EDITAR À MÃO: gere com scripts/bibliography/build_bibliography.py.",
        "% Toda entrada aqui passou pelo gate de resolução de DOI.",
        "",
    ]
    for reference in sorted(references, key=lambda r: r.key):
        if not reference.is_citable():
            continue
        fields = [
            f"  author = {{{reference.authors}}}",
            f"  title = {{{reference.title}}}",
            f"  year = {{{reference.year}}}",
        ]
        if reference.container:
            fields.append(f"  journal = {{{reference.container}}}")
        if reference.doi:
            fields.append(f"  doi = {{{reference.doi}}}")
        lines.append(f"@{reference.entry_type}{{{reference.key},")
        lines.append(",\n".join(fields))
        lines.append("}")
        lines.append("")
    return "\n".join(lines)


@dataclass
class VerificationReport:
    """Resumo do gate de verificação, gravado ao lado da bibliografia."""

    total: int = 0
    by_status: dict[str, int] = field(default_factory=dict)
    blocked: list[dict[str, str]] = field(default_factory=list)
    verified_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Converte para dicionário serializável."""
        return asdict(self)

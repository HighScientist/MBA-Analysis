"""Anotação da variante de EGFR interrogada por cada ensaio do ChEMBL.

O alvo ``CHEMBL203`` agrega, sob um único identificador, ensaios contra o EGFR
selvagem e contra os seus mutantes clinicamente relevantes. Isso não é um defeito do
ChEMBL — o alvo é a mesma proteína —, mas é um problema para QSAR: gefitinibe liga-se
cerca de vinte vezes mais forte ao mutante L858R do que ao selvagem, e o mutante T790M
altera em mais de uma ordem de grandeza a afinidade pelo ATP. Agregar as duas medidas
em uma única mediana de pIC50 mistura regimes farmacológicos distintos e cria variância
que nenhum descritor molecular pode explicar, porque a diferença não está no ligante.

Este módulo recupera a descrição textual de cada ensaio e classifica a variante por
correspondência de padrão. A classificação é **conservadora**: só afirma "selvagem"
quando a descrição diz isso explicitamente; a ausência de menção a mutação vira
``nao_especificada``, e não ``selvagem``.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["EGFR_VARIANTS", "classify_variant", "fetch_assay_descriptions", "annotate_assays"]

_CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data/assay.json"

#: Padrões de reconhecimento por variante, na ordem em que são testados. A ordem
#: importa: o duplo mutante precisa ser testado antes de cada mutação isolada, senão
#: um ensaio de T790M/L858R seria classificado como T790M.
_VARIANT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("T790M/L858R", r"(t790m[^a-z0-9]{0,4}l858r|l858r[^a-z0-9]{0,4}t790m)"),
    ("del19/T790M", r"(del(etion)?\s*19|e746|ex(on)?\s*19)[^.]{0,30}t790m"),
    ("T790M/C797S", r"(t790m[^a-z0-9]{0,4}c797s|c797s[^a-z0-9]{0,4}t790m)"),
    ("C797S", r"c797s"),
    ("T790M", r"t790m"),
    ("L858R", r"l858r"),
    ("del19", r"(del(etion)?\s*19|e746[^a-z0-9]{0,3}a750|ex(on)?\s*19\s*del)"),
    ("L861Q", r"l861q"),
    ("G719S", r"g719[sacd]"),
    ("ins20", r"(ex(on)?\s*20\s*ins|insertion\s*20|d770)"),
    ("outra_mutacao", r"\bmutant\b|\bmutante\b|\bmutation\b"),
    ("selvagem", r"\bwild[\s\-]?type\b|\bwt\b|\bselvagem\b"),
)

#: Rótulos possíveis, na ordem de apresentação em tabelas.
EGFR_VARIANTS: tuple[str, ...] = (
    "selvagem",
    "nao_especificada",
    "L858R",
    "T790M",
    "T790M/L858R",
    "del19",
    "del19/T790M",
    "C797S",
    "T790M/C797S",
    "L861Q",
    "G719S",
    "ins20",
    "outra_mutacao",
)


def classify_variant(description: str | None) -> str:
    """Classifica a variante de EGFR a partir da descrição textual de um ensaio.

    Parameters
    ----------
    description : str | None
        Texto da descrição do ensaio, como vem do ChEMBL.

    Returns
    -------
    str
        Um dos rótulos de :data:`EGFR_VARIANTS`. Descrição ausente ou sem menção a
        variante devolve ``nao_especificada`` — nunca ``selvagem`` por omissão.
    """
    if not isinstance(description, str) or not description.strip():
        return "nao_especificada"
    text = description.lower()
    for label, pattern in _VARIANT_PATTERNS:
        if re.search(pattern, text):
            return label
    return "nao_especificada"


def fetch_assay_descriptions(
    assay_ids: list[str],
    *,
    cache_path: str | Path = "data/external/assay_descriptions.json",
    batch_size: int = 50,
    pause_seconds: float = 0.2,
) -> dict[str, str]:
    """Recupera a descrição de cada ensaio no ChEMBL, com cache em disco.

    Parameters
    ----------
    assay_ids : list[str]
        Identificadores ``CHEMBL...`` dos ensaios.
    cache_path : str | Path, optional
        Arquivo de cache. Uma execução seguinte não repete as chamadas já feitas.
    batch_size : int, optional
        Ensaios por requisição.
    pause_seconds : float, optional
        Pausa entre requisições, por cortesia com o servidor público.

    Returns
    -------
    dict[str, str]
        Mapa de identificador para descrição. Ensaios não recuperados ficam de fora.
    """
    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, str] = {}
    if cache_file.is_file():
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
        logger.info("Cache de descrições de ensaio: %d entradas.", len(cache))

    missing = [a for a in dict.fromkeys(assay_ids) if a and a not in cache]
    if not missing:
        return cache

    logger.info("Buscando descrição de %d ensaios no ChEMBL...", len(missing))
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        query = urllib.parse.urlencode(
            {"assay_chembl_id__in": ",".join(batch), "limit": batch_size, "format": "json"}
        )
        try:
            with urllib.request.urlopen(f"{_CHEMBL_API}?{query}", timeout=60) as response:
                payload = json.load(response)
        except Exception as exc:  # noqa: BLE001 — falha de rede não pode derrubar o pipeline
            logger.warning("Falha ao consultar ensaios %s...: %s", batch[0], exc)
            continue

        for assay in payload.get("assays", []):
            identifier = assay.get("assay_chembl_id")
            if identifier:
                cache[identifier] = assay.get("description") or ""
        if start % (batch_size * 10) == 0:
            cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            logger.info(
                "  %d/%d ensaios recuperados.", min(start + batch_size, len(missing)), len(missing)
            )
        time.sleep(pause_seconds)

    cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("Descrições em cache: %d ensaios.", len(cache))
    return cache


def annotate_assays(
    raw: pd.DataFrame,
    *,
    assay_column: str = "assay_chembl_id",
    cache_path: str | Path = "data/external/assay_descriptions.json",
) -> pd.DataFrame:
    """Acrescenta ``egfr_variant`` e ``assay_description`` à tabela bruta.

    Parameters
    ----------
    raw : pandas.DataFrame
        Tabela bruta do ChEMBL.
    assay_column : str, optional
        Coluna com o identificador do ensaio.
    cache_path : str | Path, optional
        Arquivo de cache das descrições.

    Returns
    -------
    pandas.DataFrame
        Cópia da tabela com as duas colunas novas.

    Raises
    ------
    KeyError
        Se a coluna de ensaio estiver ausente.
    """
    if assay_column not in raw.columns:
        raise KeyError(f"Coluna de ensaio ausente: '{assay_column}'")

    descriptions = fetch_assay_descriptions(
        raw[assay_column].dropna().astype(str).unique().tolist(), cache_path=cache_path
    )
    out = raw.copy()
    out["assay_description"] = out[assay_column].astype(str).map(descriptions).fillna("")
    out["egfr_variant"] = out["assay_description"].map(classify_variant)

    counts = out["egfr_variant"].value_counts()
    logger.info(
        "Variantes de EGFR nos ensaios: %s",
        ", ".join(f"{k}={v}" for k, v in counts.items()),
    )
    return out

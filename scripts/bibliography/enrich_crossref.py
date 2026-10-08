"""Enriquece a bibliografia com volume, número, páginas e nome completo do periódico.

O CSL-JSON de ``build_bibliography.py`` guarda o que basta para verificar que cada DOI
resolve (título, autores, ano). O formato de referência do Manual (item 19.1) exige
também ``volume (número): páginas`` e o nome do periódico por extenso. Esses campos
vêm do Crossref e ficam em ``docs/bibliography/crossref-metadata.json``, um cache que
``build_tcc.py`` lê. O cache é incremental: DOIs já gravados não são consultados de novo.

Uso
---
    python scripts/bibliography/enrich_crossref.py

O e-mail de contato enviado ao Crossref (política de uso educado da API) vem da variável
de ambiente ``CROSSREF_MAILTO``; sem ela, a requisição segue anônima.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

REFERENCES = Path("docs/bibliography/references.json")
OUTPUT = Path("docs/bibliography/crossref-metadata.json")
_CROSSREF = "https://api.crossref.org/works/"


def fetch(doi: str, mailto: str | None) -> dict[str, Any] | None:
    """Consulta um DOI no Crossref e devolve os campos de periódico, ou ``None``."""
    agent = "egfr-qsar-tcc/1.0" + (f" (mailto:{mailto})" if mailto else "")
    request = urllib.request.Request(
        _CROSSREF + urllib.parse.quote(doi), headers={"User-Agent": agent}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            message = json.load(response)["message"]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as erro:
        logger.warning("Crossref não respondeu para %s: %s", doi, erro)
        return None
    containers = message.get("container-title") or []
    titles = message.get("title") or []
    return {
        "type": message.get("type"),
        "container": containers[0] if containers else None,
        "volume": message.get("volume"),
        "issue": message.get("issue"),
        "page": message.get("page") or message.get("article-number"),
        "title": titles[0] if titles else None,
    }


def main() -> int:
    """Atualiza o cache de metadados.

    DOIs que o Crossref não conhece (preprints no arXiv e software no Zenodo, registrados
    no DataCite) ficam sem entrada e são formatados só com o que o CSL-JSON registra; isso
    não é falha, então o código de saída é sempre zero.
    """
    references = json.loads(REFERENCES.read_text(encoding="utf-8"))
    cache: dict[str, Any] = (
        json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.is_file() else {}
    )
    mailto = os.environ.get("CROSSREF_MAILTO")
    missing = 0
    for item in references:
        doi = item.get("DOI")
        if not doi or doi in cache:
            continue
        data = fetch(doi, mailto)
        if data is None:
            missing += 1
            continue
        cache[doi] = data
        time.sleep(0.1)
    OUTPUT.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(cache)} DOIs com metadados; {missing} fora do Crossref.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

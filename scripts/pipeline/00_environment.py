"""Etapa 0 do pipeline — registro do ambiente e da release do ChEMBL.

Um trabalho que se declara reprodutível precisa dizer com o que foi produzido. Esta etapa
grava, num único artefato, as versões das bibliotecas que participam do cálculo e o
identificador da release do ChEMBL corrente no serviço público.

A release importa mais do que parece: "18.363 registros para CHEMBL203" não é uma consulta
reprodutível sem ela, porque o número muda a cada publicação da base. Quando os dados
brutos já existem em disco e são anteriores a esta chamada, a release consultada agora é
gravada como ``chembl_release_consultada`` — o que ela é — e **não** como a release de
origem dos dados, que não é recuperável a posteriori.

Uso
---
    python scripts/pipeline/00_environment.py
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.environment import write_environment
from egfr_qsar.utils.logging import configure_console, get_logger

logger = get_logger(__name__)

_STATUS_URL = "https://www.ebi.ac.uk/chembl/api/data/status.json"


def chembl_status(timeout: int = 30) -> dict[str, Any] | None:
    """Consulta a release corrente do ChEMBL, ou devolve ``None`` se a rede falhar."""
    request = urllib.request.Request(_STATUS_URL, headers={"User-Agent": "egfr-qsar-tcc/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload: dict[str, Any] = json.load(response)
            return payload
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        logger.warning("Não foi possível consultar a release do ChEMBL: %s", exc)
        return None


def main() -> None:
    """Grava o registro de ambiente."""
    configure_console()
    parser = argparse.ArgumentParser(description="Registro de ambiente e release do ChEMBL.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--offline", action="store_true", help="Não consulta o serviço público do ChEMBL."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    destination = Path(cfg.reporting["tables_dir"]) / "ambiente.json"

    extra: dict[str, Any] = {"registrado_em": datetime.now(UTC).isoformat(timespec="seconds")}
    raw = Path(cfg.data_acquisition["raw_output"])
    if raw.is_file():
        extra["dados_brutos"] = {
            "arquivo": str(raw),
            "modificado_em": datetime.fromtimestamp(raw.stat().st_mtime, tz=UTC).isoformat(
                timespec="seconds"
            ),
        }

    if not args.offline:
        status = chembl_status()
        if status:
            extra["chembl_release_consultada"] = {
                "versao": status.get("chembl_db_version"),
                "publicada_em": status.get("chembl_release_date"),
                "consultada_em": extra["registrado_em"],
                "observacao": (
                    "release corrente no momento da consulta; se o arquivo bruto for "
                    "anterior a esta data, ele veio de uma release igual ou anterior"
                ),
            }

    path = write_environment(destination, extra)
    record = json.loads(path.read_text(encoding="utf-8"))
    declared = {k: v for k, v in record["packages"].items() if v}
    print(f"\n=== Ambiente registrado: {path} ===")
    print(f"  python {record['python']} | {len(declared)} pacotes com versão declarada")
    release = record.get("chembl_release_consultada", {}).get("versao")
    print(f"  release do ChEMBL consultada: {release or 'não consultada'}")


if __name__ == "__main__":
    main()

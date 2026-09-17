"""Registro das versões de software que produziram os resultados.

Um manuscrito que afirma ser reprodutível e não declara nenhuma versão de biblioteca não
é reprodutível a partir do que está escrito. A afirmação "as versões estão nos registros
de proveniência" só vale se os registros as contiverem — e conter ``python`` e
``matplotlib`` não basta quando o resultado depende do RDKit, do scikit-learn, do XGBoost
e do Mordred.

Este módulo coleta as versões de tudo que participa do cálculo, mais o identificador da
release do ChEMBL de onde os dados vieram. A coleta é tolerante: uma biblioteca ausente
entra como ``None`` em vez de derrubar a etapa, porque nem toda etapa importa todas.
"""

from __future__ import annotations

import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["RELEVANT_PACKAGES", "collect_versions", "load_environment", "write_environment"]

#: Pacotes cuja versão altera resultado numérico ou estrutural. A lista é a de
#: dependências científicas, não a do ambiente inteiro: declarar as 200 transitivas
#: esconderia as dez que importam.
RELEVANT_PACKAGES: tuple[str, ...] = (
    "rdkit",
    "chembl_structure_pipeline",
    "mordredcommunity",
    "scikit-learn",
    "numpy",
    "scipy",
    "pandas",
    "xgboost",
    "lightgbm",
    "catboost",
    "shap",
    "torch",
    "torch-geometric",
    "transformers",
    "matplotlib",
    "posebusters",
    "meeko",
    "python-docx",
)


def collect_versions() -> dict[str, Any]:
    """Coleta versões de pacote, do interpretador e da plataforma.

    Returns
    -------
    dict
        Bloco serializável com ``python``, ``platform`` e ``packages``.
    """
    packages: dict[str, str | None] = {}
    for name in RELEVANT_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def write_environment(path: str | Path, extra: dict[str, Any] | None = None) -> Path:
    """Grava o registro de ambiente, preservando o que já estiver lá.

    Parameters
    ----------
    path : str | Path
        Arquivo JSON de destino.
    extra : dict | None, optional
        Campos adicionais a fundir no registro — a release do ChEMBL, por exemplo.

    Returns
    -------
    Path
        O caminho gravado.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {}
    if destination.is_file():
        try:
            record = json.loads(destination.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("Registro de ambiente ilegível em %s; será reescrito.", destination)
    record.update(collect_versions())
    record.update(extra or {})
    destination.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    logger.info("Registro de ambiente gravado: %s", destination)
    return destination


def load_environment(path: str | Path) -> dict[str, Any] | None:
    """Lê o registro de ambiente, devolvendo ``None`` se ele não existir."""
    source = Path(path)
    if not source.is_file():
        return None
    try:
        payload: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.warning("Registro de ambiente ilegível: %s", source)
        return None
    return payload

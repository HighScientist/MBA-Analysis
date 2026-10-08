"""Portão de reancoragem: nenhuma energia de ancoragem é usada antes de o protocolo passar.

O relatório gravado pela etapa 5 (``docking_validation.json``) traz ``all_passed``, que só
é verdadeiro quando todo receptor reproduziu a pose cristalográfica abaixo do critério de
RMSD. As etapas que produzem ou consomem energias chamam :func:`require_redocking_passed`,
de modo que a regra vale mesmo quando uma etapa é executada isoladamente e a ordem do DAG
não a protege.
"""

from __future__ import annotations

import json
from pathlib import Path

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["RedockingGateError", "require_redocking_passed"]


class RedockingGateError(RuntimeError):
    """O protocolo de ancoragem não foi validado, ou a validação reprovou."""


def require_redocking_passed(report_path: str | Path) -> None:
    """Falha se a reancoragem não existe ou reprovou em algum receptor.

    Parameters
    ----------
    report_path : str | Path
        Caminho do ``docking_validation.json`` gravado pela etapa 5.

    Raises
    ------
    RedockingGateError
        Se o relatório está ausente, é ilegível, ou ``all_passed`` não é verdadeiro.
    """
    path = Path(report_path)
    if not path.is_file():
        raise RedockingGateError(
            f"Relatório de reancoragem ausente ({path}). Rode a etapa 5 antes de ancorar."
        )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as erro:
        raise RedockingGateError(f"Relatório de reancoragem ilegível ({path}): {erro}") from erro
    if report.get("all_passed") is not True:
        raise RedockingGateError(
            "A reancoragem reprovou em ao menos um receptor; nenhuma energia de ancoragem "
            f"pode ser usada até o protocolo passar ({path})."
        )
    logger.info("Portão de reancoragem aprovado (%s).", path.name)

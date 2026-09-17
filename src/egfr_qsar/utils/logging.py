"""Configuração de logging padronizado do projeto."""

from __future__ import annotations

import logging
import os
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_console() -> None:
    """Força UTF-8 na saída padrão do processo.

    No Windows o console herda a página de código ANSI (cp1252), que não representa
    caracteres comuns deste projeto — acentuação em nomes de etapa, ``≤``, ``±``,
    ``Å``. Sem esta chamada, um ``print`` de tabela derruba o script *depois* de os
    artefatos já terem sido gravados, o que é o pior momento possível para falhar.

    A função é idempotente e silenciosa em plataformas onde a saída já é UTF-8.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        if (getattr(stream, "encoding", "") or "").lower().replace("-", "") != "utf8":
            reconfigure(encoding="utf-8", errors="replace")


def get_logger(name: str) -> logging.Logger:
    """Retorna um logger configurado com formato consistente.

    O nível é lido da variável de ambiente ``LOG_LEVEL`` (padrão ``INFO``).

    Parameters
    ----------
    name : str
        Nome do logger (use ``__name__`` no chamador).

    Returns
    -------
    logging.Logger
        Logger configurado (idempotente: não duplica handlers).
    """
    configure_console()
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level, logging.INFO))
    return logger

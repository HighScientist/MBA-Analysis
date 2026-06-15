"""Configuração de logging padronizado do projeto."""

from __future__ import annotations

import logging
import os

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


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
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
    level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level, logging.INFO))
    return logger

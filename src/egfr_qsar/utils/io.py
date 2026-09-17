"""Funções de entrada/saída centralizadas (CSV, Parquet, modelos joblib).

Isolar I/O facilita testes, troca de formato e garante criação de diretórios.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)


def ensure_dir(path: str | Path) -> Path:
    """Garante que o diretório (ou o diretório-pai de um arquivo) exista.

    Parameters
    ----------
    path : str | Path
        Caminho de diretório ou arquivo.

    Returns
    -------
    Path
        O caminho resolvido.
    """
    p = Path(path)
    target = p if p.suffix == "" else p.parent
    target.mkdir(parents=True, exist_ok=True)
    return p


def read_table(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Lê CSV ou Parquet inferindo o formato pela extensão.

    Parameters
    ----------
    path : str | Path
        Caminho do arquivo (``.csv``, ``.tsv``, ``.parquet``).
    **kwargs
        Argumentos repassados ao leitor pandas.

    Returns
    -------
    pandas.DataFrame

    Raises
    ------
    FileNotFoundError
        Se o arquivo não existir.
    ValueError
        Se a extensão não for suportada.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p, **kwargs)  # type: ignore[no-any-return]
    if suffix == ".tsv":
        return pd.read_csv(p, sep="\t", **kwargs)  # type: ignore[no-any-return]
    if suffix == ".parquet":
        return pd.read_parquet(p, **kwargs)
    raise ValueError(f"Extensão não suportada para leitura: {suffix}")


def write_table(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> Path:
    """Grava um DataFrame em CSV ou Parquet, criando diretórios se preciso.

    Parameters
    ----------
    df : pandas.DataFrame
        Dados a salvar.
    path : str | Path
        Destino (``.csv`` ou ``.parquet``).
    **kwargs
        Argumentos repassados ao writer pandas.

    Returns
    -------
    Path
        Caminho gravado.

    Raises
    ------
    ValueError
        Se a extensão não for suportada.
    """
    p = ensure_dir(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df.to_csv(p, index=False, **kwargs)
    elif suffix == ".parquet":
        df.to_parquet(p, index=False, **kwargs)
    else:
        raise ValueError(f"Extensão não suportada para escrita: {suffix}")
    logger.info("Tabela gravada: %s (%d linhas, %d colunas)", p, df.shape[0], df.shape[1])
    return p


def save_model(model: Any, path: str | Path) -> Path:  # noqa: ANN401
    """Serializa um objeto (modelo, pipeline) com joblib."""
    p = ensure_dir(path)
    joblib.dump(model, p)
    logger.info("Modelo salvo: %s", p)
    return p


def load_model(path: str | Path) -> Any:  # noqa: ANN401
    """Carrega um objeto serializado com joblib."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Modelo não encontrado: {p}")
    return joblib.load(p)

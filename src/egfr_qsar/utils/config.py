"""Carregamento e acesso à configuração central do projeto (config/config.yaml).

A configuração é a fonte única de verdade para todos os parâmetros do pipeline.
Este módulo expõe um wrapper leve (`Config`) com acesso por ponto e por chave,
evitando a proliferação de dicionários aninhados pelo código.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Raiz do projeto: dois níveis acima de src/egfr_qsar/utils/
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "config.yaml"


class Config:
    """Wrapper imutável sobre o dicionário de configuração.

    Permite acesso por atributo (``cfg.modeling``) e por chave
    (``cfg["modeling"]``), retornando sub-:class:`Config` para nós aninhados.

    Parameters
    ----------
    data : dict[str, Any]
        Dicionário de configuração já carregado.
    """

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        try:
            value = self._data[name]
        except KeyError as exc:
            raise AttributeError(f"Chave de configuração ausente: '{name}'") from exc
        return Config(value) if isinstance(value, dict) else value

    def __getitem__(self, key: str) -> Any:  # noqa: ANN401
        value = self._data[key]
        return Config(value) if isinstance(value, dict) else value

    def get(self, key: str, default: Any = None) -> Any:  # noqa: ANN401
        """Retorna ``key`` ou ``default`` se ausente (sem lançar exceção)."""
        value = self._data.get(key, default)
        return Config(value) if isinstance(value, dict) else value

    def to_dict(self) -> dict[str, Any]:
        """Retorna a representação em dicionário (cópia rasa)."""
        return dict(self._data)

    def __repr__(self) -> str:
        return f"Config({list(self._data.keys())})"


def load_config(path: str | Path | None = None) -> Config:
    """Carrega o arquivo de configuração YAML do projeto.

    Parameters
    ----------
    path : str | Path | None, optional
        Caminho para o YAML. Se ``None``, usa ``config/config.yaml`` na raiz.

    Returns
    -------
    Config
        Configuração carregada.

    Raises
    ------
    FileNotFoundError
        Se o arquivo de configuração não existir.
    ValueError
        Se o YAML for inválido ou vazio.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML inválido em {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"Configuração vazia ou malformada em {config_path}")

    return Config(raw)
